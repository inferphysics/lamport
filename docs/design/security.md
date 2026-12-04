# Security design

Version 1, 2026-12-05. Fixes review finding F28. Requirement A13: secure by default.

## 1. Assets and trust boundaries

| Asset | Threat |
|---|---|
| Tenants' prompts and outputs | leakage across tenants (cache timing, routing side channels) |
| Service availability | DoS through oversized requests, slow streams, forged policy tables, cache pinning |
| Control plane (tables, `lamport off`, pool sizes) | unauthorised changes |
| Private machine files and calibrations | exfiltration |
| Host processes | malicious vendor HAL libraries; malformed input files |

**Trust boundaries:**
1. Clients → gateway/router.
2. Router/scorer ↔ controller.
3. Controller ↔ engines.
4. Lamport ↔ vendor libraries.
5. Files read from disk.

## 2. Controls

**Client edge:**
- **Preferred deployment:** behind an existing gateway (Envoy / Gateway API / llm-d) that terminates TLS and authenticates clients.
- **If the router is exposed directly:**
  - TLS;
  - API keys or OIDC;
  - per-tenant rate limits (requests/s and bytes/s);
  - a maximum body size (configurable; default 4 MB);
  - a maximum number of concurrent streams per tenant;
  - header, body and idle timeouts against slow-loris attacks.

**Control plane:**
- **mTLS** between router, scorer, controller and sidecars.
- **Signed tables:** the controller signs each snapshot with its key; consumers verify the signature and reject unsigned or older versions.
- **Admin API** (`lamport off`, pool overrides, re-plan): authenticated, with role-based authorisation (viewer / operator / admin), audit-logged, and served on a separate interface or Unix socket, never through the router.
- **Engine admin endpoints:** Lamport doesn't require any dev-mode endpoint (vLLM sleep/wake need `VLLM_SERVER_DEV_MODE`). Process control goes through the launcher or Kubernetes.

**Isolation between tenants:**
- **Per-tenant cache salt.** Lamport passes the engine's cache salt (vLLM `cache_salt`) derived from the tenant id, so prefix caches never match across tenants.
- **Per-tenant affinity.** The router's prefix tree is keyed by tenant; affinity never crosses tenants.
- **Untrusted session hints.**
  - Session ids raise reuse priors only if issued or verified by the gateway (signed).
  - Per-tenant KV quotas cap any tenant's share of each tier.
- **Metrics:** no per-request content in metrics or logs. Prefix hashes are salted before logging.

**Vendor HAL libraries:**
- Loaded only from configured paths, with a checksum or signature check.
- Version handshake before any call.
- They can run **out of process** (HAL over a local socket) when the operator doesn't trust the library in-process.

**Input files** (machine, plan, calibration, workload):
- Safe parsers only: no YAML tags or object construction.
- Size limits.
- Schema validation before use.
- Numbers range-checked.

**Supply chain:**
- Signed releases.
- SBOM per release.
- Pinned dependencies.
- Reproducible wheel builds.

**Privacy (A11):**
- No telemetry.
- Private machine files are read from user paths and never written elsewhere.

## 3. Tests
- Fuzzing of the router's request parsing and of the table and file loaders.
- Cross-tenant cache-isolation test: requests from tenant B never get prefix hits from tenant A's prompts.
- A forged or old table is rejected.
- A test that an unauthenticated admin call fails.
