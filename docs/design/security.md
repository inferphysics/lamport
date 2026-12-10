# Security design

Version 2, 2026-12-05. Requirement A13: secure by default.

## 1. Assets and trust boundaries

| Asset | Threat |
|---|---|
| Tenants' prompts and outputs | leakage across tenants (cache timing, routing side channels) |
| Availability | oversized requests, slow streams, forged tables, cache pinning |
| Control plane (tables, off switches, scaling) | unauthorised changes |
| Private machine files and calibrations | exfiltration |
| Hosts | malicious vendor HAL libraries; malformed input files; the launcher executing generated commands |

**Trust boundaries:**
1. Clients → gateway/router.
2. llm-d plugins/router ↔ controller.
3. Controller ↔ engines and Kubernetes.
4. Lamport ↔ vendor libraries.
5. Files on disk.

## 2. Client edge
- **Preferred deployment:** behind an existing gateway (Envoy / Gateway API / llm-d) that terminates TLS and authenticates clients.
- **Lamport router (v0.3), if exposed directly:**
  - TLS and API keys or OIDC;
  - per-tenant rate limits (requests/s, bytes/s);
  - a maximum body size (default 4 MB, buffered);
  - concurrent-stream limits;
  - header, body and idle timeouts.

## 3. Tenant isolation
**Cache salt:**
- `salt = HMAC-SHA256(secret, tenant_id)`.
- It is set by the **gateway**: an Envoy body mutation, or GIE body-based routing, in S3. The Lamport router sets it in S2, with a bounded body rewrite.
- **Any client-supplied `cache_salt` is stripped.** So salts can't be guessed or forged.
- The secret is rotated like other keys (§5).
- **S1 has no request-path component.** Isolation there is the operator's responsibility, and the docs say so.

**Per-tenant KV quotas:**
- Enforced at **admission** by tenant KV accounting in the llm-d filter (S3) or the router (S2). vLLM's cache policy has no tenant information, so quotas can't be enforced in the engine.
- When the upstream request-metadata PR lands, the engine policy will also respect quotas in the CPU tier.

**Affinity:**
- Rendezvous hashing is keyed by tenant, so affinity never crosses tenants.
- No prompt content appears in metrics or logs; prefix hashes are salted before logging.

**Session hints:**
- Session hints are accepted only when signed by the gateway.
- Until engine metadata exists, they only affect routing, not engine eviction.

## 4. Control plane
- **mTLS** between the controller, llm-d plugins, router and sidecars. Certificates are issued and rotated by **cert-manager** or **SPIFFE/SPIRE**, with lifetimes ≤ 24 h.
- **Signed tables** (Ed25519), verified by every consumer. The engine policy verifies with the `cryptography` package, an allowed dependency. Unsigned, wrongly signed or older-version tables are rejected.
- **Admin API** (`lamport off`, overrides, re-plan):
  - authenticated, with role-based authorisation (viewer / operator / admin);
  - audit-logged;
  - served on a separate interface or Unix socket.
- **Local off switches** (`runtime-deployment.md` §4) need local host access, the same trust level as the engine itself.
- **Kubernetes RBAC:** the controller's service account may patch only the Deployments it manages, in its own namespace.
- **Launcher** (`lamport serve`, S2 process control):
  - executes only **allow-listed** engine flags and environment variables;
  - plan values are type- and range-checked;
  - no shell interpolation; arguments are passed as an argv array.

## 5. Key management

| Key | Holder | Storage | Rotation | Revocation |
|---|---|---|---|---|
| Table-signing key (Ed25519) | Controller replicas (shared through the secret store; leader signs) | Kubernetes Secret / KMS / Vault | 30 days, with a key id in every table and a trust list of current + previous public keys | Remove from the trust list; tables signed with it are rejected |
| Cache-salt HMAC secret | Gateway / router | same | 90 days; old and new salts overlap for one cache lifetime | Rotate immediately; caches rebuild |
| mTLS certificates | Each component | cert-manager / SPIRE | ≤ 24 h | CA trust update |
| Admin credentials | Operators | the organisation's identity provider | per policy | identity provider |

**Version monotonicity:** the table version counter lives in the table store (etcd or Kubernetes object), so a failover never re-issues an older version.

## 6. Vendor HAL libraries
- Loaded only from configured paths, with a checksum or signature check.
- Version handshake before any call.
- Optional **out-of-process** mode over a local socket, for libraries not trusted in-process (decision 0010, `lamport hal-serve`):
  - loopback or owner-only Unix sockets only;
  - a 256-bit token checked in constant time;
  - JSON, never pickle;
  - bounded frames (16 MiB) and in-flight calls (256 per connection);
  - the client treats every answer as untrusted.

## 7. Input files
- Safe parsers (no YAML tags), size limits, schema validation and range checks before use.

## 8. Supply chain and privacy
- **Built:**
  - pinned dependencies (`Cargo.lock`, `uv.lock`, `--locked` builds);
  - wheels built in CI from the tagged commit and smoke-tested in a clean environment;
  - from v0.3.1, a CycloneDX SBOM per wheel platform (`tools/sbom.py`, from `cargo metadata`) and GitHub build-provenance attestations for every release file.
- **Not yet:** bit-for-bit reproducible wheels.
- **No telemetry.** The planning commands open no network connection (`tests/python/test_offline.py`), and the Rust core has no networking crate. Private machine files stay on user paths (A11). `SECURITY.md` lists each command's network and process behaviour.

## 9. Tests
- **Built:**
  - the launcher rejects flags and environment variables outside the allow-list (`tests/python/test_serve.py`);
  - the loaders for machine, workload, price and calibration files reject unknown fields, tags, anchors and out-of-range values;
  - the HAL socket rejects bad tokens, malformed calls, oversized frames and lost connections (`tests/python/test_hal.py`);
  - the planning commands stay offline (`tests/python/test_offline.py`).
- **Not yet:** fuzzing of the file loaders and the HAL wire protocol.
- **Dropped with the runtime (decision 0009):** cross-tenant isolation, forged-table and admin-authentication tests.
