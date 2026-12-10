# Security policy

## Reporting a vulnerability

Report vulnerabilities privately through GitHub: **Security → Report a vulnerability** on this repository ([private vulnerability reporting](https://github.com/inferphysics/lamport/security/advisories/new)). Please don't open a public issue for a security problem.

Include:
- the version, or the commit;
- the command or input that triggers the problem;
- what an attacker gains.

We aim to:
- acknowledge a report within **3 working days**;
- give an assessment within **10 working days**;
- fix a confirmed issue in the next release, or in a patch release if it is severe.

Reporters are credited in the advisory, unless they ask not to be.

## Supported versions

| Version | Security fixes |
|---|---|
| Latest minor release (0.3.x) | Yes |
| Older releases | No. Please upgrade |

## What Lamport does on your machine

Lamport is a planner. Most commands read files and write files, and nothing else.

| Command | Network | Other processes |
|---|---|---|
| `plan`, `size`, `pd`, `check`, `calibrate`, `schema` | **None** | None |
| `detect` | None | Runs `nvidia-smi` or `amd-smi` locally |
| `serve` | None itself. The engine it starts may download model weights, as configured by you | Starts vLLM or SGLang as an argv array, with no shell, and only allow-listed, range-checked flags |
| `bench` | HTTP only to the engine endpoint you give it | Starts the engine on your GPUs (`bench ab`) |
| `hal-serve`, `hal-conformance --remote/--connect` | Loopback TCP or an owner-only Unix socket, authenticated with a 256-bit token | Runs the vendor backend you name, in its own process |

- **No telemetry.** Lamport never reports usage, errors or data anywhere. A test runs the planning commands with every outbound connection blocked (`tests/python/test_offline.py`).
- **Private data stays private.** Machine files, price files, calibration measurements and plans live at paths you choose. Lamport does not copy them, cache them elsewhere or upload them. Keep vendor-confidential files out of any public repository; [the vendor guide](docs/vendor-guide.md) shows a layout.
- **Inputs are parsed strictly.** YAML files reject tags, anchors and aliases, and have size and depth limits. Unknown fields are errors. Values are range-checked before use.
- **Vendor HAL backends** can run out of process. The wire protocol is length-prefixed JSON, never pickle, with bounded frame sizes. Every answer is treated as untrusted ([HAL](docs/hal.md), [decision 0010](docs/decisions/0010-hal-wire-protocol.md)).

## Supply chain

- Dependencies are pinned (`Cargo.lock`, `uv.lock`), and builds use `--locked`.
- Release wheels and the source distribution are built in GitHub Actions from the tagged commit, then installed and run in a clean environment before they are attached.
- From the next release, each release also carries:
  - a CycloneDX SBOM;
  - GitHub build-provenance attestations for every artifact (check with `gh attestation verify <file> --repo inferphysics/lamport`).
- The design is in [docs/design/security.md](docs/design/security.md). Its sections on tenants, quotas and control-plane keys describe runtime components that were not built (decision 0009).
