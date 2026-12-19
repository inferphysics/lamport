# HAL conformance

HAL conformance is for accelerator backends and vendors. This walkthrough uses Lamport's shipped
reference backend and H100 machine file, so it needs no vendor or hardware-specific files.

## Run level 0 in process

The level-0 fixture implements description, metrics, and estimation:

```sh
lamport hal-conformance lamport.hal.sim:fixture_l0 -o hal-l0.json
```

```text
PASS  describe                     s3 L0
PASS  metrics                      s3 L0
PASS  estimate                     s3 L0
PASS  typed errors                 s4 errors
PASS  level gates                  s6 level checks
SKIP  reserve/release              s3 L1, s6 contracts          L1 check on an L0 backend
SKIP  budget reporting             s4 budgets, s6               L1 check on an L0 backend
SKIP  lifetimes                    s2, s6 lifetimes             L1 check on an L0 backend
SKIP  pending output and timeouts  s4 cancellation and timeouts L1 check on an L0 backend
SKIP  ordering                     s4 ordering                  L1 check on an L0 backend
SKIP  failure propagation          s4 errors, s6                L1 check on an L0 backend
SKIP  concurrency                  s4 thread safety, s6             L1 check on an L0 backend
conforms to HAL L0; 7 skipped
```

The JSON result contains the 12 conformance checks and the backend's claimed level.

## Run level 1 through the socket

The level-1 fixture starts a child backend process and tests the HAL socket transport:

```sh
lamport hal-conformance lamport.hal.sim:fixture --remote -o hal-l1.json
```

```text
PASS  describe                     s3 L0
PASS  metrics                      s3 L0
PASS  estimate                     s3 L0
PASS  typed errors                 s4 errors
SKIP  level gates                  s6 level checks              L1 backend
PASS  reserve/release              s3 L1, s6 contracts
PASS  budget reporting             s4 budgets, s6
PASS  lifetimes                    s2, s6 lifetimes
PASS  pending output and timeouts  s4 cancellation and timeouts
PASS  ordering                     s4 ordering
PASS  failure propagation          s4 errors, s6
PASS  concurrency                  s4 thread safety, s6
conforms to HAL L1; 1 skipped
```

The real distinction is the transport: `--remote` is useful for confirming the socket protocol
does not change the backend behavior.

## Serve a fixture for a separate process

Start the fixture over a loopback socket:

```sh
lamport hal-serve lamport.hal.sim:fixture \
  --listen tcp:127.0.0.1:7700 \
  --token-file hal-token
```

The server writes a listening line and keeps running. Set `LAMPORT_HAL_TOKEN` to the contents of
`hal-token` in the shell that runs the conformance client, then connect:

```sh
lamport hal-conformance --connect tcp:127.0.0.1:7700
```

The in-process and remote fixture commands above use only shipped files. Replace
`lamport.hal.sim:fixture` with a vendor import path such as `acme_hal:backend` only after
implementing the backend described in [the HAL specification](../hal.md).
