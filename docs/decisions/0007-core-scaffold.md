# 0007: Core scaffold — YAML parser, Python binding and schema generation

- **Status:** accepted, 2026-12-05.
- **Context:** v0.1 starts with the machine file (`design/machine-file.md`), which every later module reads. Three choices here are hard to change later: the Rust YAML parser, how Python reaches the Rust core, and how the JSON Schema is kept in step with the code.

## Options and evidence

| Choice | Options | Evidence | Decision |
|---|---|---|---|
| Rust YAML parser | `serde_yaml`, `serde_yml`, `serde_norway`, `serde-saphyr` | `serde_yaml` is archived (2024). `serde_yml` has a RustSec unsoundness advisory and is archived. `serde_norway` is a maintained fork of the old code with no resource budgets. `serde-saphyr` (MIT/Apache-2.0) is pure Rust, panic-free by design, and has explicit **budgets** (input size, depth, nodes, aliases, documents), duplicate-key errors and an option to reject unknown tags | **`serde-saphyr` 2.x** with a tight budget (1 MiB, depth 16, 20k nodes, no anchors or aliases, one document), unknown tags rejected, non-finite floats rejected (`NonFiniteFloatPolicy::Reject`). Meets `security.md` (safe parser, size-limited) |
| Python ↔ Rust | PyO3 + maturin; cffi over a C ABI; a CLI subprocess | PyO3 is the standard for Rust extensions (used by polars, pydantic-core, tokenizers); abi3 gives one wheel per platform for Python ≥ 3.10; maturin builds wheels for all platforms in CI | **PyO3 0.30 + maturin, abi3-py310.** The boundary is coarse and exchanges JSON (one call per file load or per search), per engineering principles §2 |
| JSON Schema | Hand-written schema; generated from the Rust types | A hand-written schema drifts from the code | **Generated with `schemars`** from the Rust types; a test fails if `schemas/machine-v1.json` differs from the generated one (`UPDATE_SCHEMAS=1` regenerates) |

## Consequences
- Strict parsing: unknown fields, duplicate keys, anchors, aliases and unknown tags are errors. A new field means a new schema version.
- The NumPy reference model has its **own** loader and unit parser (PyYAML safe loader), so it stays an independent oracle. Parity tests check that both produce the same machine and accept and reject the same unit strings.
- **Confirming benchmark:** not on a hot path (machine files are loaded once per run); the parser's budget limits bound the worst case.
- **Revisit if:** `serde-saphyr` stops being maintained, or a pilot needs a format feature it lacks.
