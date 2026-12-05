# 0008: MILP solver for placement — HiGHS through the `highs` crate

- **Status:** accepted, 2026-12-05.
- **Context:** the placement MILP (`cost/placement.rs`) must run in the Rust core, so the product planner doesn't depend on the Python reference.

## Options

| Option | Evidence | Verdict |
|---|---|---|
| **HiGHS via `highs` (MIT) + `highs-sys`** | Best open MILP/LP solver in public benchmarks (Mittelmann); the reference uses it through SciPy, so both implementations share one solver | **Chosen** |
| Hand-written FFI to HiGHS's C API | Same solver, no libclang needed; we would maintain the bindings | Fallback if bindgen becomes a problem |
| Pure-Rust solver (e.g. `microlp`) | No native build; clearly weaker on MILP | Rejected: fails the "optimal, not easy" rule |

## Consequences
- **Build requirements:** CMake and libclang. On Windows this means LLVM (`winget install LLVM.LLVM`; `LIBCLANG_PATH` if it isn't found automatically).
- **Parity:** `tests/python/test_placement_parity.py` requires the Rust MILP to match the reference optimum (objective and TPOT within 2e-6) on six cases, in both modes.
- **Measured:** no speed gain over SciPy (0.3–1.2×). Solve time is HiGHS itself.
  - The next gain is in the formulation: aggregate identical consecutive layers into one block with integer counts, which shrinks the MILP by up to the layer count.
- **Revisit if:** solve times break N2 (< 10 s planning) at the largest scale, or a vendor pilot needs a commercial solver.
