"""NumPy reference model: the test oracle for the Rust core.

Written independently of the Rust implementation, for clarity rather than speed. Product code
never depends on it; the golden tests require both to agree (``cost-model.md``).
"""
