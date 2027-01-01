"""Run the pairs of ADDENDUM.md: default against plan on four new request sequences.

usage: python seeds.py OUT_DIR MODEL_DIR VLLM_BIN

Everything but the seed and the pair list comes from capture.py.
"""

import capture

RUNS = {
    50602: ("s2-dp", "default", "plan"),
    50603: ("s3-pd", "plan", "default"),
    50604: ("s4-dp", "default", "plan"),
    50605: ("s5-pd", "plan", "default"),
}

if __name__ == "__main__":
    for seed, (name, first, second) in RUNS.items():
        capture.SEED = seed
        capture.PAIRS = {name: (first, second, capture.COMMON)}
        capture.main()
