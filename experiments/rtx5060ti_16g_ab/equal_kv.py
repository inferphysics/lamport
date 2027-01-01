"""Run the pairs of ADDENDUM-2.md: default against plan with the same number of KV blocks.

usage: python equal_kv.py OUT_DIR MODEL_DIR VLLM_BIN

Everything but the pair list and the extra flag comes from capture.py.
"""

import capture

FIXED = [*capture.COMMON, "--num-gpu-blocks-override", "1192"]

if __name__ == "__main__":
    capture.PAIRS = {
        "k1-dp": ("default", "plan", FIXED),
        "k2-pd": ("plan", "default", FIXED),
    }
    capture.main()
