"""Resolve both launch files with vLLM's installed API-server parser (serve venv)."""

import json
import platform
from importlib.metadata import version
from pathlib import Path

from vllm import AsyncEngineArgs
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.platforms import current_platform
from vllm.usage.usage_lib import UsageContext
from vllm.utils.argparse_utils import FlexibleArgumentParser


def resolve(launch):
    argv = json.loads(Path(launch).read_text())["args"]
    parser = make_arg_parser(FlexibleArgumentParser())
    parsed = parser.parse_args(
        ["Qwen3-0.6B-Base", *argv, "--host", "127.0.0.1", "--kv-cache-memory-bytes", str(1 << 30)]
    )
    parsed.model = parsed.model_tag
    config = AsyncEngineArgs.from_cli_args(parsed).create_engine_config(
        usage_context=UsageContext.OPENAI_API_SERVER
    )
    sc, cc, mc = config.scheduler_config, config.cache_config, config.model_config
    return {
        "argv": argv,
        "model": mc.model,
        "weight_dtype": str(mc.dtype),
        "max_model_len": mc.max_model_len,
        "max_num_seqs": sc.max_num_seqs,
        "max_num_batched_tokens": sc.max_num_batched_tokens,
        "chunked_prefill": sc.enable_chunked_prefill,
        "prefix_cache": cc.enable_prefix_caching,
        "kv_dtype": cc.cache_dtype,
        "kv_bytes": cc.kv_cache_memory_bytes,
        "tp": config.parallel_config.tensor_parallel_size,
        "platform": type(current_platform).__name__,
        "scheduler": str(sc.scheduler_cls),
        "policy": sc.policy,
    }


if __name__ == "__main__":
    deps = ("vllm", "vllm-metal", "mlx", "mlx-lm", "torch", "transformers")
    data = {
        "python": platform.python_version(),
        "packages": {p: version(p) for p in deps},
        "D": resolve("default.vllm.json"),
        "P": resolve("plan.vllm.json"),
    }
    with Path("backend.json").open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
