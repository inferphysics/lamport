"""Resolve the two launches with vLLM's actual OpenAI server configuration builder."""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path

from design import EXTRA, MODEL
from vllm import AsyncEngineArgs
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.platforms import current_platform
from vllm.usage.usage_lib import UsageContext
from vllm.utils.argparse_utils import FlexibleArgumentParser


def resolve(flags: list[str]) -> dict[str, object]:
    parser = make_arg_parser(FlexibleArgumentParser())
    args = parser.parse_args([MODEL, *flags, *EXTRA])
    args.model = args.model_tag
    engine = AsyncEngineArgs.from_cli_args(args)
    config = engine.create_engine_config(usage_context=UsageContext.OPENAI_API_SERVER)
    sc = config.scheduler_config
    return {
        "platform": type(current_platform).__name__,
        "model": config.model_config.model,
        "dtype": str(config.model_config.dtype),
        "max_model_len": config.model_config.max_model_len,
        "tp": config.parallel_config.tensor_parallel_size,
        "max_num_seqs": sc.max_num_seqs,
        "max_num_batched_tokens": sc.max_num_batched_tokens,
        "chunked_prefill": sc.enable_chunked_prefill,
        "async": sc.async_scheduling,
        "kv_cache_memory_bytes": config.cache_config.kv_cache_memory_bytes,
        "kv_dtype": config.cache_config.cache_dtype,
        "prefix_caching": config.cache_config.enable_prefix_caching,
    }


def main() -> None:
    result = {
        "versions": {k: version(k) for k in ("vllm", "vllm-metal", "mlx", "mlx-lm", "torch")},
    }
    for name in ("baseline", "plan"):
        launch = json.loads(Path(f"{name}.vllm.json").read_text(encoding="utf-8"))
        assert not launch["env"]
        result[name] = resolve(launch["args"])
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
