"""One fresh process per block. See DELIVERY.md. Execute from an empty output folder."""

import argparse
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import mlx.core as mx
from delivery import BATCHES, BLOCKS, LIVE, WARM, WIDTH, order, prompts
from growth_capture import capacity, prepare, status
from growth_design import fingerprint, save, utc, verify_weights
from mlx.utils import tree_flatten
from mlx_lm.utils import load_model


def stream(model, split, block, rep, b, p):
    rows = prompts(split, block, rep, b)
    token, cache = prepare(model, rows, WARM)
    segments = []
    for live in LIVE[split]:
        assert capacity(cache, b, live) == 256
        mx.synchronize()
        host = []
        current = None
        start = perf_counter_ns()
        for _ in range(WIDTH):
            token = mx.argmax(model(token, cache=cache)[:, -1, :], axis=-1)[:, None]
            if p == "P":
                mx.async_eval(token)
                if current is not None:
                    host.append(current.tolist())
                current = token
            else:
                host.append(token.tolist())
        if current is not None:
            host.append(current.tolist())
        ns = perf_counter_ns() - start
        assert len(host) == WIDTH and all(len(step) == b for step in host)
        assert capacity(cache, b, live + WIDTH) == 256
        segments.append([live, ns, fingerprint(host)])
    return dict(rep=rep, batch=b, policy=p, prompt=fingerprint(rows), windows=segments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=BATCHES)
    parser.add_argument("block", type=int, choices=range(BLOCKS))
    parser.add_argument("--weights", required=True, type=Path)
    args = parser.parse_args()
    split, block = args.split, args.block
    path = Path(split) / f"{block:02d}.json"
    if not __debug__ or path.exists():
        raise RuntimeError("Use a fresh output and enable assertions.")
    before = status()
    if before["free_pct"] < 35:
        raise SystemExit(70)
    start = utc()
    assert mx.metal.is_available() and mx.default_device() == mx.gpu
    host = {
        "gpu": mx.device_info(mx.gpu)["device_name"],
        "os": platform.mac_ver()[0],
        "python": platform.python_version(),
        **{k: version(k) for k in ("mlx", "mlx-metal", "mlx-lm", "transformers", "numpy")},
    }
    assert host["gpu"] == "Apple M5 Ultra" and mx.__version__ == "0.32.5"
    assert host["mlx-lm"] == "0.32.3.dev12+g4cfc64784"
    weights = verify_weights(args.weights)
    mx.set_cache_limit(512 << 20)
    model, config = load_model(args.weights, lazy=False, strict=True, trust_remote_code=False)
    model.eval()
    assert config["tie_word_embeddings"] and config["model_type"] == "qwen3"
    assert {a.dtype for _, a in tree_flatten(model.parameters())} == {mx.bfloat16}
    prepare(model, [list(range(500, 628))], 16)
    measuring = utc()
    rows = [stream(model, split, block, *cell) for cell in order(split, block)]
    end = utc()
    save(
        path,
        dict(
            split=split,
            block=block,
            host=host,
            model_sha256=weights,
            start=start,
            measuring=measuring,
            end=end,
            pre=before,
            post=status(),
            peak_bytes=mx.get_peak_memory(),
            streams=rows,
        ),
    )


if __name__ == "__main__":
    main()
