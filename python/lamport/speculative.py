"""Speculative decoding inputs for ``plan``, ``pd`` and ``size`` (``cost-model.md`` §5, #271).

A drafter proposes ``k`` tokens per request; the model verifies them in one step and keeps a
prefix. With per-position conditional acceptance ``a_1..a_k`` a step yields
``1 + sum_j prod_{i<=j} a_i`` tokens. The step pays ``k`` sequential draft passes and a verify
pass over ``1 + k`` tokens per request.

Acceptance depends on the drafter and the traffic, so it is always an input, reported as given,
never a prediction. The drafter is ``--draft-model`` when given, else the model's MTP layers;
a model with neither is refused rather than costed with a head-only draft.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Speculative:
    """Draft length, per-position acceptance and the draft model (``None``: MTP layers)."""

    k: int
    acceptance: tuple[float, ...]
    draft_model: Path | None = None

    def tokens_per_step(self) -> float:
        total, prod = 1.0, 1.0
        for a in self.acceptance:
            prod *= a
            total += prod
        return total

    def apply(self, state: dict[str, Any]) -> dict[str, Any]:
        """``state`` with the draft length and acceptance set."""
        return {**state, "spec_k": self.k, "acceptance": list(self.acceptance)}

    def describe(self) -> str:
        drafter = f"draft model {self.draft_model}" if self.draft_model else "the MTP layers"
        rates = ",".join(f"{a:g}" for a in self.acceptance)
        return (
            f"speculative decoding: {self.k} draft tokens from {drafter}, acceptance {rates} "
            f"(given, not predicted): {self.tokens_per_step():.2f} tokens per step"
        )


def add_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group(
        "speculative decoding",
        "a drafter proposes K tokens, the model verifies them in one step (cost-model.md s5)",
    )
    g.add_argument(
        "--spec-k", type=int, default=0, metavar="K",
        help="draft tokens per step (default 0: no speculative decoding)",
    )  # fmt: skip
    g.add_argument(
        "--acceptance", metavar="A1[,A2,...]",
        help="per-position conditional acceptance rates, one per draft token; one value "
        "applies to every position. An input: Lamport does not predict it",
    )  # fmt: skip
    g.add_argument(
        "--draft-model", metavar="CONFIG",
        help="separate draft model (HF config.json or its directory), run on the last "
        "pipeline stage at the same TP and DP; default: the model's MTP layers",
    )  # fmt: skip


def from_args(args: argparse.Namespace) -> Speculative | None:
    """The speculative settings, or ``None`` when ``--spec-k`` is 0."""
    return parse(args.spec_k, args.acceptance, args.draft_model)


def parse(k: int, acceptance: str | None, draft_model: str | Path | None) -> Speculative | None:
    if k < 0:
        raise ValueError("--spec-k must be >= 0")
    if k == 0:
        if acceptance is not None or draft_model is not None:
            raise ValueError("--acceptance and --draft-model need --spec-k >= 1")
        return None
    if acceptance is None:
        raise ValueError("--spec-k needs --acceptance (it depends on the drafter and traffic)")
    rates = tuple(float(a) for a in acceptance.split(","))
    if len(rates) == 1:
        rates *= k
    if len(rates) != k:
        raise ValueError(f"--acceptance has {len(rates)} rates; give 1 or {k}")
    if any(not 0.0 <= a <= 1.0 for a in rates):
        raise ValueError("--acceptance rates must be in [0, 1]")
    draft = None
    if draft_model is not None:
        draft = Path(draft_model)
        draft = draft / "config.json" if draft.is_dir() else draft
    return Speculative(k, rates, draft)
