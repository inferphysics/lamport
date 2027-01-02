"""The cheapest fleet at every price of one pool's machines (#544), and the highest price at
which that pool still enters the cheapest fleet (#547).

For a fixed graph and target rate, the fleets that serve the target don't depend on price;
only their cost does. A fleet's cost is linear in one pool's machine price ``q``: the other
pools' machines at their own prices, plus ``q`` per machine of the pool. So the cheapest cost
``V(q)`` is the lower envelope of lines, one per fleet: concave and piecewise linear, with the
pool's machine count non-increasing in ``q``.

``envelope`` finds every piece of it with few solves (dichotomic search): solve at both ends,
then where the two fleets' lines cross, and recurse on any cheaper fleet found there. Each
crossing it accepts is a solve that costs what the map does, so the map matches ``V`` at every
breakpoint and end. Between two such points ``V`` is concave and the map linear, and every map
line is a real fleet's cost, so the two agree everywhere in the range. The result is exact
whenever each solve is, over the configurations the solves see.

The outer solve adds link-load configurations at the machine counts it uses (#319), so a solve
at one price can add configurations a solve at another would use. ``price_map`` and
``entry_price`` therefore repeat the search until a whole pass adds none: the map is then
exact over one fixed configuration set, the one every solve in the last pass used.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

# Two costs this close (relative) are equal: the outer solve's own rounding is far below it.
REL = 1e-9
# Passes before ``price_map`` and ``entry_price`` stop adding configurations and report the
# map as not certified.
PASSES = 8


@dataclass(frozen=True)
class Fleet:
    """Machines per pool, with the cost of the other pools' machines (``rest``) and the
    priced pool's machine count, so its cost at price ``q`` is ``rest + q * count``."""

    machines: tuple[tuple[str, int], ...]
    rest: float
    count: int
    solution: dict[str, Any] | None = field(default=None, compare=False, repr=False)

    def cost(self, q: float) -> float:
        return self.rest + q * self.count


@dataclass(frozen=True)
class Piece:
    """``fleet`` is a cheapest fleet for every price in ``[lo, hi]``."""

    lo: float
    hi: float
    fleet: Fleet


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= REL * max(1.0, abs(a), abs(b))


def envelope(at: Callable[[float], Fleet | None], lo: float,
             hi: float) -> tuple[list[Piece], int]:  # fmt: skip
    """The cheapest fleet over ``[lo, hi]`` as pieces in price order, from ``at(q)``, a
    cheapest fleet at price ``q`` (None: no fleet serves the target, at any price), and the
    number of solves. Adjacent pieces have different fleets."""
    if not 0 <= lo <= hi:
        raise ValueError(f"need 0 <= lo <= hi, got [{lo}, {hi}]")
    solves = 0

    def solve(q: float) -> Fleet | None:
        nonlocal solves
        solves += 1
        return at(q)

    fa = solve(lo)
    if fa is None:
        return [], solves
    fb = fa if hi == lo else solve(hi)
    if fb is None:
        raise ValueError("a fleet serves the target at one price and none at another")

    def seg(qa: float, a: Fleet, qb: float, b: Fleet) -> list[Piece]:
        if a.machines == b.machines or a.count == b.count:
            # Same fleet; or parallel lines, each cheapest at one end, so equal throughout.
            return [Piece(qa, qb, a)]
        q = (b.rest - a.rest) / (a.count - b.count)
        if not qa < q < qb:
            # The lines cross at an end: the other fleet ties there and costs more inside.
            keep = a if q >= qb else b
            return [Piece(qa, qb, keep)]
        c = solve(q)
        if c is None:
            raise ValueError("a fleet serves the target at one price and none at another")
        if c.cost(q) >= a.cost(q) or _close(c.cost(q), a.cost(q)):
            return [Piece(qa, q, a), Piece(q, qb, b)]
        return seg(qa, a, q, c) + seg(q, c, qb, b)

    pieces = seg(lo, fa, hi, fb)
    merged: list[Piece] = []
    for p in pieces:
        if merged and merged[-1].fleet.machines == p.fleet.machines:
            merged[-1] = Piece(merged[-1].lo, p.hi, merged[-1].fleet)
        else:
            merged.append(p)
    return merged, solves


def entry(at: Callable[[float], Fleet | None],
          without: float) -> tuple[float | None, Fleet | None, int]:  # fmt: skip
    """The highest price at which the priced pool is in a cheapest fleet, a fleet using the
    pool that costs ``without`` there, and the number of solves, given ``at`` as in
    ``envelope`` and ``without``, the cheapest cost with none of the pool's machines.
    ``(None, None, n)``: the pool is in no cheapest fleet even when free.

    Below the entry price every cheapest fleet uses the pool; above it none is cheaper than
    ``without``: a fleet using the pool costs more at a higher price, and none costs less
    than ``without`` at the entry price itself.

    From price 0, each step moves to where the current fleet's line meets ``without`` and
    solves there (Dinkelbach's method): a cheaper fleet there still uses the pool and gives
    the next step; none cheaper means the crossing is the entry price. The steps only rise,
    through distinct fleets, so it ends."""
    solves = 1
    f = at(0.0)
    if f is None or f.count == 0 or f.cost(0.0) >= without or _close(f.cost(0.0), without):
        return None, None, solves
    while True:
        q = (without - f.rest) / f.count
        g = at(q)
        solves += 1
        if g is None:
            raise ValueError("a fleet serves the target at one price and none at another")
        if g.cost(q) >= without or _close(g.cost(q), without):
            return q, f, solves
        f = g  # cheaper than ``without`` at ``q``, so it uses the pool


class _Priced:
    """Solves of a ``graph.GraphSizer`` at a target rate with one pool's price varied."""

    def __init__(self, gs: Any, target: float, pool: str, exact: bool) -> None:
        self.gs, self.target, self.pool, self.exact = gs, target, pool, exact
        ids = [p.id for p in gs.pools]
        if pool not in ids:
            raise ValueError(f"no pool {pool!r} (pools: {', '.join(ids)})")
        self.base, self.currency = gs.costs()
        self.limited = False

    def fleet(self, sol: dict[str, Any], costs: dict[str, float]) -> Fleet:
        opts = self.gs.options()
        used = {p.id: 0 for p in self.gs.pools}
        for ch in sol["chosen"]:
            used[opts[ch["config"]].pool] += ch["machines"]
        if sol.get("pools_limited_to") is not None or sol.get("targets_limited_to") is not None:
            self.limited = True
        rest = sum(costs[k] * n for k, n in used.items() if k != self.pool)
        return Fleet(tuple(used.items()), rest, used[self.pool], sol)

    def at(self, q: float) -> Fleet | None:
        costs = {**self.base, self.pool: q}
        gs = self.gs
        saved = gs.fixed_costs
        gs.fixed_costs = (costs, self.currency)
        try:
            got = gs._solve(self.target, self.exact)
        finally:
            gs.fixed_costs = saved
        return None if got is None else self.fleet(got[0], costs)

    def without(self) -> float | None:
        gs = self.gs
        saved = gs.fixed_costs
        gs.fixed_costs = (self.base, self.currency)
        try:
            got = gs._solve(self.target, self.exact,
                            drop=lambda o: o.pool == self.pool)  # fmt: skip
        finally:
            gs.fixed_costs = saved
        return None if got is None else float(self.fleet(got[0], self.base).rest)

    def configs(self) -> int:
        return len(self.gs.options())


def _fleet_out(gs: Any, f: Fleet, q: float) -> dict[str, Any]:
    sol = f.solution
    return {"machines": dict(f.machines), "cost_at_price": f.cost(q),
            "runs": None if sol is None else gs.read(sol)["runs"]}  # fmt: skip


def price_map(gs: Any, target: float, pool: str, lo: float, hi: float, *,
              exact: bool = False) -> dict[str, Any]:  # fmt: skip
    """The cheapest fleet of ``gs`` (a ``graph.GraphSizer``) serving ``target`` req/s for
    every machine price of ``pool`` in ``[lo, hi]``, the other pools at their own prices.

    Returns ``pieces`` (each ``lo``, ``hi`` and its fleet: machines per pool, cost at ``lo``
    and ``hi``, and what runs), ``breakpoints`` (the prices where the fleet changes), the
    number of ``solves`` and ``certified``: True when the last pass added no configuration
    and no solve was limited, so the map is exact over the configurations solved. An empty
    ``pieces`` means no fleet serves the target."""
    pr = _Priced(gs, target, pool, exact)
    total = 0
    certified = False
    pieces: list[Piece] = []
    for _ in range(PASSES):
        before = pr.configs()
        pieces, n = envelope(pr.at, lo, hi)
        total += n
        if pr.configs() == before:
            certified = True
            break
    return {
        "pool": pool,
        "target_requests_per_s": target,
        "currency": pr.currency,
        "prices": pr.base,
        "range": [lo, hi],
        "pieces": [
            {
                "lo": p.lo,
                "hi": p.hi,
                **_fleet_out(gs, p.fleet, p.lo),
                "cost_at_hi": p.fleet.cost(p.hi),
            }
            for p in pieces
        ],
        "breakpoints": [p.hi for p in pieces[:-1]],
        "solves": total,
        "certified": certified and not pr.limited,
    }


def entry_price(gs: Any, target: float, pool: str, *, exact: bool = False) -> dict[str, Any]:
    """The highest machine price of ``pool`` at which it is still in a cheapest fleet of
    ``gs`` serving ``target`` req/s, the other pools at their own prices.

    Returns ``entry_price`` (None if the pool is in no cheapest fleet even when free; if no
    fleet serves the target without it, ``required`` is True and there is no finite entry
    price), a fleet using the pool that costs the same there (``with``), the cheapest cost
    without the pool
    (``without``), the number of ``solves`` and ``certified`` as in ``price_map``."""
    pr = _Priced(gs, target, pool, exact)
    total = 0
    certified = False
    q: float | None = None
    f: Fleet | None = None
    without: float | None = None
    for _ in range(PASSES):
        before = pr.configs()
        without = pr.without()
        total += 1
        if without is None:
            break
        q, f, n = entry(pr.at, without)
        total += n
        if pr.configs() == before:
            certified = True
            break
    out: dict[str, Any] = {"pool": pool, "target_requests_per_s": target,
                           "currency": pr.currency, "prices": pr.base}  # fmt: skip
    if without is None:
        at0 = pr.at(0.0)
        return {**out, "entry_price": None, "required": at0 is not None, "with": None,
                "without": None, "solves": total + 1, "certified": not pr.limited}  # fmt: skip
    return {**out, "entry_price": q, "required": False,
            "with": None if f is None or q is None else _fleet_out(gs, f, q),
            "without": {"cost": without}, "solves": total,
            "certified": certified and not pr.limited}  # fmt: skip


def _machines(m: dict[str, int]) -> str:
    return ", ".join(f"{n} {k}" for k, n in m.items() if n) or "none"


def report(result: dict[str, Any]) -> str:
    """Plain-text ``price_map`` or ``entry_price`` result."""
    cur, pool, rate = result["currency"], result["pool"], result["target_requests_per_s"]
    others = ", ".join(f"{k} {v:,.2f}" for k, v in result["prices"].items() if k != pool)
    head = f"at {rate:g} req/s, other pools at their prices ({others} {cur} per machine)"
    note = (
        ""
        if result["certified"]
        else (
            "\n  not certified: a solve was limited (more than five pools or six pinned targets; "
            "--exact lifts it), or the configurations kept growing"
        )
    )
    if "pieces" in result:
        lo, hi = result["range"]
        out = [f"cheapest fleet by {pool} machine price, {lo:,.2f}-{hi:,.2f} {cur}; {head}; "
               f"{result['solves']} solves:"]  # fmt: skip
        if not result["pieces"]:
            out.append("  no fleet meets the targets")
        for p in result["pieces"]:
            out.append(f"  {p['lo']:>12,.2f} to {p['hi']:>12,.2f}: {_machines(p['machines'])}; "
                       f"{p['cost_at_price']:,.2f} to {p['cost_at_hi']:,.2f} {cur}")  # fmt: skip
        return "\n".join(out) + note
    if result["entry_price"] is None:
        what = ("every fleet that meets the targets needs it" if result["required"]
                else "it is in no cheapest fleet, even at price 0")  # fmt: skip
        return f"{pool} entry price; {head}: none: {what}{note}"
    w = result["with"]
    return (f"{pool} entry price; {head}; {result['solves']} solves:\n"
            f"  {result['entry_price']:,.2f} {cur} per machine: below it the cheapest fleet uses "
            f"{pool} machines ({_machines(w['machines'])} costs {w['cost_at_price']:,.2f} {cur} "
            f"there); above it the cheapest fleet has none ({result['without']['cost']:,.2f} "
            f"{cur}){note}")  # fmt: skip
