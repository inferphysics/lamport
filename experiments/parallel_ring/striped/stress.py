"""Power delivery and coolant sensitivity on a cell-centred mesh.

See README for sources, assumptions and limits. NumPy and SciPy are needed
only for this experiment. Sheet order is rear redistribution, B, A, logic.
Units are um, ohm, V, A, W, K and mm^2 K/W. Continuous DC only.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from runpy import run_path

import numpy as np
from scipy.fft import dctn, idctn
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, cg

if not __package__:
    _pads = run_path(str(Path(__file__).with_name("contacts.py")))
    H, W, allocate = _pads["H"], _pads["W"], _pads["allocate"]
    audit = run_path(str(Path(__file__).with_name("service.py")))["audit"]
else:
    from .contacts import H, W, allocate
    from .service import audit


def loads(*, stress=False, share=0.55):
    compute = 114.688 * 0.45
    sram = 8.192 * 8 * 0.143
    link = 0.1848 * 8 * 1.22
    fixed = 19.25
    prefetch = 5.54 + 0.92 + 0.58
    # Assume continuous maximum transfers even during refresh in stress.
    spare = (4_014_080 + 173_696) * 7.68e-9 / 0.009627485
    dram = 2.048 * 8 * 1.1264 + spare if stress else 1.6 * 8 * 0.9856
    return np.array(
        [
            prefetch / 2 + share * dram,
            prefetch / 2 + (1 - share) * dram,
            compute,
            sram,
            link,
            fixed - prefetch,
        ]
    )


def change_dram(total):
    # Hold compute, scratch, links and all fixed loads constant.
    # B carries 55% of the increment.
    w = loads()
    w[:2] += (total - w.sum()) * np.array([0.55, 0.45])
    assert abs(sum(w) - total) < 1e-9
    return w


def intervals():
    # The first and last panels leave 100 um outside for the side PHY.
    panels, banks, phys = [], [], []
    for i in range(16):
        x, y = 24 + i % 4 * 678, 24 + i // 4 * 1496
        if i in (5, 10):
            banks.append((x + 139, y + 548, 400, 400))
            continue
        left = (100, 98.7, 98.7, 97.4)[i % 4]
        panels.append((x + left, y + 222.688, 480.6, 1050.624))
        for offset in (104, 1292):
            banks.append((x + 139, y + offset, 400, 100))
    for i in range(6):
        for offset in (24, W - 124):
            phys.append((offset, 232 + i * 960, 100, 600))
    phys.extend([(648, H - 124, 600, 100), (W - 1248, H - 124, 600, 100)])
    sites = panels + banks + phys
    for k, (x, y, w, h) in enumerate(sites):
        assert min(x, y, W - x - w, H - y - h) >= 24
        for a, b, c, d in sites[:k]:
            assert x + w <= a or a + c <= x or y + h <= b or b + d <= y
    return panels, banks, phys


class Mesh:
    def __init__(self, pitch):
        self.nx, self.ny = round(W / pitch), round(H / pitch)
        self.dx, self.dy = W / self.nx, H / self.ny
        self.n = self.nx * self.ny
        self.area = self.dx * self.dy * 1e-6
        x = 4 * np.sin(np.arange(self.nx) * math.pi / (2 * self.nx)) ** 2
        y = 4 * np.sin(np.arange(self.ny) * math.pi / (2 * self.ny)) ** 2
        self.spectrum = (x * self.dy / self.dx + y[:, None] * self.dx / self.dy).ravel()
        self.shape = (self.ny, self.nx)

    def field(self, rectangles):
        a = np.zeros(self.shape)
        vx, vy = np.arange(self.nx) * self.dx, np.arange(self.ny) * self.dy
        for x, y, w, h in rectangles:
            u = np.maximum(0, np.minimum(x + w, vx + self.dx) - np.maximum(x, vx))
            v = np.maximum(0, np.minimum(y + h, vy + self.dy) - np.maximum(y, vy))
            a += v[:, None] * u
        assert np.isclose(a.sum(), sum(w * h for _, _, w, h in rectangles))
        return a.ravel() / a.sum()

    def watts(self, power):
        b, a, dot, mem, phy, fixed = power
        panels, banks, phys = intervals()
        active = self.field([(24, 24, W - 48, H - 48)])
        logic = dot * self.field(panels) + phy * self.field(phys) + fixed * active
        logic += mem * (
            0.75 * self.field([r for r in banks if r[3] == 100])
            + 0.25 * self.field([r for r in banks if r[3] == 400])
        )
        result = np.array([0 * active, b * active, a * active, logic])
        assert abs(result.sum() - sum(power)) < 1e-9
        return result

    def points(self, coords):
        x, y = np.array(coords).T
        x = np.clip(x / self.dx - 0.5, 0, self.nx - 1)
        y = np.clip(y / self.dy - 0.5, 0, self.ny - 1)
        j, i = y.astype(int), x.astype(int)
        b, a = y - j, x - i
        rows = np.tile(np.arange(len(x)), 4)
        h, w = np.minimum(j + 1, self.ny - 1), np.minimum(i + 1, self.nx - 1)
        col = np.r_[j * self.nx + i, j * self.nx + w, h * self.nx + i, h * self.nx + w]
        val = np.r_[(1 - b) * (1 - a), (1 - b) * a, b * (1 - a), b * a]
        m = coo_matrix((val, (rows, col)), shape=(len(x), self.n)).tocsr()
        assert np.max(abs(m.sum(axis=1) - 1)) < 1e-12
        return m

    def solve(self, lateral, joins, anchors, load, *, tapped=(), tol=2e-9):
        # Solve a stack of finite-volume planes. The preconditioner replaces
        # discrete contacts with uniform coupling at the same total conductance.
        nk = len(lateral)
        g = np.asarray(lateral)[:, None]
        joins = np.asarray(joins)[:, None]
        anchors = np.asarray(anchors)[:, None]
        dc = np.zeros((nk, nk))
        t = np.eye(nk)
        for i, (edges, anchor) in enumerate(zip(joins, anchors, strict=True)):
            dc[i, i] += anchor[0]
            if i:
                dc += edges[0] * np.outer(t[i] - t[i - 1], t[i] - t[i - 1])
        for m, path, coeff in tapped:
            dc += path * m.shape[0] / self.n * np.outer(coeff, coeff)
        mode = np.broadcast_to(dc, (self.n, nk, nk)).copy()
        for i, weight in enumerate(lateral):
            mode[:, i, i] += weight * self.spectrum
        inverse = np.linalg.inv(mode)
        del mode

        def mv(vec):
            temp = vec.reshape(nk, *self.shape)
            out = np.zeros_like(temp)
            for axis, scale in ((1, self.dx / self.dy), (2, self.dy / self.dx)):
                end, start = [slice(None)] * 3, [slice(None)] * 3
                end[axis], start[axis] = slice(1, None), slice(None, -1)
                flow = np.diff(temp, axis=axis) * scale
                out[tuple(end)] += flow
                out[tuple(start)] -= flow
            temp = vec.reshape(nk, self.n)
            out = out.reshape(nk, self.n) * g + temp * anchors
            face = (temp[1:] - temp[:-1]) * joins[1:]
            out[1:] += face
            out[:-1] -= face
            for m, path, coeff in tapped:
                transfer = m.T @ (m @ (coeff @ temp))
                out += path * coeff[:, None] * transfer
            return out.ravel()

        def pre(vec):
            v = dctn(vec.reshape(nk, *self.shape), norm="ortho", axes=(-2, -1))
            v = np.einsum("xij,jx->ix", inverse, v.reshape(nk, self.n))
            return idctn(v.reshape(nk, *self.shape), norm="ortho", axes=(-2, -1)).ravel()

        n = self.n * nk
        op = LinearOperator((n, n), matvec=mv, dtype=float)
        diag = LinearOperator((n, n), matvec=pre, dtype=float)
        value, code = cg(op, load.ravel(), M=diag, x0=pre(load), rtol=tol, maxiter=350)
        assert code == 0
        residual = mv(value) - load.ravel()
        assert np.linalg.norm(residual) <= 1.1 * tol * np.linalg.norm(load)
        return value.reshape(nk, self.n)

    def circuit(self, load, pads, vias, *, voltage=0.63, via_scale=1):
        amps = load / voltage
        loss = np.zeros_like(amps)
        drop = np.zeros_like(amps)
        worst_pad = worst_via = 0
        eye = np.eye(4)
        sheets = np.array([0.0023, 0.12, 0.12, 0.015])
        for pins, through in zip(pads, vias, strict=True):
            p, t = self.points(pins), self.points(through)
            contacts = [(p, 1 / 0.038, eye[0])]
            for i, path in enumerate((0.056, 0.13675, 0.08075), start=1):
                contacts.append((t, 1 / (path * via_scale), eye[i] - eye[i - 1]))
            rail = self.solve(1 / sheets, [0] * 4, [0] * 4, amps, tapped=contacts)
            drop += rail
            for i, (m, conductance, coeff) in enumerate(contacts):
                branch = conductance * (m @ (coeff @ rail))
                assert abs(branch.sum() - amps[i:].sum()) < 2e-5
                area = m.T @ (branch**2 / conductance)
                if i:
                    worst_via = max(worst_via, float(abs(branch).max()))
                    loss[i - 1] += area / 2
                    loss[i] += area / 2
                else:
                    worst_pad = max(worst_pad, float(abs(branch).max()))
                    loss[0] += area
            for i, r in enumerate(sheets):
                v = rail[i].reshape(self.shape)
                heat = loss[i].reshape(self.shape)
                left = np.diff(v, axis=1) ** 2 * (self.dy / self.dx) / (2 * r)
                down = np.diff(v, axis=0) ** 2 * (self.dx / self.dy) / (2 * r)
                heat[:, 1:] += left
                heat[:, :-1] += left
                heat[1:] += down
                heat[:-1] += down
        assert abs((drop * amps).sum() - loss.sum()) < 2e-6
        return load + loss, dict(
            watts=load.sum(),
            loss=loss.sum(),
            drop_mV=drop.max() * 1000,
            pillar_mA=worst_pad * 1000,
            via_mA=worst_via * 1000,
            weak_mA=worst_pad * 1000 / 0.8,
        )

    def temperature(self, dissipated, vias, *, credit=0.25, inlet=17, cold=3.8, via_scale=1):
        # Silicon slabs 7, 7 and 30 um, split into two, two and four
        # intervals. Add the two full cell films between B and A.
        thickness = np.array([1.75, 3.5, 1.75, 1.75, 3.5, 1.75, 3.75, 7.5, 7.5, 7.5, 3.75])
        middle = 4.2 + 2 * 140 * 0.080 / 1.2
        r = np.array(
            [
                1.0,
                3.5 / 120,
                3.5 / 120,
                middle,
                3.5 / 120,
                3.5 / 120,
                4.7,
                7.5 / 120,
                7.5 / 120,
                7.5 / 120,
                7.5 / 120,
            ]
        )
        g = self.area / r
        g[0] = 0
        load = np.zeros((len(r), self.n))
        load[[0, 2, 3, 6]] = dissipated
        tracks = []
        if credit:
            m = self.points(vias[0] + vias[1])
            via_g = credit * 2.44e-8 * (273.15 + inlet) / (0.13675 * via_scale)
            via_g -= math.pi * 0.0025**2 / middle
            assert via_g > 0
            tracks.append((m, via_g, np.eye(len(r))[2] - np.eye(len(r))[3]))
        anchor = [0.0] * (len(r) - 1) + [self.area / cold]
        theta = self.solve(120e-6 * thickness, g, anchor, load, tapped=tracks)
        assert abs(theta[-1].sum() * anchor[-1] - load.sum()) < 2e-5
        return theta.max() + inlet


def study(pitch, extra=False):
    pads, vias, _ = allocate()
    mesh = Mesh(pitch)
    print("Mesh", mesh.nx, mesh.ny, flush=True)
    trace = audit()
    base = loads().sum() - 1.6 * 8 * 0.9856
    scenarios = [
        ("model", loads()),
        ("trace", change_dram(base + trace["dram_w"])),
        ("cap", change_dram(97)),
        ("stress", loads(stress=True)),
    ]
    if extra:
        scenarios.extend(
            [
                ("all_opens", change_dram(base + trace["charge_all_w"])),
                ("scaled", loads() * (97 / loads().sum())),
                ("even", loads(stress=True, share=0.501)),
                ("unbalanced", loads(stress=True, share=1.0)),
            ]
        )
    for name, w in scenarios:
        heat, result = mesh.circuit(mesh.watts(w), pads, vias)
        result["peak_C"] = mesh.temperature(heat, vias)
        result["no_paths_C"] = mesh.temperature(heat, vias, credit=0)
        if extra:
            result["weaker_C"] = mesh.temperature(heat, vias, cold=5.0)
        print(name, *(f"{k}={v:.4f}" for k, v in result.items()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pitch", type=float, choices=[48, 32, 24, 16, 12, 8], default=32)
    parser.add_argument("--extra", action="store_true")
    args = parser.parse_args()
    study(args.pitch, args.extra)
