"""Independent steady-state thermal screen for the proposed five- and six-plane sites."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from scipy.fft import dctn, idctn  # type: ignore[import-untyped]

from experiments.plane_balance.layout import RIM, ROW_ALLOWANCE, Layout


class Heat(NamedTuple):
    watts: float
    average: float
    rise: float

    def cap(self, inlet: float) -> float:
        """Scale a fixed spatial map to 85 C. Round down to 10 mW."""
        return math.floor(100 * self.watts * (85 - inlet) / self.rise) / 100


def resistance(eigen: np.ndarray, planes: int, contact: float, k: float, parts: int) -> np.ndarray:
    """Top-down elimination of the through-stack thermal network, in mm² K/W.

    Each slice has one lateral sheet and two half-thickness series resistances.
    Heat enters at the first bond. The insulated logic slab spreads it laterally.
    """

    def slab(load: np.ndarray, thickness: float) -> np.ndarray:
        dz = thickness / parts
        half = 0.5 * dz / k
        for _ in range(parts):
            load = half + 1 / (1 / (load + half) + k * dz * eigen)
        return load

    top = np.full_like(eigen, 3.6 + 0.2)
    for _ in range(planes):
        top = contact + slab(top, 0.010)
    # The uniform mode sees no path through the insulated face.
    bottom = np.zeros_like(eigen)
    dz = 0.015 / parts
    for _ in range(parts):
        g = bottom / (1 + bottom * 0.5 * dz / k) + k * dz * eigen
        bottom = g / (1 + g * 0.5 * dz / k)
    return np.asarray(1 / (1 / top + bottom))


def screen(
    site: Layout,
    panels: int,
    *,
    scale: int = 1,
    parts: int = 4,
    contact: float = 0.82,
    k: float = 0.120,
    fraction: float = 0.5,
    extra: float = 0,
    concentrated: bool = False,
    overlay: bool = False,
    vacant: tuple[int, ...] | None = None,
) -> Heat:
    """Logic-face temperature rise with an isothermal inlet, insulated sides and back."""
    width, height = site.dimensions_mm
    nx, ny = 144 * scale, 128 * scale
    dx, dy = width / nx, height / ny
    x, y = dx * np.arange(nx), dy * np.arange(ny)
    flux = np.zeros((ny, nx))

    def rectangle(left: float, top: float, w: float, h: float, watts: float) -> None:
        # Fractional cell overlaps avoid snapping narrow traces onto the nearest grid cell.
        sx = np.clip((left + w - x) / dx, 0, 1) - np.clip((left - x) / dx, 0, 1)
        sy = np.clip((top + h - y) / dy, 0, 1) - np.clip((top - y) / dy, 0, 1)
        assert abs(sx.sum() * sy.sum() * dx * dy - w * h) < 1e-10
        flux[:] += (watts / (w * h)) * sy[:, None] * sx[None, :]

    if panels not in (14, 15):
        raise ValueError("only the two populated floorplans are defined")
    if vacant is None:
        vacant = (0, 15) if panels == 14 else (0,)
    if len(set(vacant)) != 16 - panels or not set(vacant).issubset(range(16)):
        raise ValueError("unused panel sites must match the floorplan")
    total = site.power(panels) + extra
    ram = fraction * (8 * 1.6 * 0.77 + ROW_ALLOWANCE + extra)
    wires = 1.077402
    # Stress case moves the full steering charge into the compute rectangles.
    compute = panels * 8.192 * 0.54 + (4.444335 + 1.027139 if concentrated else 0)
    # Charge the density-based idle term everywhere. Constrain the remaining
    # non-panel switching power to the parts of each port outside the compute
    # and landing rectangles. For a control, overlay it on the entire die.
    idle = site.area * 55 / 400
    other = total - ram - wires - compute - idle
    # Turn the same panel through 90 degrees on a narrower memory port.
    pw, ph = 1.050624, 0.54648
    if site.array_x / 1000 < pw:
        pw, ph = ph, pw
    if site.array_x / 1000 < pw or site.height / 1000 < ph:
        raise ValueError("panel exceeds the array rectangle")
    panel_area = pw * ph
    free_area = 16 * site.array_x * site.height / 1e6 - panels * panel_area
    assert other >= 0 and free_area > 0
    flux.fill((idle + (other if overlay else 0)) / site.area)
    density = 0.0 if overlay else other / free_area
    for n in range(16):
        row, col = divmod(n, 4)
        left = (RIM + col * site.width) / 1000
        top = (RIM + row * site.height) / 1000
        rectangle(
            left,
            top,
            site.array_x / 1000,
            site.height / 1000,
            density * site.array_x * site.height / 1e6,
        )
        rectangle(
            left + site.array_x / 1000, top, site.strip / 1000, site.height / 1000, wires / 16
        )
        if n in vacant:
            continue
        x0 = left + (site.array_x / 1000 - pw) / 2
        y0 = top + (site.height / 1000 - ph) / 2
        rectangle(x0, y0, pw, ph, compute / panels - density * panel_area)
    assert math.isclose(float(flux.sum()) * dx * dy + ram, total, rel_tol=1e-10)

    # Eigenvalues of the insulated finite-volume negative Laplacian.
    def spectrum(n: int, d: float) -> np.ndarray:
        return (2 / d * np.sin(np.pi * np.arange(n) / (2 * n))) ** 2

    eig = spectrum(nx, dx)[None, :] + spectrum(ny, dy)[:, None]
    response = resistance(eig, site.planes, contact, k, parts)
    rise = idctn(response * dctn(flux, norm="ortho"), norm="ortho")
    # Each memory sheet supplies the same spatially uniform heat at its lower face.
    z = np.arange(site.planes)
    path = 3.8 + (site.planes - z) * 0.010 / k + (site.planes - 1 - z) * contact
    rise += ram * path.mean() / site.area
    series = 3.8 + site.planes * (0.010 / k + contact)
    avg = ((total - ram) * series + ram * path.mean()) / site.area
    assert abs(float(rise.mean()) - avg) < 1e-8
    return Heat(total, avg, float(rise.max()))
