"""Dependency-free map helpers for report figures.

These draw simple flow maps with matplotlib only: an Albers equal-area projection, state
outlines from ``data/geography/us_state_outlines_2023_20m.json`` (built by
``scripts/build_state_outlines.py`` from the Census cartographic boundary files), curved flow
arcs, and point labels offset in typographic points so they work at any map scale.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
from matplotlib.patches import Polygon as MplPolygon

NON_CONTIGUOUS = ("AK", "HI", "PR")


def load_state_outlines(path: str | Path) -> dict[str, list[list[list[float]]]]:
    """Return ``{state_abbreviation: [ring, ...]}`` where each ring is ``[[lon, lat], ...]``."""
    outlines: dict[str, list[list[list[float]]]] = json.loads(Path(path).read_text())
    return outlines


def albers(lon, lat, lat1: float = 29.5, lat2: float = 45.5, lat0: float = 23.0, lon0: float = -96.0):
    """Spherical Albers equal-area conic projection on a unit sphere; returns ``(x, y)`` arrays.

    The defaults are the standard conterminous-U.S. parameters.
    """
    lon, lat = np.radians(np.asarray(lon, dtype=float)), np.radians(np.asarray(lat, dtype=float))
    phi1, phi2, phi0, lam0 = map(np.radians, (lat1, lat2, lat0, lon0))
    n = (np.sin(phi1) + np.sin(phi2)) / 2
    c = np.cos(phi1) ** 2 + 2 * n * np.sin(phi1)
    rho0 = np.sqrt(c - 2 * n * np.sin(phi0)) / n
    rho = np.sqrt(c - 2 * n * np.sin(lat)) / n
    theta = n * (lon - lam0)
    return rho * np.sin(theta), rho0 - rho * np.cos(theta)


def project_point(lon: float, lat: float) -> np.ndarray:
    """Project one longitude/latitude to a length-2 array of Albers coordinates."""
    x, y = albers(lon, lat)
    return np.array([float(x), float(y)])


def draw_states(
    ax,
    outlines: Mapping[str, Sequence],
    *,
    fill: str = "#f1efe9",
    edge: str = "#bdb8aa",
    only: Iterable[str] | None = None,
) -> None:
    """Fill state outlines on ``ax`` in Albers coordinates (skips AK, HI and PR; ``only`` restricts the states)."""
    keep = set(only) if only else None
    for abbreviation, rings in outlines.items():
        if abbreviation in NON_CONTIGUOUS or (keep is not None and abbreviation not in keep):
            continue
        for ring in rings:
            points = np.array(ring)
            x, y = albers(points[:, 0], points[:, 1])
            ax.add_patch(MplPolygon(np.column_stack([x, y]), closed=True, facecolor=fill, edgecolor=edge, linewidth=0.6, zorder=1))


def arc(start, end, bend: float = 0.18, n: int = 40) -> np.ndarray:
    """Quadratic Bezier from ``start`` to ``end``, bowed to the left of the direction of travel for positive ``bend``."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    delta = end - start
    control = (start + end) / 2 + bend * np.array([-delta[1], delta[0]])
    t = np.linspace(0, 1, n)[:, None]
    points: np.ndarray = (1 - t) ** 2 * start + 2 * (1 - t) * t * control + t ** 2 * end
    return points


def label_point(
    ax,
    xy,
    text: str,
    dx: float,
    dy: float,
    *,
    ha: str = "left",
    size: float = 9.5,
    weight: str = "normal",
    color: str = "#2b2b2b",
) -> None:
    """Annotate ``xy`` with a white-backed label offset by ``(dx, dy)`` typographic points."""
    ax.annotate(
        text, xy=xy, xytext=(dx, dy), textcoords="offset points", fontsize=size, ha=ha, va="center",
        fontweight=weight, color=color, zorder=8,
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8),
    )
