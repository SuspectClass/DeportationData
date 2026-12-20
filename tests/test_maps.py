"""Tests for the dependency-free map helpers."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from deportation.maps import albers, arc, draw_states, label_point, load_state_outlines, project_point


def test_albers_origin_and_symmetry():
    x, y = albers(-96.0, 23.0)           # the projection's origin
    assert abs(float(x)) < 1e-12 and abs(float(y)) < 1e-12
    xe, ye = albers(-90.0, 40.0)
    xw, yw = albers(-102.0, 40.0)
    assert np.isclose(float(xe), -float(xw)) and np.isclose(float(ye), float(yw))   # mirror images about the central meridian
    assert float(ye) > 0


def test_project_point_orders_north_above_south():
    detroit, houston = project_point(-83.5, 42.2), project_point(-95.4, 29.8)
    assert detroit[1] > houston[1]


def test_arc_hits_endpoints_and_bows_to_the_left():
    path = arc((0, 0), (1, 0), bend=0.2)
    assert np.allclose(path[0], (0, 0)) and np.allclose(path[-1], (1, 0))
    assert path[:, 1].max() > 0.05          # positive bend bows toward +y when travelling in +x
    assert arc((0, 0), (1, 0), bend=-0.2)[:, 1].min() < -0.05


def test_draw_states_skips_noncontiguous_and_respects_only(tmp_path):
    square = [[[-90, 40], [-89, 40], [-89, 41], [-90, 41], [-90, 40]]]
    path = tmp_path / "outlines.json"
    path.write_text(json.dumps({"MI": square, "OH": square, "AK": square}))
    outlines = load_state_outlines(path)
    fig, ax = plt.subplots()
    draw_states(ax, outlines)
    assert len([p for p in ax.patches if isinstance(p, Polygon)]) == 2      # AK skipped
    fig2, ax2 = plt.subplots()
    draw_states(ax2, outlines, only=("MI",))
    assert len([p for p in ax2.patches if isinstance(p, Polygon)]) == 1
    plt.close(fig)
    plt.close(fig2)


def test_label_point_offsets_in_points():
    fig, ax = plt.subplots()
    label_point(ax, (0.5, 0.5), "Hello", 10, -4, ha="right", weight="bold")
    note = ax.texts[0]
    assert note.get_text() == "Hello" and note.xyann == (10, -4) and note.get_ha() == "right"
    plt.close(fig)
