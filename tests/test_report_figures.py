"""Tests for shared report figure construction."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Rectangle
import pandas as pd

from deportation.report_figures import create_journey_sankey, create_layered_sankey


def sample_flows():
    return pd.DataFrame(
        [
            (0, "city:a", "Oakland", "apprehension", 1, "facility:b", "North Lake", "detention", 2),
            (1, "facility:b", "North Lake", "detention", 2, "outcome:c", "Released", "endpoint", 2),
        ],
        columns=[
            "source_stage", "source_key", "source_label", "source_type", "target_stage",
            "target_key", "target_label", "target_type", "journeys",
        ],
    )


def test_create_journey_sankey_draws_nodes_flows_and_configured_labels():
    fig = create_journey_sankey(
        sample_flows(), 2,
        title="Oakland journeys",
        footnote="Width = journeys.",
        first_stage_label="Apprehension",
        date_period="2025-01-01 to 2025-12-31",
    )

    assert fig is not None
    assert fig._suptitle.get_text() == "Oakland journeys\n2025-01-01 to 2025-12-31 · 2 journeys"
    assert len([patch for patch in fig.axes[0].patches if isinstance(patch, Rectangle)]) == 3
    assert len([patch for patch in fig.axes[0].patches if isinstance(patch, PathPatch)]) == 2
    assert {text.get_text() for text in fig.axes[0].texts} >= {
        "Apprehension", "Detention stint 1 / outcome", "Detention stint 2 / outcome",
    }
    plt.close(fig)


def test_create_journey_sankey_returns_none_for_empty_flows():
    assert create_journey_sankey(
        pd.DataFrame(), 0,
        title="Empty", footnote="", first_stage_label="Apprehension",
    ) is None


def test_create_layered_sankey_preserves_totals_and_hatches_marked_stage():
    paths = pd.DataFrame(
        [("A", "Hub", "X", 3), ("A", "Hub", "Y", 1), ("B", "Hub", "X", 2)],
        columns=["origin", "hub", "outcome", "n"],
    )
    paths["color"] = paths["origin"]
    fig = create_layered_sankey(
        paths, ["origin", "hub", "outcome"], ["Origin", "Hub", "Outcome"],
        color_col="color", colors={"A": "#00798c", "B": "#d1495b"}, color_order=["A", "B"],
        title="Layered", footnote="Note.", hatched_stage="hub", tail_nodes={"outcome": ["Y"]},
    )

    assert fig is not None
    ax = fig.axes[0]
    nodes = [p for p in ax.patches if isinstance(p, Rectangle)]
    ribbons = [p for p in ax.patches if isinstance(p, PathPatch)]
    assert len(nodes) == 5 and len(ribbons) == 5   # origin->hub: A and B; hub->outcome: X from A, X from B, Y from A
    assert sorted(round(p.get_height()) for p in nodes if p.get_hatch()) == [6]
    assert fig._suptitle.get_text() == "Layered"
    plt.close(fig)


def test_create_layered_sankey_returns_none_for_empty_paths():
    assert create_layered_sankey(
        pd.DataFrame(columns=["origin", "hub", "n", "color"]), ["origin", "hub"], ["O", "H"],
        color_col="color", colors={}, color_order=[], title="Empty", footnote="",
    ) is None
