"""Notebook figure helpers adapted from FlockData's ``flock.plots`` module.

This local copy avoids a runtime dependency on the separate FlockData project
and can later move into a shared report library.
"""

from collections import defaultdict
from pathlib import Path
import re
from textwrap import fill
from typing import TypeAlias

from IPython.display import display
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MplPath
import pandas as pd


SankeyNode: TypeAlias = tuple[int, str]
SankeyNodeInfo: TypeAlias = tuple[str, str]


def create_journey_sankey(
    flows: pd.DataFrame,
    total_journeys: int,
    *,
    title: str,
    footnote: str,
    first_stage_label: str,
    max_detention_stops: int = 3,
    date_period: str | None = None,
) -> Figure | None:
    """Build a proportional journey Sankey figure from summarized flow rows."""
    if flows.empty:
        return None

    node_info: dict[SankeyNode, SankeyNodeInfo] = {}
    incoming: defaultdict[SankeyNode, int] = defaultdict(int)
    outgoing: defaultdict[SankeyNode, int] = defaultdict(int)
    for edge in flows.itertuples(index=False):
        source = (edge.source_stage, edge.source_key)
        target = (edge.target_stage, edge.target_key)
        node_info[source] = (edge.source_label, edge.source_type)
        node_info[target] = (edge.target_label, edge.target_type)
        outgoing[source] += edge.journeys
        incoming[target] += edge.journeys

    stages = sorted({stage for stage, _ in node_info})
    weights = {node: max(incoming[node], outgoing[node]) for node in node_info}
    stage_nodes = {
        stage: sorted(
            [node for node in node_info if node[0] == stage],
            key=lambda node: (node_info[node][1] == "endpoint", -weights[node], node[1]),
        )
        for stage in stages
    }
    counts_per_inch = max(total_journeys, 1) / 6
    gap = counts_per_inch * 0.18
    labels = {
        node: fill(node_info[node][0], 26) + f"\n{weights[node]:,} {'journey' if weights[node] == 1 else 'journeys'}"
        for node in node_info
    }
    slots = {
        node: max(weights[node], len(labels[node].splitlines()) * 0.19 * counts_per_inch)
        for node in node_info
    }
    height = max(
        sum(slots[node] for node in nodes) + gap * (len(nodes) - 1)
        for nodes in stage_nodes.values()
    )
    positions: dict[SankeyNode, tuple[float, float]] = {}
    for stage, nodes in stage_nodes.items():
        y = height
        for node in nodes:
            y -= slots[node]
            positions[node] = (stage, y + (slots[node] - weights[node]) / 2)
            y -= gap

    fig, ax = plt.subplots(figsize=(24, height / counts_per_inch + 3))
    colors = {"apprehension": "#315A7D", "detention": "#428C99", "endpoint": "#8B8178"}
    source_used: defaultdict[SankeyNode, float] = defaultdict(float)
    target_used: defaultdict[SankeyNode, float] = defaultdict(float)
    node_width = 0.025
    for edge in flows.itertuples(index=False):
        source = (edge.source_stage, edge.source_key)
        target = (edge.target_stage, edge.target_key)
        sx, sy = positions[source]
        tx, ty = positions[target]
        sy += source_used[source]
        ty += target_used[target]
        source_used[source] += edge.journeys
        target_used[target] += edge.journeys
        sx += node_width
        mid = (sx + tx) / 2
        width = edge.journeys
        vertices = [
            (sx, sy), (mid, sy), (mid, ty), (tx, ty), (tx, ty + width),
            (mid, ty + width), (mid, sy + width), (sx, sy + width), (sx, sy),
        ]
        codes = [
            MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
            MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
            MplPath.CLOSEPOLY,
        ]
        ax.add_patch(PathPatch(
            MplPath(vertices, codes), facecolor=colors[node_info[target][1]],
            alpha=0.22, edgecolor="none",
        ))
    for node, (x, y) in positions.items():
        _, kind = node_info[node]
        ax.add_patch(Rectangle((x, y), node_width, weights[node], color=colors[kind]))
        ax.text(
            x + node_width + 0.015, y + weights[node] / 2, labels[node], fontsize=10,
            va="center", ha="left", color="#253443",
            bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.5),
        )
    for stage in stages:
        stage_title = first_stage_label if stage == 0 else (
            "Remaining records / outcome" if stage > max_detention_stops
            else f"Detention stint {stage} / outcome"
        )
        ax.text(stage, height + gap * 1.1, stage_title, fontsize=12, fontweight="bold")
    ax.set_xlim(-0.05, max(stages) + 0.95)
    ax.set_ylim(-gap, height + gap * 2)
    ax.axis("off")
    figure_title = f"{title}\n{date_period} · {total_journeys:,} journeys" if date_period else title
    fig.suptitle(figure_title, fontsize=18, x=0.06, ha="left")
    fig.text(0.06, 0.015, footnote, fontsize=11)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.89, bottom=0.09)
    return fig


class FigureManager:
    """Number, save, display, and close a notebook figure."""

    def __init__(self, export_dir, *, number_figures=True):
        self.export_dir = Path(export_dir)
        self.number_figures = number_figures
        self.number = 0

    def render(self, fig, name):
        """Optionally number the title, then save and display by semantic name."""
        if self.number_figures:
            self.number += 1
            title_artist = fig._suptitle or next(
                (axis.title for axis in fig.axes if axis.get_title()), None)
            if title_artist is None:
                raise ValueError(f'Figure {name!r} has no title to number')
            title = re.sub(r'^Figure\s+\d+\.\s*', '', title_artist.get_text())
            title_artist.set_text(f'Figure {self.number}. {title}')
        image_name = f'{name}.png'
        self.export_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(self.export_dir / image_name, dpi=180, bbox_inches='tight')
        display(fig, metadata={'filename': image_name})
        plt.close(fig)
