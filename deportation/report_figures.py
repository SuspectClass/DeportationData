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


def _add_ribbon(ax, sx: float, sy: float, tx: float, ty: float, width: float, facecolor: str, alpha: float) -> None:
    """Draw one Sankey ribbon of constant ``width`` from (sx, sy) to (tx, ty) with an S-shaped curve."""
    mid = (sx + tx) / 2
    vertices = [
        (sx, sy), (mid, sy), (mid, ty), (tx, ty), (tx, ty + width),
        (mid, ty + width), (mid, sy + width), (sx, sy + width), (sx, sy),
    ]
    codes = [
        MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(MplPath(vertices, codes), facecolor=facecolor, alpha=alpha, edgecolor="none"))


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
        _add_ribbon(ax, sx + node_width, sy, tx, ty, edge.journeys, colors[node_info[target][1]], 0.22)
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


def create_layered_sankey(
    paths: pd.DataFrame,
    stages: list[str],
    stage_titles: list[str],
    *,
    color_col: str,
    colors: dict[str, str],
    color_order: list[str],
    title: str,
    footnote: str,
    count_col: str = "n",
    tail_nodes: dict[str, list[str]] | None = None,
    hatched_stage: str | None = None,
    node_unit: str = "",
    figsize: tuple[float, float] = (15, 8.5),
) -> Figure | None:
    """Build a proportional Sankey from path counts, one column per stage.

    ``paths`` has one row per distinct path with a column for each name in ``stages``,
    a ``color_col`` whose values key ``colors`` (ribbons are colored by it through every
    link), and a ``count_col`` of people/records. ``tail_nodes`` lists node names to place
    last in a stage (for example "Other" and "No recorded outcome"). The ``hatched_stage``
    node is drawn hatched to mark a node that is inferred rather than recorded.
    """
    if paths.empty:
        return None
    tail_nodes = tail_nodes or {}
    total = paths[count_col].sum()
    sizes = {stage: paths.groupby(stage)[count_col].sum().sort_values(ascending=False) for stage in stages}
    order = {
        stage: [n for n in sizes[stage].index if n not in tail_nodes.get(stage, [])]
        + [n for n in tail_nodes.get(stage, []) if n in sizes[stage].index]
        for stage in stages
    }
    gap = total * 0.02
    label_slot = total * 0.056          # vertical room a two-line label needs, in data units
    slots = {(stage, n): max(sizes[stage][n], label_slot) for stage in stages for n in order[stage]}
    height = max(sum(slots[(stage, n)] for n in order[stage]) + gap * (len(order[stage]) - 1) for stage in stages)
    positions: dict[tuple[str, str], tuple[float, float]] = {}
    for column, stage in enumerate(stages):
        used = sum(slots[(stage, n)] for n in order[stage]) + gap * (len(order[stage]) - 1)
        y = (height + used) / 2
        for n in order[stage]:
            y -= slots[(stage, n)]
            positions[(stage, n)] = (column, y + (slots[(stage, n)] - sizes[stage][n]) / 2)
            y -= gap

    fig, ax = plt.subplots(figsize=figsize)
    node_width = 0.045
    for column in range(len(stages) - 1):
        a, b = stages[column], stages[column + 1]
        link = paths.groupby([a, b, color_col])[count_col].sum().reset_index()
        link["a_y"] = link[a].map(lambda v: positions[(a, v)][1])
        link["b_y"] = link[b].map(lambda v: positions[(b, v)][1])
        link["color_rank"] = link[color_col].map(color_order.index)
        out_offset: dict[int, float] = {}
        for source, group in link.groupby(a):
            cursor = positions[(a, source)][1] + sizes[a][source]
            for idx, row in group.sort_values(["b_y", "color_rank"], ascending=[False, True]).iterrows():
                cursor -= row[count_col]
                out_offset[idx] = cursor
        in_offset: dict[int, float] = {}
        for target, group in link.groupby(b):
            cursor = positions[(b, target)][1] + sizes[b][target]
            for idx, row in group.sort_values(["a_y", "color_rank"], ascending=[False, True]).iterrows():
                cursor -= row[count_col]
                in_offset[idx] = cursor
        for idx, row in link.iterrows():
            sx = positions[(a, row[a])][0] + node_width * (1.6 if a == hatched_stage else 1)
            tx = positions[(b, row[b])][0]
            _add_ribbon(ax, sx, out_offset[idx], tx, in_offset[idx], row[count_col], colors[row[color_col]], 0.42)

    last_column = len(stages) - 1
    for (stage, name), (x, y) in positions.items():
        weight = sizes[stage][name]
        hatched = stage == hatched_stage
        width = node_width * (1.6 if hatched else 1)
        ax.add_patch(Rectangle((x, y), width, weight, facecolor="#2b2b2b" if hatched else "#555555",
                               edgecolor="white" if hatched else "none", hatch="////" if hatched else None, linewidth=0))
        label = fill(name, 30) + f"\n{weight:,}{node_unit}"
        if hatched:
            ax.text(x + width / 2, y + weight + gap * 0.6, label, ha="center", va="bottom", fontsize=11, fontweight="bold", color="#253443")
        elif x == 0:
            ax.text(x - 0.02, y + weight / 2, label, ha="right", va="center", fontsize=10.5, color="#253443")
        else:
            ax.text(x + width + 0.02, y + weight / 2, label, ha="left", va="center", fontsize=10, color="#253443",
                    bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.2))
    for column, stage_title in enumerate(stage_titles):
        ax.text(column + (0 if column == 0 else node_width / 2), height + gap * 2.5, stage_title, fontsize=11.5, fontweight="bold",
                ha="left" if column == 0 else "center", color="#444444")
    ax.set_xlim(-0.6, last_column + 0.75)
    ax.set_ylim(-gap, height + gap * 5)
    ax.axis("off")
    fig.suptitle(title, x=0.04, ha="left", fontsize=16, fontweight="bold")
    fig.text(0.04, 0.01, fill(footnote, 190), fontsize=8.8, color="#555555", va="bottom")
    fig.subplots_adjust(left=0.03, right=0.99, top=0.9, bottom=0.08)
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
