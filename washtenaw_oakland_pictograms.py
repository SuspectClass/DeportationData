"""Alternative pictogram graphics for the Washtenaw vs. Oakland detention comparison.

Reads the TSVs written by ``ice_detainer_responses_oakland_vs_washtenaw_report`` (so run that notebook first) and writes
PNGs to ``exports/analysis-oakland-vs-washtenaw-responses/alternatives``. Not part of the report; for comparing designs.

Wee People icons: ProPublica and Alberto Cairo. The font must be credited and its shapes may not be
altered (the project copy lives in ``data/fonts/weepeople`` with its LICENSE). Icons here are only
colored and scaled.
"""
from __future__ import annotations

import os
import random
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fontTools.ttLib import TTFont
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deportation.config import BASE_DIR
from deportation.refusals import wilson_interval

ANALYSIS_DIR = Path(BASE_DIR) / "exports" / "analysis-oakland-vs-washtenaw-responses"
OUT_DIR = ANALYSIS_DIR / "alternatives"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FONT_PATH = Path(BASE_DIR) / "data" / "fonts" / "weepeople" / "weepeople.ttf"
CREDIT = "Icons: Wee People by ProPublica and Alberto Cairo"

TEAL, RED, GRAY = "#00798c", "#d1495b", "#cfcfcf"
INK = "#222222"

# ---------------------------------------------------------------- numbers from the notebook outputs
scenarios = pd.read_csv(ANALYSIS_DIR / "washtenaw_oakland_counterfactual_scenarios.tsv", sep="\t")
primary = scenarios.iloc[0]
H = int(primary["horizon_days"])
W_N, W_K = int(primary["washtenaw_individuals"]), int(primary["washtenaw_detained"])
O_N, O_K = int(primary["oakland_individuals"]), int(primary["oakland_detained"])
W_RATE, O_RATE = 100 * W_K / W_N, 100 * O_K / O_N
W_LO, W_HI = (100 * v for v in wilson_interval(W_K, W_N))
O_LO, O_HI = (100 * v for v in wilson_interval(O_K, O_N))
EXPECTED = int(round(primary["oakland_expected_at_washtenaw_rate"]))
FEWER = O_K - EXPECTED
# Cross-check against the person-level file so the pictograms cannot drift from the notebook:
# recompute each county's detained count from first-request dates and days to first stay.
people = pd.read_csv(ANALYSIS_DIR / "washtenaw_oakland_individuals.tsv", sep="\t", parse_dates=["detainer_prepare_date"])
cutoff = pd.Timestamp(pd.read_csv(ANALYSIS_DIR / "washtenaw_oakland_requests.tsv", sep="\t")["first_stay_book_in_date"].max()) - pd.Timedelta(days=H)
observable = people[people["detainer_prepare_date"] <= cutoff].assign(detained=lambda d: d["days_to_first_stay"].le(H))
recomputed = observable.groupby("county_name")["detained"].agg(["size", "sum"])
assert (int(recomputed.loc["Washtenaw County", "size"]), int(recomputed.loc["Washtenaw County", "sum"])) == (W_N, W_K), recomputed
assert (int(recomputed.loc["Oakland County", "size"]), int(recomputed.loc["Oakland County", "sum"])) == (O_N, O_K), recomputed
print(f"{H}-day window: Washtenaw {W_K}/{W_N} ({W_RATE:.1f}%), Oakland {O_K}/{O_N} ({O_RATE:.1f}%), expected {EXPECTED}, fewer {FEWER}")

# ---------------------------------------------------------------- icon helpers
def draw_generic_person(ax, cx, base, h, color):
    """A simple person pictogram (head, torso, arms, legs) in axes units."""
    ax.add_patch(Circle((cx, base + 0.88 * h), 0.11 * h, color=color, lw=0))
    ax.add_patch(FancyBboxPatch((cx - 0.15 * h, base + 0.40 * h), 0.30 * h, 0.36 * h,
                                boxstyle=f"round,pad=0,rounding_size={0.07 * h}", color=color, lw=0))
    for side in (-1, 1):
        ax.add_patch(FancyBboxPatch((cx + side * 0.215 * h - 0.04 * h, base + 0.42 * h), 0.08 * h, 0.32 * h,
                                    boxstyle=f"round,pad=0,rounding_size={0.04 * h}", color=color, lw=0))
        ax.add_patch(Rectangle((cx + side * 0.075 * h - 0.06 * h, base), 0.12 * h, 0.42 * h, color=color, lw=0))


_font = TTFont(str(FONT_PATH))
_cmap = _font.getBestCmap()
PEOPLE_CHARS = [chr(c) for c in sorted(_cmap) if chr(c).isalpha()]
_glyf, _upem = _font["glyf"], _font["head"].unitsPerEm
TALLEST_EM = max(_glyf[_cmap[ord(ch)]].yMax for ch in PEOPLE_CHARS) / _upem
FONT_PROPS = FontProperties(fname=str(FONT_PATH))


def draw_wee_person(ax, cx, base, h, color, char):
    """One Wee People glyph; ``h`` is the height (axes units = inches) allotted to the tallest glyph."""
    size_pt = h * 72 / TALLEST_EM
    ax.text(cx, base, char, fontproperties=FONT_PROPS, fontsize=size_pt, color=color, ha="center", va="baseline")


def person_sequence(n, seed=7):
    """A fixed, reproducible assignment of distinct-looking people to grid cells."""
    rng = random.Random(seed)
    chars = []
    while len(chars) < n:
        block = PEOPLE_CHARS[:]
        rng.shuffle(block)
        chars.extend(block)
    return chars[:n]


def wrap_text(text, fig_w, fontsize, x=0.5, bold=False):
    """Wrap to the canvas width (from ``x`` to a 0.5in right margin); bold text is wider per character."""
    chars = max(20, int((fig_w - x - 0.5) * 72 / (fontsize * (0.68 if bold else 0.58))))
    return "\n".join(textwrap.fill(par, chars) for par in text.split("\n"))


def wrapped(ax, x, y, text, fig_w, fontsize, **kwargs):
    """Draw wrapped text with its top at ``y``; returns the line count."""
    body = wrap_text(text, fig_w, fontsize, x, bold=kwargs.get("fontweight") == "bold")
    ax.text(x, y, body, fontsize=fontsize, ha="left", va="top", linespacing=1.35, **kwargs)
    return body.count("\n") + 1


def title_height(n_lines, fontsize):
    """Inches taken by ``n_lines`` of title text at ``fontsize`` (linespacing 1.35)."""
    return n_lines * fontsize * 1.35 / 72


def canvas(width_in, height_in):
    fig = plt.figure(figsize=(width_in, height_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width_in)
    ax.set_ylim(0, height_in)
    ax.axis("off")
    return fig, ax


def bottom_up_cells(k, rows, cols):
    """Cell indices (row-major from top) highlighted when filling from the bottom row up, left to right."""
    chosen = []
    for r in range(rows - 1, -1, -1):
        for c in range(cols):
            if len(chosen) < k:
                chosen.append(r * cols + c)
    return set(chosen)


# ---------------------------------------------------------------- A and B: per-100 arrays
def per_100(kind: str, path: Path):
    fig_w, fig_h = 11, 7.7
    fig, ax = canvas(fig_w, fig_h)
    pitch_x, pitch_y, icon_h = 0.40, 0.42, 0.36
    left_x = [0.9, 6.2]
    top = 5.95
    chars = person_sequence(100)
    panels = [
        ("Washtenaw County", TEAL, round(W_RATE), f"{W_K} of {W_N} people ({W_RATE:.1f}%; plausible range {W_LO:.0f}%–{W_HI:.0f}%)"),
        ("Oakland County", RED, round(O_RATE), f"{O_K} of {O_N} people ({O_RATE:.1f}%; plausible range {O_LO:.0f}%–{O_HI:.0f}%)"),
    ]
    wrapped(ax, 0.5, fig_h - 0.2, f"Of every 100 people with an ICE detainer request, how many were detained by ICE within {H} days?",
            fig_w, 15, fontweight="bold", color=INK)
    for x0, (name, color, k, detail) in zip(left_x, panels):
        ax.text(x0, top + 0.2, f"{name}: {k} of 100", fontsize=14, fontweight="bold", color=color, ha="left", va="center")
        highlighted = bottom_up_cells(k, 10, 10)
        for i in range(100):
            r, c = divmod(i, 10)
            cx = x0 + c * pitch_x + pitch_x / 2
            base = top - (r + 1) * pitch_y + 0.04
            fill = color if i in highlighted else GRAY
            if kind == "generic":
                draw_generic_person(ax, cx, base, icon_h, fill)
            else:
                draw_wee_person(ax, cx, base, icon_h, fill, chars[i])
        ax.text(x0, top - 10 * pitch_y - 0.28, detail, fontsize=10, color=INK, ha="left", va="center")
    wrapped(ax, 0.5, 1.2, "Each figure stands for 1% of the people with a detainer request in that county, rounded to the nearest 1%. "
                          "Counts and ranges (95% Wilson interval) are below each grid. "
                          f"Washtenaw's rate rests on only {W_N} people, so its true rate could plausibly be anywhere in the range shown.",
            fig_w, 9, color="#555555")
    wrapped(ax, 0.5, 0.5, "Source: ICE detainer and detention-stay data (Deportation Data Project), Jan 2025–Jul 2026, first request per person. "
                          + (CREDIT if kind == "wee" else ""), fig_w, 8, color="#777777")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", path)


# ---------------------------------------------------------------- C: one icon per person
def every_person(path: Path):
    cols = 32
    w_rows, o_rows = int(np.ceil(W_N / cols)), int(np.ceil(O_N / cols))
    pitch_x, pitch_y, icon_h = 0.30, 0.50, 0.44
    fig_w = cols * pitch_x + 1.0
    title = f"Every person with an ICE detainer request, and whether ICE detained them within {H} days"
    title_h = title_height(wrap_text(title, fig_w, 14, bold=True).count("\n") + 1, 14)
    head = 0.2 + title_h + 0.75
    block_gap = 0.75
    fig_h = head + w_rows * pitch_y + block_gap + o_rows * pitch_y + 1.0
    fig, ax = canvas(fig_w, fig_h)
    chars = person_sequence(max(W_N, O_N), seed=11)
    wrapped(ax, 0.5, fig_h - 0.2, title, fig_w, 14, fontweight="bold", color=INK)
    ax.text(0.5, fig_h - 0.2 - title_h - 0.12, "One figure = one person. Colored figures were detained.", fontsize=10.5, color="#555555", ha="left", va="center")
    y = fig_h - head
    for name, n, k, color, rate in [("Washtenaw County", W_N, W_K, TEAL, W_RATE), ("Oakland County", O_N, O_K, RED, O_RATE)]:
        rows = int(np.ceil(n / cols))
        ax.text(0.5, y + 0.12, f"{name}: {k} of {n} detained ({rate:.1f}%)", fontsize=12.5, fontweight="bold", color=color, ha="left", va="center")
        for i in range(n):
            r, c = divmod(i, cols)
            cx = 0.5 + c * pitch_x + pitch_x / 2
            base = y - (r + 1) * pitch_y + 0.04
            draw_wee_person(ax, cx, base, icon_h, color if i < k else GRAY, chars[i])
        y -= rows * pitch_y + block_gap
    wrapped(ax, 0.5, 0.8, f"Washtenaw has far fewer people with detainer requests, so its rate is less certain (plausible range {W_LO:.0f}%–{W_HI:.0f}%). "
                          f"Oakland: {O_LO:.0f}%–{O_HI:.0f}%.", fig_w, 9, color="#555555")
    wrapped(ax, 0.5, 0.45, f"Source: ICE detainer and detention-stay data (Deportation Data Project), Jan 2025–Jul 2026. {CREDIT}",
            fig_w, 8, color="#777777")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", path)


# ---------------------------------------------------------------- D: counterfactual on Oakland's people
def counterfactual(path: Path):
    cols = 31
    rows = int(np.ceil(O_N / cols))
    pitch_x, pitch_y, icon_h = 0.31, 0.50, 0.44
    fig_w = cols * pitch_x + 1.0
    d_title = "Oakland County: how many fewer people would have been detained at Washtenaw's rate?"
    d_sub = (f"{O_N} people with a detainer request in Oakland; {O_K} were detained by ICE within {H} days. "
             f"At Washtenaw's {W_RATE:.1f}% rate, about {EXPECTED} would have been.")
    t_h = title_height(wrap_text(d_title, 11.2, 14, bold=True).count("\n") + 1, 14)
    s_h = title_height(wrap_text(d_sub, 11.2, 10.5).count("\n") + 1, 10.5)
    head, foot = 0.2 + t_h + 0.1 + s_h + 0.2 + 3 * 0.34 + 0.35, 1.15
    fig_h = head + rows * pitch_y + foot
    fig, ax = canvas(fig_w, fig_h)
    chars = person_sequence(O_N, seed=13)
    wrapped(ax, 0.5, fig_h - 0.2, d_title, fig_w, 14, fontweight="bold", color=INK)
    wrapped(ax, 0.5, fig_h - 0.2 - t_h - 0.1, d_sub, fig_w, 10.5, color="#555555")
    legend_top = fig_h - 0.2 - t_h - 0.1 - s_h - 0.3
    legend = [(TEAL, f"{EXPECTED} would still be detained at Washtenaw's rate"),
              (RED, f"{FEWER} would not have been detained at Washtenaw's rate (but were detained in Oakland)"),
              (GRAY, f"{O_N - O_K} not detained within {H} days in Oakland (so not detained at either rate)")]
    for j, (color, label) in enumerate(legend):
        ly = legend_top - j * 0.34
        draw_wee_person(ax, 0.65, ly - 0.14, 0.30, color, "A")
        ax.text(0.95, ly, label, fontsize=11, color=INK, ha="left", va="center")
    fills = [TEAL] * EXPECTED + [RED] * FEWER + [GRAY] * (O_N - O_K)
    top = fig_h - head
    for i in range(O_N):
        r, c = divmod(i, cols)
        cx = 0.5 + c * pitch_x + pitch_x / 2
        base = top - (r + 1) * pitch_y + 0.04
        draw_wee_person(ax, cx, base, icon_h, fills[i], chars[i])
    wrapped(ax, 0.5, 0.95, f"Illustrative: icons show counts, not particular people. The Washtenaw rate rests on {W_N} people; given that uncertainty, the number "
                           f"of fewer detentions is roughly {int(round(primary['fewer_detained_low']))}–{int(round(primary['fewer_detained_high']))}.\n"
                           "This is an accounting at a different rate, not proof that the same people would have had different outcomes.",
            fig_w, 9, color="#555555")
    wrapped(ax, 0.5, 0.4, f"Source: ICE detainer and detention-stay data (Deportation Data Project), Jan 2025–Jul 2026. {CREDIT}",
            fig_w, 8, color="#777777")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", path)


# ---------------------------------------------------------------- E: monthly bars made of stacked people
def monthly_stacks(path: Path):
    """Counterpart of the cumulative counterfactual line chart: per month of first request, a stack of Oakland people
    actually detained (red) beside a stack of the number expected at Washtenaw's rate (teal)."""
    monthly = pd.read_csv(ANALYSIS_DIR / "washtenaw_oakland_counterfactual_by_month.tsv", sep="\t", parse_dates=["month"])
    assert int(monthly["detained"].sum()) == O_K, (monthly["detained"].sum(), O_K)
    # Whole people only (no clipped icons): round the running total so the stacks add up to the overall expected count.
    running = monthly["expected_at_washtenaw_rate"].cumsum().round().astype(int)
    monthly["expected_people"] = running.diff().fillna(running.iloc[0]).astype(int)
    assert int(monthly["expected_people"].sum()) == EXPECTED, (monthly["expected_people"].sum(), EXPECTED)

    n_months = len(monthly)
    pitch_x, pitch_y, icon_h = 0.27, 0.28, 0.26
    group_w = 2 * pitch_x + 0.2
    left, right = 1.0, 0.5
    fig_w = left + n_months * group_w + right
    tallest = int(max(monthly["detained"].max(), monthly["expected_people"].max()))
    plot_h = (int(np.ceil(tallest / 5)) * 5) * pitch_y
    title = "Oakland County people detained by ICE each month, compared with the number expected at Washtenaw's rate"
    title_h = title_height(wrap_text(title, fig_w, 14, bold=True).count("\n") + 1, 14)
    head = 0.2 + title_h + 0.95
    foot = 1.75
    fig_h = head + plot_h + 0.55 + foot
    fig, ax = canvas(fig_w, fig_h)
    wrapped(ax, 0.5, fig_h - 0.2, title, fig_w, 14, fontweight="bold", color=INK)

    # legend
    ly = fig_h - 0.2 - title_h - 0.3
    for j, (color, label) in enumerate([(RED, f"Oakland, actual: {O_K} people detained within {H} days"),
                                        (TEAL, f"Expected at Washtenaw's {W_RATE:.1f}% rate: {EXPECTED} people ({FEWER} fewer)")]):
        draw_wee_person(ax, 0.62, ly - j * 0.36 - 0.14, 0.3, color, "A")
        ax.text(0.9, ly - j * 0.36, label, fontsize=11, color=INK, ha="left", va="center")

    base = foot + 0.55
    for n in range(0, int(np.ceil(tallest / 5)) * 5 + 1, 5):
        y = base + n * pitch_y
        ax.plot([left - 0.1, fig_w - right], [y, y], color="#e3e3e3", lw=0.8, zorder=0)
        ax.text(left - 0.18, y, str(n), fontsize=9, color="#666666", ha="right", va="center")
    ax.text(0.2, base + plot_h / 2, "People (one figure each)", rotation=90, fontsize=10, color="#555555", ha="center", va="center")

    chars = person_sequence(60, seed=17)
    partial = monthly["month"].max()
    for i, row in monthly.iterrows():
        gx = left + i * group_w
        for col, (n, color) in enumerate([(int(row["detained"]), RED), (int(row["expected_people"]), TEAL)]):
            cx = gx + col * pitch_x + pitch_x / 2
            for k in range(n):
                draw_wee_person(ax, cx, base + k * pitch_y + 0.01, icon_h, color, chars[(k + 7 * i + 13 * col) % len(chars)])
        label = f"{row['month']:%b}" + (f"\n{row['month']:%Y}" if row["month"].month == 1 or i == 0 else "")
        label += "*" if row["month"] == partial else ""
        ax.text(gx + group_w / 2 - 0.07, base - 0.12, label, fontsize=8.5, color="#444444", ha="center", va="top")
    wrapped(ax, 0.5, 1.4, "Month of the person's first detainer request. Washtenaw-rate figures are the expected count rounded to whole people. "
                           f"The Washtenaw rate rests on {W_N} people (plausible range {W_LO:.0f}%–{W_HI:.0f}%).\n"
                           "* Partial month (requests through early July 2026 only). Figures are illustrative and do not depict actual people. "
                           "This is an accounting at a different rate, not proof that the same people would have had different outcomes.",
            fig_w, 9, color="#555555")
    wrapped(ax, 0.5, 0.4, f"Source: ICE detainer and detention-stay data (Deportation Data Project). {CREDIT}", fig_w, 8, color="#777777")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", path)


# ---------------------------------------------------------------- F: cumulative bars made of stacked people
PEOPLE_PER_FIGURE = 5


def cumulative_stacks(path: Path):
    """Cumulative counterpart of the monthly stacks: each figure stands for ``PEOPLE_PER_FIGURE`` people.

    Stacks are rounded to the nearest whole figure (a figure is never clipped or reshaped, per the font license);
    exact totals are printed on the final stacks.
    """
    monthly = pd.read_csv(ANALYSIS_DIR / "washtenaw_oakland_counterfactual_by_month.tsv", sep="\t", parse_dates=["month"])
    assert int(monthly["cumulative_detained"].iloc[-1]) == O_K, (monthly["cumulative_detained"].iloc[-1], O_K)
    assert int(round(monthly["cumulative_expected_at_washtenaw_rate"].iloc[-1])) == EXPECTED
    monthly["fig_actual"] = (monthly["cumulative_detained"] / PEOPLE_PER_FIGURE).round().astype(int)
    monthly["fig_expected"] = (monthly["cumulative_expected_at_washtenaw_rate"] / PEOPLE_PER_FIGURE).round().astype(int)

    n_months = len(monthly)
    pitch_x, pitch_y, icon_h = 0.25, 0.2, 0.19
    group_w = 2 * pitch_x + 0.18
    left, right = 1.0, 2.6
    fig_w = left + n_months * group_w + right
    axis_max_people = int(np.ceil(monthly["cumulative_detained"].max() / 50)) * 50
    plot_h = (axis_max_people / PEOPLE_PER_FIGURE) * pitch_y
    title = "Oakland County people detained by ICE, cumulative, compared with the number expected at Washtenaw's rate"
    title_h = title_height(wrap_text(title, fig_w, 14, bold=True).count("\n") + 1, 14)
    head = 0.2 + title_h + 1.3
    foot = 1.75
    fig_h = head + plot_h + 0.55 + foot
    fig, ax = canvas(fig_w, fig_h)
    wrapped(ax, 0.5, fig_h - 0.2, title, fig_w, 14, fontweight="bold", color=INK)

    ly = fig_h - 0.2 - title_h - 0.3
    for j, (color, label) in enumerate([(RED, f"Oakland, actual: {O_K} people detained within {H} days"),
                                        (TEAL, f"Expected at Washtenaw's {W_RATE:.1f}% rate: {EXPECTED} people ({FEWER} fewer)")]):
        draw_wee_person(ax, 0.62, ly - j * 0.36 - 0.14, 0.3, color, "A")
        ax.text(0.9, ly - j * 0.36, label, fontsize=11, color=INK, ha="left", va="center")
    ax.text(0.9, ly - 2 * 0.36, f"Each figure = {PEOPLE_PER_FIGURE} people, rounded to the nearest figure (exact totals are labeled).",
            fontsize=10, color="#555555", ha="left", va="center")

    base = foot + 0.55
    for n in range(0, axis_max_people + 1, 50):
        y = base + (n / PEOPLE_PER_FIGURE) * pitch_y
        ax.plot([left - 0.1, left + n_months * group_w], [y, y], color="#e3e3e3", lw=0.8, zorder=0)
        ax.text(left - 0.18, y, str(n), fontsize=9, color="#666666", ha="right", va="center")
    ax.text(0.2, base + plot_h / 2, "Cumulative people detained", rotation=90, fontsize=10, color="#555555", ha="center", va="center")

    chars = person_sequence(80, seed=19)
    partial = monthly["month"].max()
    last_x = {}
    for i, row in monthly.iterrows():
        gx = left + i * group_w
        for col, (n, color) in enumerate([(int(row["fig_actual"]), RED), (int(row["fig_expected"]), TEAL)]):
            cx = gx + col * pitch_x + pitch_x / 2
            last_x[col] = cx
            for k in range(n):
                draw_wee_person(ax, cx, base + k * pitch_y + 0.01, icon_h, color, chars[(k + 5 * i + 11 * col) % len(chars)])
        label = f"{row['month']:%b}" + (f"\n{row['month']:%Y}" if row["month"].month == 1 or i == 0 else "")
        label += "*" if row["month"] == partial else ""
        ax.text(gx + group_w / 2 - 0.09, base - 0.12, label, fontsize=8.5, color="#444444", ha="center", va="top")

    # exact totals above the final stacks, and a bracket for the gap
    last = monthly.iloc[-1]
    top_red = base + last["fig_actual"] * pitch_y + 0.05
    top_teal = base + last["fig_expected"] * pitch_y + 0.05
    ax.text(last_x[0], top_red + 0.08, f"{O_K}", fontsize=12, fontweight="bold", color=RED, ha="center", va="bottom")
    ax.text(last_x[1], top_teal + 0.08, f"{EXPECTED}", fontsize=12, fontweight="bold", color=TEAL, ha="center", va="bottom")
    bx = last_x[1] + 0.32
    ax.annotate("", xy=(bx, top_red), xytext=(bx, top_teal), arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.4))
    ax.text(bx + 0.12, (top_red + top_teal) / 2, f"{FEWER} fewer\ndetained", fontsize=12, fontweight="bold", color=INK, ha="left", va="center")

    wrapped(ax, 0.5, 1.4, "Month of the person's first detainer request. Washtenaw-rate figures show the expected count at that rate "
                          f"(Washtenaw rests on {W_N} people; plausible range {W_LO:.0f}%–{W_HI:.0f}%, i.e. roughly "
                          f"{int(round(primary['fewer_detained_low']))}–{int(round(primary['fewer_detained_high']))} fewer detentions).\n"
                          "* Partial month (requests through early July 2026 only). Figures are illustrative and do not depict actual people. "
                          "This is an accounting at a different rate, not proof that the same people would have had different outcomes.",
            fig_w, 9, color="#555555")
    wrapped(ax, 0.5, 0.4, f"Source: ICE detainer and detention-stay data (Deportation Data Project). {CREDIT}", fig_w, 8, color="#777777")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    per_100("generic", OUT_DIR / "A_per100_generic_icons.png")
    per_100("wee", OUT_DIR / "B_per100_wee_people.png")
    every_person(OUT_DIR / "C_every_person_wee_people.png")
    counterfactual(OUT_DIR / "D_oakland_counterfactual_wee_people.png")
    monthly_stacks(OUT_DIR / "E_monthly_stacks_wee_people.png")
    cumulative_stacks(OUT_DIR / "F_cumulative_stacks_wee_people.png")
