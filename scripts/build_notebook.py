"""Script to generate deportation_data_analysis.ipynb using nbformat.

Ensures proper notebook format, metadata, and cell structure conforming
to the patterns used in NoviDems notebooks.
"""

import os
import nbformat as nbf

def create_notebook():
    nb = nbf.v4.new_notebook()
    
    # Set notebook metadata
    nb.metadata = {
        'kernelspec': {
            'display_name': 'Python (DeportationData .venv)',
            'language': 'python',
            'name': 'deportation-data'
        },
        'language_info': {
            'codemirror_mode': {'name': 'ipython', 'version': 3},
            'file_extension': '.py',
            'mimetype': 'text/x-python',
            'name': 'python',
            'nbconvert_exporter': 'python',
            'pygments_lexer': 'ipython3',
            'version': '3.14.7'
        }
    }

    cells = []

    # Cell 0: Markdown
    cells.append(nbf.v4.new_markdown_cell("""# ICE Deportation & Detention Data Analysis

Analysis of administrative immigration enforcement, detainer requests, and detention operations using the [Deportation Data Project](https://deportationdata.org) core datasets.

### Reference & Documentation
- **Codebook**: [https://deportationdata.org/docs/ice/codebook.html](https://deportationdata.org/docs/ice/codebook.html)
- **Preprint**: [Graeme Blair, David Hausman, Phil Neff (2025/2026)](https://deportationdata.org/docs/ice/ice-data-preprint.pdf)
- **Core Datasets (Parquet)**:
  1. `arrests-latest.parquet` (~896k records) — All ICE administrative arrests.
  2. `detainers-latest.parquet` (~740k records) — Requests to state/local jails to hold noncitizens.
  3. `detention-stays-latest.parquet` (~1.26M records) — Continuous periods in detention (consolidated stays).
  4. `detention-stints-latest.parquet` (~3.20M records) — Individual detention center book-ins and facility transfers.
  5. `joined-arrests-detention-stays-latest.parquet` (~886k records) — Arrests linked with subsequent detention stays.

### Key Analysis Sections
1. **Dataset Inventory & Verification**: Verification of table sizes, record counts, and date boundaries.
2. **ICE Administrative Arrests**: Monthly arrest trajectories, criminality classifications, and apprehension methods.
3. **ICE Detainer Requests**: Detainer issuance by threat level and primary receiving correctional facilities.
4. **Detention Stays & Transfers**: Length of stay distributions, transfer dynamics (stints per stay), and facility volume.
5. **The Arrest-to-Detention Pipeline**: Detention probability following arrest across criminality and enforcement programs.
6. **Michigan & Calhoun County Focus**: In-depth examination of Michigan detention facilities, with a deep dive into Calhoun County Jail in Battle Creek.
"""))

    # Cell 1: Markdown
    cells.append(nbf.v4.new_markdown_cell("## Setup"))

    # Cell 2: Code
    cells.append(nbf.v4.new_code_cell("""%load_ext autoreload
%autoreload 2

import os
import sys
import warnings
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

# Ensure project root is in sys.path
NOTEBOOK_DIR = os.getcwd()
if NOTEBOOK_DIR not in sys.path:
    sys.path.insert(0, NOTEBOOK_DIR)

# Import project utilities
from deportation.config import (
    BASE_DIR,
    CODE_DIR,
    PARQUET_DIR,
    DATASET_FILES,
    DATASET_LABELS,
    CRIMINALITY_LABELS,
    THREAT_LEVEL_LABELS,
    APPREHENSION_METHOD_LABELS,
    MICHIGAN_FACILITIES,
)
from deportation.db import get_default_con, query, read_table
from deportation.analysis import (
    get_dataset_inventory,
    get_arrest_trends,
    get_state_arrest_breakdown,
    get_facility_stats,
    get_calhoun_summary,
    get_oakland_county_summary,
    fmt_table,
)

# Plotting & Display Configuration
warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['figure.figsize'] = (11, 5)
plt.rcParams['font.size'] = 11
"""))

    # Cell 3: Code
    cells.append(nbf.v4.new_code_cell("""# Initialize DuckDB connection with views registered over all Parquet files
con = get_default_con()
print("DuckDB virtual views registered successfully:")
for row in con.execute("SHOW TABLES").fetchall():
    print(f"  • {row[0]}")
"""))

    # Cell 4: Markdown
    cells.append(nbf.v4.new_markdown_cell("""## 1. Dataset Inventory & Verification

High-level summary of the five core tables: row counts, unique individuals (`unique_identifier`), date ranges, and on-disk file sizes.
"""))

    # Cell 5: Code
    cells.append(nbf.v4.new_code_cell("""inventory_df = get_dataset_inventory(con=con)
fmt_table(inventory_df, title="Core Parquet Datasets Inventory")

display(inventory_df[[
    'label', 'records', 'unique_individuals', 'start_date', 'end_date', 'file_size_mb'
]].style.format({
    'records': '{:,}',
    'unique_individuals': '{:,}',
    'file_size_mb': '{:,.1f} MB'
}))
"""))

    # Cell 6: Markdown
    cells.append(nbf.v4.new_markdown_cell("""## 2. ICE Administrative Arrests

Analysis of ICE administrative arrests (`arrests-latest.parquet`):
- Overall monthly volume over time
- Apprehension methods: **Custodial** (CAP / jails), **At-Large** (community / worksite), and **287(g)**
- Criminality breakdown: **1 Convicted Criminal**, **2 Pending Criminal Charges**, and **3 Other Immigration Violator**
- Geographic distribution by state and Area of Responsibility (AOR)
"""))

    # Cell 7: Code
    cells.append(nbf.v4.new_code_cell("""# Monthly arrests by criminality & apprehension method
arrest_trends = get_arrest_trends(freq='month', con=con)
fmt_table(arrest_trends.tail(12), title="Monthly Arrest Trends (Recent 12 Months)")
"""))

    # Cell 8: Code
    cells.append(nbf.v4.new_code_cell("""# Plot monthly arrests by criminality category and apprehension method
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))

# Filter to complete months
plot_df = arrest_trends[arrest_trends['period'] < '2026-08-01'].copy()
periods = pd.to_datetime(plot_df['period'])

# Chart 1: Stacked by Criminality
ax1.stackplot(
    periods,
    plot_df['convicted_criminal'],
    plot_df['pending_charges'],
    plot_df['other_violator'],
    labels=['1 Convicted Criminal', '2 Pending Charges', '3 Non-Criminal Violator'],
    colors=['#2b5c8f', '#e69f00', '#d55e00'],
    alpha=0.85
)
ax1.set_title('Monthly ICE Arrests by Criminality Status', fontsize=12, fontweight='bold')
ax1.set_ylabel('Number of Arrests')
ax1.legend(loc='upper left', frameon=True)
ax1.grid(True, alpha=0.3)

# Chart 2: Stacked by Apprehension Method
ax2.stackplot(
    periods,
    plot_df['custodial'],
    plot_df['at_large'],
    plot_df['program_287g'],
    labels=['Custodial (Jails/CAP)', 'At-Large (Community)', '287(g) Program'],
    colors=['#0072b2', '#009e73', '#cc79a7'],
    alpha=0.85
)
ax2.set_title('Monthly ICE Arrests by Apprehension Method', fontsize=12, fontweight='bold')
ax2.set_ylabel('Number of Arrests')
ax2.legend(loc='upper left', frameon=True)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
"""))

    # Cell 9: Code
    cells.append(nbf.v4.new_code_cell("""# Top 15 States by Apprehension Volume
top_states = get_state_arrest_breakdown(con=con, top_n=15)
fmt_table(top_states, title="Top 15 States by ICE Arrest Volume")
"""))

    # Cell 10: Markdown
    cells.append(nbf.v4.new_markdown_cell("""## 3. ICE Detainer Requests

A detainer is a request from ICE to a local, county, or state law enforcement agency (jail/prison) to hold a noncitizen for up to 48 hours beyond their scheduled release.
Here we examine detainer volume, threat levels assigned by ICE, and the primary jurisdictions receiving detainers.
"""))

    # Cell 11: Code
    cells.append(nbf.v4.new_code_cell("""detainer_threats = query(\"\"\"
    SELECT 
        COALESCE(detainer_prep_threat_level, 'Missing / Unspecified') as threat_level,
        COUNT(*) as total_detainers,
        ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM detainers), 2) as pct_of_total
    FROM detainers
    GROUP BY 1
    ORDER BY total_detainers DESC
\"\"\", con=con)

fmt_table(detainer_threats, title="Detainer Distribution by Prepared Threat Level")
"""))

    # Cell 12: Code
    cells.append(nbf.v4.new_code_cell("""# Top facilities receiving ICE detainers
top_detainer_facilities = query(\"\"\"
    SELECT 
        detention_facility as facility_name,
        facility_state as state,
        COUNT(*) as detainer_count,
        ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM detainers), 2) as pct_of_total
    FROM detainers
    WHERE detention_facility IS NOT NULL
    GROUP BY 1, 2
    ORDER BY detainer_count DESC
    LIMIT 15
\"\"\", con=con)

fmt_table(top_detainer_facilities, title="Top 15 Facilities Receiving ICE Detainers")
"""))

    # Cell 13: Markdown
    cells.append(nbf.v4.new_markdown_cell("""## 4. Detention Stays & Facility Transfers

In ICE operations:
- A **stint** is a single book-in to a specific detention facility.
- A **stay** is a continuous period of detention for an individual (which may include multiple facility stints due to transfers).

We examine stay durations (`stay_length_days`), transfer rates (`n_stints`), top detention centers, and release dispositions.
"""))

    # Cell 14: Code
    cells.append(nbf.v4.new_code_cell("""# Distribution of stay length in days
stay_length_stats = query(\"\"\"
    SELECT 
        COUNT(*) as total_stays,
        ROUND(AVG(stay_length_days), 1) as mean_days,
        ROUND(MEDIAN(stay_length_days), 1) as median_days,
        ROUND(QUANTILE_CONT(stay_length_days, 0.25), 1) as p25_days,
        ROUND(QUANTILE_CONT(stay_length_days, 0.75), 1) as p75_days,
        ROUND(QUANTILE_CONT(stay_length_days, 0.90), 1) as p90_days,
        ROUND(MAX(stay_length_days), 1) as max_days
    FROM detention_stays
    WHERE stay_length_days >= 0
\"\"\", con=con)

fmt_table(stay_length_stats, title="Detention Stay Length Summary (Days)")
"""))

    # Cell 15: Code
    cells.append(nbf.v4.new_code_cell("""# Transfer frequency: Number of stints per stay
stint_dist = query(\"\"\"
    SELECT 
        CASE 
            WHEN n_stints = 1 THEN '1 stint (No transfer)'
            WHEN n_stints = 2 THEN '2 stints (1 transfer)'
            WHEN n_stints = 3 THEN '3 stints (2 transfers)'
            WHEN n_stints >= 4 THEN '4+ stints (3+ transfers)'
        END as transfer_category,
        COUNT(*) as stay_count,
        ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM detention_stays), 2) as pct_of_stays
    FROM detention_stays
    GROUP BY 1
    ORDER BY MIN(n_stints)
\"\"\", con=con)

fmt_table(stint_dist, title="Facility Transfer Distribution per Stay")
"""))

    # Cell 16: Code
    cells.append(nbf.v4.new_code_cell("""# Top 15 Detention Facilities Nationally
top_facilities_natl = get_facility_stats(limit=15, con=con)
fmt_table(top_facilities_natl, title="Top 15 Detention Facilities Nationally (by Stays)")
"""))

    # Cell 17: Markdown
    cells.append(nbf.v4.new_markdown_cell("""## 5. The Arrest-to-Detention Pipeline

Using `joined-arrests-detention-stays-latest.parquet`, we analyze what share of arrests lead to an actual detention book-in (`has_detention_stay`), and how detention rates vary by criminality and apprehension type.
"""))

    # Cell 18: Code
    cells.append(nbf.v4.new_code_cell("""pipeline_by_criminality = query(\"\"\"
    SELECT 
        COALESCE(apprehension_criminality, 'Unknown') as criminality,
        COUNT(*) as total_arrests,
        COUNT(CASE WHEN has_detention_stay = true THEN 1 END) as detained_count,
        ROUND(COUNT(CASE WHEN has_detention_stay = true THEN 1 END) * 100.0 / COUNT(*), 1) as pct_detained
    FROM joined_arrests_stays
    GROUP BY 1
    ORDER BY total_arrests DESC
\"\"\", con=con)

fmt_table(pipeline_by_criminality, title="Detention Rate by Criminality Classification")
"""))

    # Cell 19: Code
    cells.append(nbf.v4.new_code_cell("""pipeline_by_method = query(\"\"\"
    SELECT 
        COALESCE(apprehension_method_simple, 'Other') as apprehension_method,
        COUNT(*) as total_arrests,
        COUNT(CASE WHEN has_detention_stay = true THEN 1 END) as detained_count,
        ROUND(COUNT(CASE WHEN has_detention_stay = true THEN 1 END) * 100.0 / COUNT(*), 1) as pct_detained
    FROM joined_arrests_stays
    GROUP BY 1
    ORDER BY total_arrests DESC
\"\"\", con=con)

fmt_table(pipeline_by_method, title="Detention Rate by Apprehension Method")
"""))

    # Cell 20: Markdown
    cells.append(nbf.v4.new_markdown_cell("""## 6. Michigan & Calhoun County Jail Focus

Focus on Michigan facilities, with special attention to the **Calhoun County Jail** in Battle Creek, Michigan (a key county jail facility contracting with ICE).
"""))

    # Cell 21: Code
    cells.append(nbf.v4.new_code_cell("""# Michigan Facilities Overview
mi_facilities = get_facility_stats(state='MI', limit=10, con=con)
fmt_table(mi_facilities, title="ICE Detention Facilities in Michigan")
"""))

    # Cell 22: Code
    cells.append(nbf.v4.new_code_cell("""# Calhoun County Jail Deep Dive
calhoun_data = get_calhoun_summary(con=con)

print("=== Calhoun County Jail Metrics ===")
for k, v in calhoun_data['overview'].items():
    print(f"  • {k.replace('_', ' ').title()}: {v}")

print("\\n--- Top Nationalities Detained at Calhoun County Jail ---")
display(calhoun_data['top_citizenship'])

print("\\n--- Criminality Status at Calhoun County Jail ---")
display(calhoun_data['criminality'])
"""))

    # Cell 23: Code
    cells.append(nbf.v4.new_code_cell("""# Monthly Stays at Calhoun County Jail
calhoun_monthly = query(\"\"\"
    SELECT 
        date_trunc('month', stay_book_in_date_time)::DATE as month,
        COUNT(*) as stays
    FROM detention_stays
    WHERE detention_facility_longest ILIKE '%CALHOUN%'
      AND stay_book_in_date_time >= '2023-01-01'
    GROUP BY 1
    ORDER BY 1 ASC
\"\"\", con=con)

fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(pd.to_datetime(calhoun_monthly['month']), calhoun_monthly['stays'], marker='o', color='#d55e00', lw=2)
ax.set_title('Monthly Detention Stays at Calhoun County Jail (Battle Creek, MI)', fontsize=13, fontweight='bold')
ax.set_ylabel('New Stays')
ax.set_xlabel('Month')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""))

    # Cell 24: Markdown
    cells.append(nbf.v4.new_markdown_cell("""## 7. Oakland County Jails & Facility Transfer Stints

Analysis focused specifically on Oakland County law enforcement facilities and the **Oakland County Jail** in Pontiac, MI:
- **Arrests at Oakland County Jail**: Arrestees identified via `event_landmark = 'OAKLAND COUNTY JAIL, PONTIAC, MI'`.
- **The Transfer Pipeline**: Over 99% of people arrested at Oakland County Jail are transferred into ICE detention facilities.
- **Tracking Stints Across Sites**: We track individuals (`unique_identifier`) across multiple Michigan detention sites (North Lake, St. Clair, Calhoun, Monroe) and out-of-state transfers (Louisiana, Mississippi, Ohio).
- **County-wide Detainers**: Tracking all 15 municipal police departments and county jail facilities in Oakland County receiving ICE detainers (Pontiac, Troy, Royal Oak, Novi, Southfield, Wixom, etc.).
"""))

    # Oakland County candidate event landmarks
    cells.append(nbf.v4.new_code_cell("""# Oakland County locations: starting list of exact event_landmark values.
# Source: ../parquet/arrests-latest.parquet; candidate locations inferred from
# municipality/facility names, not a verified county field or exhaustive list.
# Existing jail-only summaries below do not yet use this broader list.
oakland_county_locations = [
    'OAKLAND COUNTY JAIL, PONTIAC, MI',
    'PONTIAC, MICHIGAN',
    'TROY, MI',
    'SOUTHFIELD, MICHIGAN',
    'NOVI, MI',
    'ROYAL OAK, MICHIGAN',
    'Hazel Park PD',
    'BLOOMFIELD HILLS, MICHIGAN',
    'WIXOM, MICHIGAN',
    'ROCHESTER HILLS, MICHIGAN',
    'WATERFORD, MICHIGAN',
    'WIXOM POLICE DEPARTMENT',
    'FARMINGTON HILLS, MICHIGAN',
    'OAK PARK, MICHIGAN',
    'MADISON HEIGHTS, MICHIGAN',
    'FARMINGTON, MICHIGAN',
    'Commerce Township, MI',
    'AUBURN HILLS, MICHIGAN',
    'CLARKSTON, MICHIGAN',
    'WALLED LAKE, MICHIGAN',
    '45A DISTRICT COURT PROBATION, BERKLEY',
    '50TH DISTRICT COURT PROBATION, PONTIAC',
    '6TH CIRCUIT COURT PROBATION OFFICE, PONTIAC',
]

# Pending location verification (did not match the Michigan state filter):
# "WATERFORD TOWNSHIP POLICE DEPARTMENT"
"""))

    cells.append(nbf.v4.new_markdown_cell("""### Oakland County arrest-linked journeys

The cells below use the broader candidate landmark list above. A **journey** is one
source arrest and its linked detention stay; one person may have multiple journeys.
`oakland_journeys` retains every recorded stint, source ID, facility code, and timestamp.

Links come from the [Deportation Data Project codebook](https://deportationdata.org/docs/ice/codebook.html#arrests-joined-with-detention-stays): arrests are matched within a window around stay entry.
Apprehension is displayed as stage 0, but booking can precede the recorded arrest.
Stints are ordered by entry time; ties or missing times are flagged, with deterministic
ordering for inspection. The chart excludes those uncertain sequences by default.
Source duplicate flags are applied; repeated visits to the same facility are retained.

**Scope:** only stays linked to the selected arrests, not each person's entire history.
A missing linked stay does not prove no detention occurred. An end of available records
does not establish release or continued detention. Recorded exits retain their source
reason (including removal or transfer); they do not necessarily mean release into the community.
"""))

    cells.append(nbf.v4.new_code_cell("""from deportation import (
    get_arrest_journeys,
    summarize_journey_flows,
    summarize_journey_routes,
)

# Cohort: exact event_landmark values; dates apply to apprehension, inclusively.
oakland_start_date = None  # Example: "2025-01-01"
oakland_end_date = None

oakland_journeys = get_arrest_journeys(
    landmarks=oakland_county_locations,
    start_date=oakland_start_date,
    end_date=oakland_end_date,
    con=con,
)
arrest_stops = oakland_journeys.loc[oakland_journeys.stop_order.eq(0)]
journey_quality = pd.Series({
    "Arrest-linked journeys": len(arrest_stops),
    "Distinct people": arrest_stops.person_id.nunique(),
    "Recorded detention stints": oakland_journeys.event_type.eq("detention").sum(),
    "Arrests without a linked detention stay": arrest_stops.has_detention_stay.eq(False).sum(),
    "Linked stays without matched stints": (arrest_stops.has_detention_stay & arrest_stops.recorded_stints.eq(0)).sum(),
    "Journeys with missing/tied stint entry times": arrest_stops.order_uncertain.sum(),
    "Journeys with booking before apprehension": arrest_stops.booking_before_apprehension.sum(),
    "Journeys with a stint count mismatch": arrest_stops.stint_count_mismatch.sum(),
}, name="Count")
display(journey_quality.to_frame())
# Preview the first three full journeys; IDs and source coordinates remain in the dataset.
preview_ids = arrest_stops.journey_id.head(3)
display(oakland_journeys.loc[oakland_journeys.journey_id.isin(preview_ids), [
    "person_id", "journey_id", "stay_id", "stop_order", "event_type", "location",
    "facility_code", "entered_at", "left_at",
]])
"""))

    cells.append(nbf.v4.new_markdown_cell("""### Journey flows
Adjust the stage and location limits below to explore the cohort."""))

    cells.append(nbf.v4.new_code_cell("""# Display controls only: the full journey dataset is unchanged.
max_detention_stops = 3
top_locations_per_stage = 4
include_uncertain_order = False

chart_journeys = oakland_journeys if include_uncertain_order else oakland_journeys.loc[
    ~oakland_journeys.order_uncertain
]
oakland_flows = summarize_journey_flows(
    chart_journeys, max_stops=max_detention_stops, top_n=top_locations_per_stage,
)
print(f"Chart: {chart_journeys.journey_id.nunique():,} journeys; "
      f"{oakland_journeys.journey_id.nunique() - chart_journeys.journey_id.nunique():,} excluded for uncertain order.")
print("Widths count journeys, not distinct people. Other groups are stage-specific.")
"""))

    cells.append(nbf.v4.new_code_cell("""# Static Sankey: proportional ribbons and stage-specific nodes, using Matplotlib.
# Terminal nodes end at the next column; they are outcomes, not physical facilities.
from collections import defaultdict
from textwrap import fill
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Rectangle

if oakland_flows.empty:
    print("No journeys match the selected locations and dates.")
else:
    node_info, incoming, outgoing = {}, defaultdict(int), defaultdict(int)
    for edge in oakland_flows.itertuples(index=False):
        src, dst = (edge.source_stage, edge.source_key), (edge.target_stage, edge.target_key)
        node_info[src] = (edge.source_label, edge.source_type)
        node_info[dst] = (edge.target_label, edge.target_type)
        outgoing[src] += edge.journeys
        incoming[dst] += edge.journeys
    stages = sorted({stage for stage, _ in node_info})
    weights = {node: max(incoming[node], outgoing[node]) for node in node_info}
    stage_nodes = {
        stage: sorted([node for node in node_info if node[0] == stage],
                      key=lambda node: (node_info[node][1] == "endpoint", -weights[node], node[1]))
        for stage in stages
    }
    # A common count scale across all columns preserves comparable ribbon widths.
    total = chart_journeys.journey_id.nunique()
    # Reserve physical space for wrapped labels, including one-record endpoints.
    # The count-to-inch scale remains identical for every ribbon and node.
    counts_per_inch = total / 6
    gap = counts_per_inch * 0.18
    labels = {node: fill(node_info[node][0], 26) + f"\\n{weights[node]:,} journeys"
              for node in node_info}
    slots = {node: max(weights[node], len(labels[node].splitlines()) * 0.19 * counts_per_inch)
             for node in node_info}
    height = max(sum(slots[node] for node in nodes) + gap * (len(nodes) - 1)
                 for nodes in stage_nodes.values())
    positions = {}
    for stage, nodes in stage_nodes.items():
        y = height
        for node in nodes:
            y -= slots[node]
            positions[node] = (stage, y + (slots[node] - weights[node]) / 2)
            y -= gap
    fig, ax = plt.subplots(figsize=(24, height / counts_per_inch + 3))
    colors = {"apprehension": "#315A7D", "detention": "#428C99", "endpoint": "#8B8178"}
    source_used, target_used = defaultdict(float), defaultdict(float)
    node_width = 0.025
    for edge in oakland_flows.itertuples(index=False):
        src, dst = (edge.source_stage, edge.source_key), (edge.target_stage, edge.target_key)
        sx, sy = positions[src]; tx, ty = positions[dst]
        sy += source_used[src]; ty += target_used[dst]
        source_used[src] += edge.journeys; target_used[dst] += edge.journeys
        sx += node_width
        mid = (sx + tx) / 2
        w = edge.journeys
        vertices = [(sx, sy), (mid, sy), (mid, ty), (tx, ty),
                    (tx, ty+w), (mid, ty+w), (mid, sy+w), (sx, sy+w), (sx, sy)]
        codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
                 MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MplPath(vertices, codes), facecolor=colors[node_info[dst][1]],
                               alpha=0.22, edgecolor="none"))
    for node, (x, y) in positions.items():
        label, kind = node_info[node]
        ax.add_patch(Rectangle((x, y), node_width, weights[node], color=colors[kind]))
        ax.text(x + node_width + 0.015, y + weights[node] / 2,
                labels[node], fontsize=10,
                va="center", ha="left", color="#253443",
                bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.5))
    for stage in stages:
        title = "Apprehension" if stage == 0 else (
            "Remaining records / outcome" if stage > max_detention_stops
            else f"Detention stint {stage} / outcome")
        ax.text(stage, height + gap * 1.1, title, fontsize=12, fontweight="bold")
    ax.set_xlim(-0.05, max(stages) + 0.95)
    ax.set_ylim(-gap, height + gap * 2)
    ax.axis("off")
    dates = arrest_stops.apprehension_date.dropna()
    period = f"{dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}" if len(dates) else "Dates unavailable"
    fig.suptitle(f"Oakland County arrest-linked detention journeys\\n{period} · {total:,} journeys",
                 fontsize=18, x=0.06, ha="left")
    fig.text(0.06, 0.015,
             "Source: local joined arrests/stays and detention-stints Parquet files. Width = journeys.\\n"
             "First columns show recorded stints; exits are labeled outcomes. Later stints are retained in the full dataset.\\n"
             "Apprehension is the cohort anchor; linked booking may precede the arrest timestamp.", fontsize=11)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.89, bottom=0.09)
    plt.show()
"""))

    cells.append(nbf.v4.new_markdown_cell("""### Most common recorded routes
Routes use all recorded stints, without the chart’s stage limits or Other grouping."""))

    cells.append(nbf.v4.new_code_cell("""# Full routes, including journeys excluded from the chart for uncertain ordering.
# Median duration uses only stays with a recorded exit and available duration.
oakland_routes = summarize_journey_routes(oakland_journeys)
print(f"{len(oakland_routes):,} distinct recorded routes/outcomes across "
      f"{oakland_journeys.journey_id.nunique():,} journeys.")
with pd.option_context("display.max_colwidth", 140):
    display(oakland_routes.head(15).style.format({
        "pct_journeys": "{:.1f}%", "median_completed_stay_days": "{:.1f}",
    }, na_rep="—"))
"""))

    # Cell 25: Code
    cells.append(nbf.v4.new_code_cell("""# Oakland County Jail Overview & Detention Pipeline
oakland_data = get_oakland_county_summary(con=con)

print("=== Oakland County Jail Arrests Overview ===")
for k, v in oakland_data['jail_arrests'].items():
    print(f"  • {k.replace('_', ' ').title()}: {v}")

print("\\n--- Where are Oakland County Jail Arrestees Detained? ---")
fmt_table(oakland_data['destinations'], title="Primary Detention Facilities for Oakland County Arrestees")

print("\\n--- Transfer Dynamics: Number of Stints per Stay ---")
fmt_table(oakland_data['stints_breakdown'], title="Stints Distribution (1 stint = no transfer; 2+ = transferred)")
"""))

    # Cell 26: Code
    cells.append(nbf.v4.new_code_cell("""# All Oakland County Facilities Receiving ICE Detainers
fmt_table(oakland_data['oakland_detainers'], title="ICE Detainers Issued to Oakland County Jails & Municipal Police Depts")
"""))

    # Cell 27: Code
    cells.append(nbf.v4.new_code_cell("""# Visualize Primary Detention Destinations for Oakland County Arrestees
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))

# Chart 1: Top Detention Facilities
dest_df = oakland_data['destinations'].head(6)
ax1.barh(dest_df['primary_facility'], dest_df['stays'], color='#2b5c8f')
ax1.set_xlabel('Number of Stays')
ax1.set_title('Top Detention Sites for Oakland County Jail Arrestees', fontsize=12, fontweight='bold')
ax1.invert_yaxis()
ax1.grid(True, alpha=0.3)

# Chart 2: Stints Breakdown Pie Chart
stints_df = oakland_data['stints_breakdown'].copy()
stints_df['label'] = stints_df['n_stints'].apply(lambda n: f"{n} stint" if n == 1 else f"{n} stints")
ax2.pie(
    stints_df['count'],
    labels=stints_df['label'],
    autopct='%1.1f%%',
    colors=['#56b4e9', '#009e73', '#e69f00', '#d55e00', '#cc79a7', '#999999', '#bc80bd', '#ccebc5', '#ffed6f'],
    startangle=140
)
ax2.set_title('Transfer Frequency (% of Stays with 1, 2, 3+ Stints)', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.show()
"""))

    nb.cells = cells
    
    out_path = '/Users/sgifford/Documents/DeportationData/code/deportation_data_analysis.ipynb'
    with open(out_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print(f"Successfully generated {out_path} with {len(cells)} cells.")

if __name__ == '__main__':
    create_notebook()

