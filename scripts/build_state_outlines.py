"""Convert the Census 1:20,000,000 state cartographic boundary shapefile to a small JSON file.

The notebook maps need state outlines but not a GIS stack, so this reads the shapefile with the
standard library and writes ``data/geography/us_state_outlines_2023_20m.json``:
``{"AL": [[[lon, lat], ...], ...], ...}`` (one list of rings per state, WGS84 / NAD83 degrees).

Source (U.S. Census Bureau, 2023 cartographic boundary files, states, 1:20,000,000):
https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_20m.zip
See https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.html

Usage: python scripts/build_state_outlines.py PATH/TO/cb_2023_us_state_20m  (without extension)
"""

import json
import struct
import sys
from pathlib import Path

OUTPUT_PATH = Path(__file__).resolve().parents[2] / "data" / "geography" / "us_state_outlines_2023_20m.json"
POLYGON = 5


def read_dbf(path):
    """Return a list of dicts for each non-deleted record in a dBase III table."""
    data = Path(path).read_bytes()
    n_records, header_len, record_len = struct.unpack("<IHH", data[4:12])
    fields, offset = [], 32
    while data[offset] != 0x0D:
        name = data[offset:offset + 11].split(b"\x00")[0].decode("ascii")
        length = data[offset + 16]
        fields.append((name, length))
        offset += 32
    rows = []
    for i in range(n_records):
        start = header_len + i * record_len
        record = data[start:start + record_len]
        if record[:1] == b"*":
            continue
        pos, row = 1, {}
        for name, length in fields:
            row[name] = record[pos:pos + length].decode("utf-8", "replace").strip()
            pos += length
        rows.append(row)
    return rows


def read_polygons(path):
    """Return, per record, a list of rings (each a list of [lon, lat])."""
    data = Path(path).read_bytes()
    pos, records = 100, []
    while pos < len(data):
        content_len = struct.unpack(">i", data[pos + 4:pos + 8])[0] * 2
        body = data[pos + 8:pos + 8 + content_len]
        shape_type = struct.unpack("<i", body[:4])[0]
        if shape_type != POLYGON:
            raise ValueError(f"Unsupported shape type {shape_type}")
        n_parts, n_points = struct.unpack("<ii", body[36:44])
        parts = list(struct.unpack(f"<{n_parts}i", body[44:44 + 4 * n_parts]))
        pts_start = 44 + 4 * n_parts
        points = [struct.unpack("<dd", body[pts_start + 16 * i:pts_start + 16 * (i + 1)]) for i in range(n_points)]
        bounds = parts + [n_points]
        records.append([[list(p) for p in points[bounds[i]:bounds[i + 1]]] for i in range(n_parts)])
        pos += 8 + content_len
    return records


def main(stem):
    attrs = read_dbf(f"{stem}.dbf")
    shapes = read_polygons(f"{stem}.shp")
    if len(attrs) != len(shapes):
        raise ValueError("DBF and SHP record counts differ")
    outlines = {row["STUSPS"]: [[[round(x, 3), round(y, 3)] for x, y in ring] for ring in rings]
                for row, rings in zip(attrs, shapes)}
    OUTPUT_PATH.write_text(json.dumps(outlines, separators=(",", ":")))
    print(f"Wrote {OUTPUT_PATH} ({OUTPUT_PATH.stat().st_size:,} bytes, {len(outlines)} states)")


if __name__ == "__main__":
    main(sys.argv[1])
