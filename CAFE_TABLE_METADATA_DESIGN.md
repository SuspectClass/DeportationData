# CAFE table metadata and export design

## Purpose

The CAFE analysis produces data sheets for readers who need to verify the reported numbers and perform their own filtering and grouping. The exported columns, report documentation, and machine-readable metadata must stay in sync.

The schema is therefore the contract for every exported data sheet. A column may be calculated internally without being published, but no column may be written unless it has been registered with its table.

## Canonical `Table` and `Column` objects

The reusable module `deportation/table_metadata.py` defines two small objects:

```python
@dataclass(frozen=True)
class Column:
    name: str
    description: str
    derivation: str = ""

class Table:
    def __init__(self, name, description):
        self.name = name
        self.description = description
        self.columns = OrderedDict()

    def add_column(self, column):
        self.columns[column.name] = column
        return self
```

`Column.name` is the exact DataFrame and output name. `description` explains the field to an analyst. `derivation` explains how it was created and should reference DeportationData field names where relevant. The table's ordered column mapping determines spreadsheet order and documentation order.

The four CAFE tables are:

- `oakland_detainer_requests`
- `oakland_arrests`
- `oakland_detention_stints`
- `oakland_arrest_detainer_matches`

## Defining fields near their calculations

Each builder creates a `Table`, calculates a field, and registers the field in the same logical block:

```python
table = Table(
    "oakland_detainer_requests",
    "One row per retained detainer request.",
)

out["detainer_prepare_month"] = month(out["detainer_prepare_date"])
table.add_column(Column(
    "detainer_prepare_month",
    "Calendar month of the detainer preparation date.",
    "Derived from DeportationData field `detainer_prepare_date` by extracting year and month.",
))
```

This keeps a field's calculation and meaning together. The builder returns the DataFrame and the completed `Table` object, so report and metadata generation use the exact schema that guarded the export.

## Export boundary

`Table.to_csv(frame, *args, **kwargs)` validates the DataFrame's columns and then delegates all arguments to pandas' `DataFrame.to_csv`. Pass `sep="\\t"` for a TSV file. The check is performed immediately before writing, so later DataFrame operations cannot introduce undocumented fields silently.

The implementation rejects duplicate DataFrame column names, undocumented columns, missing documented columns, and columns in the wrong order. The analysis may add value-level checks separately, such as requiring every `include_in_analysis` value to be `True`.

Global monkey-patching of pandas `to_csv()` is intentionally avoided. The explicit table boundary is local, testable, and does not affect unrelated project exports.

## Generated documentation formats

The same `Table` and `Column` objects generate all table documentation:

- **Two Markdown files per table**: a `_definitions` file containing field
  meanings and a `_derivations` file explaining how values were produced.
- **Two DOCX files per table**, converted from those Markdown files.
- **JSON** for machine-readable metadata and downstream tools.
- **TSV** with one row per table-column combination for spreadsheet inspection.
- **XML**, if a consumer requires it, generated from the same metadata rather than maintained separately.

The per-table documents should explain field meaning and useful spreadsheet
operations, not Python or notebook implementation details. The main analysis
report should name these companion documents rather than embedding a very long
appendix.

## Required validation

Tests and notebook checks should verify:

1. Every exported table has a `Table` object.
2. Every DataFrame column is registered exactly once.
3. Every registered column exists in the DataFrame.
4. Exported column order equals table order.
5. `include_in_analysis` is first and is `True` for every exported row.
6. Required row keys are present and unique at the documented grain.
7. Date and month fields have the documented formats.
8. Generated Markdown, DOCX, JSON, TSV, and XML contain the same table and
   column names.
9. Every table with a schema has exactly one definitions Markdown/DOCX pair and
   one derivations Markdown/DOCX pair.

For the CAFE tables, grain checks include:

- one row per `request_id` in `oakland_detainer_requests`;
- one row per `arrest_id` in `oakland_arrests`;
- one row per journey and stint order in `oakland_detention_stints`; and
- one row per `arrest_id` and `request_id` candidate pair in `oakland_arrest_detainer_matches`.

## Migration plan

1. Add `Column` and `Table` to the reusable table module.
2. Move each existing export's final column list into its `Table` object.
3. Add analyst-facing descriptions and derivations beside each calculation.
4. Replace direct `.to_csv()` calls with `Table.to_csv()`.
5. Generate the four data sheets and metadata artifacts from the table objects.
6. Generate definitions and derivations Markdown/DOCX companions for each table
   from those same objects.
7. Add schema, grain, and format tests after the interface is reviewed.
8. Run the notebook and verify that reported counts, data sheets, and generated documentation still reconcile.

Until migration is complete, existing exported files should be treated as legacy artifacts and should not be used as the authoritative schema.
