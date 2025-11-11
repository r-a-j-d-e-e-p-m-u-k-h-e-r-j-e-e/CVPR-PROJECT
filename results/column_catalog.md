# Selected Column Catalog

- Generated at: 2025-11-10T04:28:55.804928+00:00
- Output: results/column_catalog.md
- Format: markdown
- Columns: 10
- Presets: 5
- Aliases: 8
- Filters: none
- Coverage:
  - Descriptions: 10/10
  - Presets: 10/10
  - Aliases: 6/10
- Columns without aliases: position, name, runner, dataset

## Columns

| Column | Description | Presets | Aliases |
| --- | --- | --- | --- |
| position | 1-based order of the run after filtering. | metadata, plan | — |
| name | Run name defined in the spec. | ids, metadata, minimal, names, plan | — |
| runner | Harness used for the run (quick/temporal). | metadata, plan | — |
| dataset | Resolved dataset path or identifier. | metadata, plan | — |
| summary_output | Summary artifact path if provided. | metadata | summary, summary-output |
| list_only | Flag indicating preview/list_only runs. | metadata | list-only |
| run_id | Deterministic identifier passed to harnesses. | ids, metadata, plan | run-id |
| extra_args | Additional CLI args (serialized as a single string). | metadata | extra-args |
| env | Environment overrides emitted as KEY=VALUE pairs. | metadata | env-vars, environment |
| tags | Attached tag list for the run. | metadata | tag |

## Aliases

| Alias | Canonical |
| --- | --- |
| env-vars | env |
| environment | env |
| extra-args | extra_args |
| list-only | list_only |
| run-id | run_id |
| summary | summary_output |
| summary-output | summary_output |
| tag | tags |

## Presets

| Preset | Columns | Description |
| --- | --- | --- |
| ids | name, run_id | Run names plus their deterministic run_id values. |
| metadata | position, name, runner, dataset, summary_output, list_only, run_id, extra_args, env, tags | Full metadata payload (default selection when unspecified). |
| minimal | name | Only the run names (handy for quick allowlists). |
| names | name | Alias of minimal; includes just the run names. |
| plan | position, name, runner, dataset, run_id | Columns required to recreate the filtered ordering and context. |
