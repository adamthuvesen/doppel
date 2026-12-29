# Generating fixtures

Start with the [public fixture](../README.md#quick-start) to check your setup.
The commands below assume a standalone installation and local files with the
illustrated columns. In a checkout, replace `doppel` with `uv run --no-sync doppel`.

- [Generate rows](#generate-rows) and [save a fitted model](#fit-once-sample-later)
- [Read SQL sources](#sql-sources) and [link tables](#multi-table-data)
- [Configure schemas](#schema-files) and [review privacy limits](#privacy-and-security)
- [Use Python](#python-api) or [run the development checks](#development)

## Installation

Install the CLI from Git with all extras for SQL and personal information detection.

```bash
uv tool install "doppeldata[all] @ git+https://github.com/adamthuvesen/doppel"
doppel doctor
```

Use `doppeldata[sql]` for Snowflake and Postgres or `doppeldata[pii]` for PII regeneration, or
leave the extras off for the base install. In a checkout, install the dependencies and
check the CLI:

```bash
uv sync --locked --all-extras
uv run --no-sync doppel --help
```

CLI and import name: `doppel`. Python 3.14 or newer.

## Supported Formats

Inputs: CSV, TSV, Parquet, JSON/NDJSON, Arrow/IPC, DuckDB, Snowflake, Postgres.

Outputs: CSV, TSV, Parquet, JSON/NDJSON, Arrow/IPC, DuckDB.

## Generate Rows

Use `--fit-rows` to limit training data and `-n` to set the output size.

```bash
doppel gen sales.csv -n 100000 -o synth.csv --seed 1
doppel gen big.parquet -n 100000 -o synth.parquet --fit-rows 25000 --seed 1
doppel gen customers.csv -n 10000 -o synth.csv --text-policy hash --seed 1
doppel gen sales.csv -n 5000 -o synth.csv \
  --where "plan == 'enterprise' and tenure_days > 365" \
  --seed 1
```

Common flags:

| Flag | Meaning |
|------|---------|
| `--seed N` | Seeds fitting and sampling. Hash salts and some SQL queries need separate handling. |
| `--fit-rows N` | Sample source rows before fitting. `0` disables the automatic cap. SQL sources sample in the warehouse. |
| `--where EXPR` | Keep generated rows matching a boolean expression. Supports `== != < <= > >=` plus `and` / `or`. |
| `--max-oversample N` | Raise this when `--where` or constraints are rare. Default: `4`. |
| `--text-policy sample\|hash\|fake\|drop` | Handle free-text columns. The base install supports all four policies. |
| `--hash-salt VALUE` | Keep the salt for `--text-policy hash` secret. Without it each run uses a random salt, so hashes differ between runs. |
| `--null-values NA,?` | File sources: extra string values to read as NULL. Only the empty string is NULL by default. |
| `--no-quality` | Skip the quality summary after generation. |
| `--json-summary PATH` | Write a machine-readable summary (row count, timing, quality) to `PATH`. |
| `--schema PATH` | Override types, declare keys, and add constraints. |
| `--explain` | Print per-column modeling choices after fit. |

See [determinism.md](determinism.md) for the seed contract.

## Fit Once, Sample Later

Reuse a model when the source stays fixed across batches.

```bash
doppel fit sales.parquet -o sales.doppel --seed 1
doppel sample sales.doppel -n 1000000 -o synth.parquet --seed 1
doppel artifact info sales.doppel
```

`doppel sample --real <file>` prints the quality summary against the source, because
an artifact does not store the original table. It reads `--real` before it writes any output,
refuses a file that shares no column with the artifact, and warns with the names of
artifact columns that `--real` lacks. `doppel fit` refuses sources with detected PII. Use `doppel gen` for one-shot PII
regeneration. A `.doppel` file holds JSON and plain NumPy arrays. The arrays
contain real values from each modeled column. Protect them like the source.

## SQL Sources

Replace the sample names and credential references with your own.

```bash
# DuckDB
doppel gen "duckdb:///data.db" --table users -n 1000 -o synth.csv --seed 1

# Snowflake
doppel gen "snowflake://adam@account/db/schema?warehouse=WH" \
  --table USERS \
  --password-cmd "op read op://vault/snowflake/password" \
  --fit-rows 25000 \
  -n 1000 \
  -o synth.csv \
  --seed 1

# Postgres
doppel gen "postgres://adam@host/dbname" \
  --query "SELECT * FROM users WHERE plan = 'enterprise'" \
  --password-cmd "op read op://vault/postgres/password" \
  -n 1000 \
  -o synth.parquet \
  --seed 1
```

Password lookup order: `--password-cmd`, then `${ENV_VAR}` interpolation in the URI,
then a URI-embedded password. URI passwords warn because they can appear in shell history.

Snowflake reads use `snowflake-connector-python`, and Postgres reads use ConnectorX.
The Snowflake path is tested against a fake connector only, never a live warehouse.

Snowflake and Postgres tables with unknown counts or above 1,000,000 rows require `--fit-rows N` or
`--fit-rows 0`. SQL sinks are DuckDB only; write files for other warehouses and load
them with your normal data load process.

See [sql-connectors.md](sql-connectors.md) for URI formats, schema files,
and vendor-specific sampling.

## Multi-table Data

Declare tables and foreign keys in `schema.toml`:

```toml
[tables.users]
file = "data/users.parquet"
primary_key = "user_id"

[tables.orders]
file = "data/orders.parquet"
primary_key = "order_id"

[[foreign_keys]]
child_table = "orders"
child_column = "user_id"
parent_table = "users"
parent_column = "user_id"
```

```bash
doppel gen --schema schema.toml -n 1000 -o synth/ --seed 1
doppel gen --schema schema.toml -n 1000 \
  --rows-per-table users=500 \
  -o synth/ \
  --seed 1
```

`-n` is rows per root table. Child rows are attached to generated parent keys. To fit
a large or uncounted warehouse table on a sample, set `fit_rows` on that table; see
[SQL connectors](sql-connectors.md#multi-table-sql). doppel
preserves foreign-key integrity, but it does not preserve cross-table correlations
such as "larger customers place larger orders."

## Schema Files

`schema.toml` can:

- override column types: `KEY`, `NUMERIC`, `CATEGORICAL`, `TEXT`, `DATETIME`
- declare primary and foreign keys
- add range, inequality, and derived constraints
- toggle datetime calendar features

Check a schema with:

```bash
doppel schema check sales.csv --schema schema.toml
```

## Python API

The Python API is useful for tests and local tooling. It is still experimental,
so prefer the CLI for workflows you expect to keep stable.

```python
from pathlib import Path

from doppel.pipeline import SingleTableGenerateConfig, generate_single_table
from doppel.sources.spec import FilePath
from doppel.text_policy import TextPolicy

result = generate_single_table(
    SingleTableGenerateConfig(
        source_spec=FilePath(path=Path("sales.parquet")),
        rows=1000,
        seed=1,
        text_policy=TextPolicy.SAMPLE,
    ),
    sample_fit=lambda df, n: df if n is None else df.head(n),
)
synth_df = result.out_df
```

`generate_single_table` mirrors `doppel gen` for single-table runs (read, fit, sample,
constraints/`where`, optional PII strip/restore, text policy). This example takes the first `n` rows when fitting on a subset.
Supply a different `sample_fit` callback if the file is sorted and a prefix would bias the fit.

## Privacy and Security

doppel has no differential privacy guarantee. The base install skips detection of personally identifiable information (PII).

With the `[pii]` extra installed, detected PII in text columns and categorical
columns of strings (polars String, Categorical, or Enum) is regenerated. A location-only
categorical, such as a country or city column, is kept unless a value looks like a street
address. This holds in single-table and multi-table `gen`.
The `pii` extra installs the locked spaCy model `en_core_web_lg`. Free-text columns
that are not detected as PII may copy real strings into the output. For text-heavy
datasets, choose an explicit text policy and check the result with `doppel diff`:
`--text-policy hash|fake|drop`. `hash` pseudonymises: it is not anonymisation.

`.doppel` files hold JSON and plain NumPy arrays. A
`.doppel` file holds real values from every modelled column and is as sensitive as
its source. See [SECURITY.md](../SECURITY.md).

## Limitations

See [known limitations](limitations.md) for modeling details.

- Multi-table correlations are not preserved.
- `--where` is scoped to one table.
- Datetime values are modeled as epoch seconds plus calendar features; sub-second
  precision is dropped. Only Date and Datetime columns are modeled: a Duration or Time
  column is refused at fit, so drop it or cast it to a number first.
- Warehouse writes are DuckDB only.
- `fit` refuses detected PII; use `gen` for one-shot PII handling.
- `KEY` columns generate fresh IDs. Integer-like keys become `1..n`; string keys named
  `uuid` or `*_uuid` become deterministic UUID hex values. Source ID ranges are not
  continued.
- `.json` output serializes datetimes as strings. Reading that file back yields string
  columns, so `doppel diff` against JSON synth output is not meaningful. Prefer Parquet or CSV.

## Examples

See the [report walkthrough](quality.md) or adapt one of these integrations.

- [examples/pytest_fixture/](../examples/pytest_fixture/)
- [examples/dbt_seed/](../examples/dbt_seed/)
- [examples/github-action/](../examples/github-action/)

## Development

Run these checks from the repository root with `just` and `uv` installed.

```bash
just setup   # install every extra and the locked spaCy model
just check   # ruff, format check, basedpyright, import contracts, fast tests
just verify all   # drive the real CLI on seeded fixtures
```

Agents and contributors: read [AGENTS.md](../AGENTS.md) and [GLOSSARY.md](../GLOSSARY.md). Design
decisions are in [docs/adr/](adr/).
