# doppel

![License](https://img.shields.io/github/license/adamthuvesen/doppel) ![Python](https://img.shields.io/badge/python-3.14%2B-blue)

doppel is a Python CLI and library that learns patterns from a table and generates
synthetic rows for tests, demos and dbt seeds. A realistic fixture needs more than
plausible values in each column. An account's plan, seat count and activity should
make sense together, including when some of those values are missing.

With a fixed seed you can rebuild a fixture in CI, then check how closely it matches
the source. **Synthetic data can still expose real values.** doppel offers no
guarantee of anonymity or differential privacy.

## Quick start

From a checkout with Python 3.14+ and `uv`, turn the 30 bundled SaaS accounts into
1,000 rows. The example uses only public fixture data and replaces company domains
with generated `.example` names.

```bash
uv sync --locked
uv run --no-sync doppel gen examples/saas_accounts.csv -n 1000 -o synth.csv \
  --seed 1 --text-policy fake

uv run --no-sync doppel diff examples/saas_accounts.csv synth.csv \
  --max-marginal 0.12 --min-dcr-p5 0.02 --fail-on-verbatim-text
```

Look for `1000 rows x 15 cols` and `thresholds: all passed`. These sample limits
check average distribution drift, distance to source rows and copied text.
A breached threshold makes `diff` exit with code `2`, so CI can reject the fixture.

The base install skips personal information detection and prints a warning.
The `fake` policy applies only to columns classified as `TEXT`.

## How generation works

doppel uses sequential classification and regression trees (CART). Each column can
depend on values already generated for that row, so the model can learn, for example,
how seat counts vary by plan.

1. **Fit the source.** doppel infers column types, models missingness separately
   and groups similar records in the leaves of each decision tree.
2. **Sample new rows.** doppel samples the first modeled column from observed
   values. For later columns it uses earlier values to find a tree leaf and
   draws a value from that group. Key columns get fresh IDs.
3. **Apply rules.** A TOML schema can override types and enforce constraints such
   as active seats never exceeding purchased seats. Use `--where` to select a
   subset of generated rows. Restrictive rules may require more sampling attempts.

## Building fixtures

Start with `gen` for a single run. For recurring jobs, choose how much source data
to fit, which relationships to keep and what to measure on every run.

- **Files and databases.** Read and write CSV, TSV, Parquet, JSON/NDJSON, Arrow/IPC
  or DuckDB. The SQL extra adds Snowflake and Postgres reads. Set `--fit-rows`
  to train on a sample of a large source.
- **Related tables.** Declare foreign keys in TOML. doppel fits each table separately
  and attaches children to generated parent keys. Orders still join to customers,
  but larger customers may no longer place larger orders.
- **Repeatable runs.** Use `fit` once and `sample` repeatedly from a `.doppel` file.
  Keep the input, options, dependencies and seed fixed. Hashing also needs the same
  secret `--hash-salt`. Some warehouse queries cannot be seeded.
- **Quality checks.** Compare distributions and correlations with `diff`. Inspect
  the HTML report for drift by column or save JSON for automated checks.

## Measured fidelity

The [recorded California Housing run](benchmarks/results/housing.json) generated
20,640 rows from 20,640 source rows with nine numeric columns and seed `42`.
It measured how well the generated data preserved individual distributions and
relationships between columns.

| Measure | Result | Interpretation |
| --- | ---: | --- |
| Mean marginal distance (KS/TVD) | 0.0069 | Lower means closer column distributions |
| Correlation matrix distance (Frobenius) | 0.0207 | Lower means more similar correlations |
| Distance to closest real row (5th percentile) | 0.0152 | Smaller values flag closer matches to inspect |

This run used scikit-learn 1.8.0. It covers a single numeric table and does
not measure text leakage or relationships across tables.

## Privacy limits

Because doppel draws from observed values, rare combinations and free text can
identify source records. Review outputs before sharing them, even when every
quality check passes.

- **Text.** The default policy can copy strings verbatim. Choose `fake`, `drop` or
  `hash` for free text. Hashing is pseudonymization.
- **Personal information.** With the `pii` extra, `gen` replaces detected personal
  information. Detection can miss values. `fit` refuses detected PII.
- **Saved models.** A `.doppel` file contains real column values. Protect it like
  the source and keep models fitted on private data out of version control.

## Documentation

- [Generation guide](docs/generation.md) covers installation, CLI options, schemas, linked tables and the Python API.
- [Quality reports](docs/quality.md) explain the metrics, comparison heatmaps and benchmark procedure.
- [SQL connectors](docs/sql-connectors.md) describe authentication, sampling and warehouse limits.
- [Determinism](docs/determinism.md) explains seed behavior, hash salts and version boundaries.
- [Examples](examples/README.md) walk through generating a CSV, two reports and an editable schema.
