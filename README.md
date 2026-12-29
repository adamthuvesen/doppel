# doppel

![License](https://img.shields.io/github/license/adamthuvesen/doppel) ![Python](https://img.shields.io/badge/python-3.14%2B-blue)

doppel is a Python CLI and library for generating synthetic tables for tests,
demos and dbt seeds. It learns how columns relate, so a fixture can reflect
how seat counts and activity vary by account plan.

Use a seed to rebuild fixtures and check their fidelity in CI. **Synthetic data
can expose real values.** doppel guarantees neither anonymity nor differential privacy.

## Quick start

From a checkout with Python 3.14+ and `uv`, generate 1,000 rows from 30 public
SaaS accounts. The `fake` policy replaces company domains with `.example` names.

```bash
uv sync --locked
uv run --no-sync doppel gen examples/saas_accounts.csv -n 1000 -o synth.csv \
  --seed 1 --text-policy fake

uv run --no-sync doppel diff examples/saas_accounts.csv synth.csv \
  --max-marginal 0.12 --min-dcr-p5 0.02 --fail-on-verbatim-text
```

Expect `1000 rows x 15 cols` and `thresholds: all passed`. If distribution drift,
proximity to source rows or copied text breaches a limit, `diff` exits with code `2`.

The base install warns that it skips personal information detection.
`fake` only applies to `TEXT` columns.

## How generation works

doppel uses sequential classification and regression trees (CART) to generate
one column at a time.

1. **Fit.** Infer column types, model missingness separately and group similar
   records in tree leaves.
2. **Sample.** Draw the first modeled column from observed values. For later
   columns, use earlier values to find a leaf and sample from it. Keys get fresh IDs.
3. **Apply rules.** Use TOML constraints to keep active seats within purchased
   seats, for example. Filter generated rows with `--where`.

## Building fixtures

Use `gen` for one run or `fit` once and `sample` repeatedly from a `.doppel` file.

- **Sources.** Read and write CSV, TSV, Parquet, JSON/NDJSON, Arrow/IPC or DuckDB.
  The SQL extra adds Snowflake and Postgres reads. Limit training with `--fit-rows`.
- **Related tables.** Declare foreign keys in TOML. Independent table models
  preserve joins but can lose patterns such as larger customers placing larger orders.
- **Reproducibility.** Fix the input, options, dependencies and seed. Hashing also
  needs a fixed secret `--hash-salt`. Some warehouse queries cannot be seeded.
- **Quality.** Use `diff` to compare distributions and correlations. Inspect the
  HTML report or save JSON for CI.

## Measured fidelity

The [California Housing benchmark](benchmarks/results/housing.json) matched the
source size of 20,640 rows and nine numeric columns using seed `42` and scikit-learn 1.8.0.

| Measure | Result | Interpretation |
| --- | ---: | --- |
| Mean marginal distance (KS/TVD) | 0.0069 | Lower means closer column distributions |
| Correlation matrix distance (Frobenius) | 0.0207 | Lower means more similar correlations |
| Distance to closest real row (5th percentile) | 0.0152 | Smaller values flag closer matches to inspect |

This single-table benchmark does not measure text leakage or cross-table relationships.

## Privacy limits

Rare combinations and free text can identify records. Review outputs before
sharing them, even when quality checks pass.

- **Text.** The default can copy strings verbatim. Use `fake`, `drop` or `hash`.
  Hashing only pseudonymizes values.
- **Personal information.** With the `pii` extra, `gen` replaces detected PII and
  `fit` refuses it. Detection can miss values.
- **Saved models.** Protect `.doppel` files like the source. They contain real values.

## Documentation

- [Generation guide](docs/generation.md) covers installation, CLI options, schemas, linked tables and the Python API.
- [Quality reports](docs/quality.md) explain the metrics, comparison heatmaps and benchmark procedure.
- [SQL connectors](docs/sql-connectors.md) describe authentication, sampling and warehouse limits.
- [Determinism](docs/determinism.md) explains seed behavior, hash salts and version boundaries.
- [Examples](examples/README.md) walk through generating a CSV, two reports and an editable schema.
