# Quality reports

Use `diff` to compare a fixture against its source. Set thresholds that match
the use case. A passing result cannot establish anonymity.

```bash
doppel diff real.parquet synth.parquet \
  --max-marginal 0.10 \
  --min-dcr-p5 0.05 \
  --fail-on-verbatim-text \
  --json doppel-report.json \
  -o report.html
```

Metrics:

| Metric | Meaning |
|--------|---------|
| `marginal` | Average per-column KS / TVD distance. Lower is closer. |
| `corr_frobenius` | Correlation-matrix distance. Lower is closer. |
| `dcr_p5` | 5th-percentile distance to closest real record. Higher means less near-copying. |
| `verbatim_rate` | Fraction of text values copied from the source. |
| `exact_row_match_rate` | Share of synthetic rows equal to a real row over the modelled columns (key columns and regenerated PII are left out). Small tables with few distinct values give high rates. doppel sets no threshold for it. |

`gen` prints the same summary for each table of a multi-table run, and `sample --real`
prints it too. `gen --no-quality` turns it off.

Use `--sample-rows N` and `--max-dcr-rows N` for large comparisons. `--sample-seed N`
(default `0`) fixes which rows `--sample-rows` selects.

A threshold breach returns exit code `2`. Use `--max-correlation-distance` to
limit correlation drift independently of marginal drift. Review both because a
fixture can match each column separately while losing the relationship between
them.

## Reading the HTML report

`doppel diff` also writes a self-contained HTML report. The correlation section shows the
real and synthetic association matrices side by side, plus a divergence map for where the
synthetic twin's joint structure drifts from the source:

![doppel quality report — real vs. synthetic vs. divergence correlation heatmaps](images/quality-report.png)

Look for pairs that stand out on the divergence map. Compare the same cells
in the two association matrices to see whether a relationship weakened,
strengthened or changed direction. Check the underlying columns before deciding
whether the difference matters for the fixture.

## California Housing benchmark

The [benchmark script](../benchmarks/run.py) calls `gen` and `diff` on
[California Housing](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset).
From a synced checkout, run `uv run --no-sync python benchmarks/run.py`.
The first run downloads the public dataset unless it is cached. Each run
overwrites the [recorded report](../benchmarks/results/housing.json).

The recorded run used scikit-learn 1.8.0. Versions differ in the current
lockfile, so results may change even with the same seed. Timing depends on
hardware and includes the generation command's startup and file I/O.

| Metric | Value | Reading |
|--------|-------|---------|
| Dataset | California Housing (20,640 x 9) | real public data, all numeric |
| Mean marginal KS/TVD | **0.0069** | per-column distribution distance; lower is closer |
| Correlation Frobenius distance | **0.0207** | correlation-structure distance; lower is closer |
| DCR p5 | **0.0152** | 5th-percentile distance to nearest real row; higher means more separation at this percentile |
| Verbatim text rate | n/a | no text columns in this dataset to copy |
| Fit + generate | ~1.9 s | 20,640 rows, wall-clock on one laptop |
| Seed | `42` | fixed for this run |
