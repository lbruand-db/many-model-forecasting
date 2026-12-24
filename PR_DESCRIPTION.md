# `train_window`, configurable data quality checks, and fail-fast on model errors

> **Where this PR is.** It targets the fork (`lbruand-db/many-model-forecasting`), base `feature/subhourly-freq`, the branch of upstream PR #240, and not the upstream repository. The upstream organisation has an IP allow list that blocked the machine this was prepared on. To move it upstream, open `feature/train-window-dq` against `databricks-industry-solutions/many-model-forecasting` once #240 is merged, or stacked on it.

**All defaults are unchanged.** A run that sets none of the new parameters trains on the same data, removes the same series, handles errors the same way, and writes the same rows to tables with the same schemas. The one visible difference is in the log: removed series are now logged at WARNING. No metric definition or output table changes.

## Why

An electricity-trading accelerator runs on MMF: day-ahead prices per quarter-hour for DE_LU, FR and BE. Two gaps block it.

- **G7: no control of the calibration window.** The backtest always trains on all the history before each origin. Electricity price forecasting averages forecasts over calibration windows of different lengths (e.g. 56, 84, 364 and 728 days), which is more robust to structural breaks than any single window. MMF could not express that, so its models could not be compared on equal terms with a hand-written LEAR that uses such an ensemble.
- **G8: the data quality checks silently drop electricity series.** They remove a series with more than 20% negative values, and one that ends before the panel does. Neither rule could be configured, and removals were only logged at DEBUG. German and Belgian prices and signed imbalance volumes are legitimately negative: in the validation of #240, the Belgian system imbalance disappeared without an error.
- **Related: swallowed model errors.** In the accelerator's holdout, one source day was missing for FR. MLForecast and TimesFM failed because of it, and the job still reported success.

## API

Four new optional parameters of `run_forecast`, each also accepted in `conf`:

| Parameter | Default | Effect |
|---|---|---|
| `train_window: Optional[int]` | `None` | Steps of `freq` of history before each forecast origin. `None`: all of it (expanding window). |
| `data_quality_thresholds: Optional[dict]` | `None` | Sets the fields of `DataQualityThresholds`. `negative_data_threshold=None` disables the negative-value check. Unknown keys raise `ConfigurationError`. |
| `require_common_end_date: bool` | `True` | `False` keeps the series that end before the panel's last timestamp. |
| `raise_on_model_error: bool` | `False` | `True` raises the first model error after logging it. |

```python
for window in (56, 84, 364, 728):
    run_forecast(
        ..., freq="D", train_window=window, use_case_name=f"day_ahead_w{window}",
        data_quality_check=True, data_quality_thresholds={"negative_data_threshold": None},
        raise_on_model_error=True,
    )
```

## Semantics

The PR has one commit per feature.

### 1. `train_window`

At an origin `t`, the history is the rows with `t - offset(train_window) <= ds < t`.

- It is a span of time, not a number of rows: a gap does not stretch it.
- It applies per series, and cuts the regressors at the same rows as the target. The future rows of `dynamic_future_*` regressors are always kept.
- **Local models** are fitted on the window at every backtest origin and at scoring.
- **Foundation models** get the window as their context.
- **Global models** are fitted on the last `train_window` steps of their training data (the final and the backtest model), and `predict` gets the window as history for the lags. **What does not change:** the backtest model is still trained once, before the backtest period. Retraining global models at each origin (G7c) is out of scope.
- A series with no row in the window of an origin is logged and skipped for that origin only.
- Anything but a positive integer raises `ConfigurationError`. A warning is logged when the window is shorter than a model needs: two seasons for the seasonal models, the largest lag plus differencing for MLForecast, `input_size + prediction_length` for NeuralForecast.
- The training-length check (`train_predict_ratio`) still looks at the full history. This is documented.

### 2. Data quality checks

- **How a short series was removed.** Each series is reindexed up to the panel's last timestamp, so the steps after its own end count as missing. With `resample=False`, one such step removes the series. With `resample=True`, it is removed above `missing_data_threshold`, and otherwise padded with zeros. `require_common_end_date=False` counts only the gaps inside the series.
- **`negative_data_threshold=None` also changes the training-length check**, which counts positive values only. Without this, an all-negative series would still be removed, for "insufficient training data".
- **`min_train_predict_ratio` now has an effect.** The field existed but nothing read it. When set through `data_quality_thresholds`, it replaces `train_predict_ratio`.
- **Logging.** Each removed series is logged at WARNING with its reason and figures, then one line per reason with the count. The checks run again for every model, so a run logs this once. The returned `removed` list is unchanged.

### 3. `raise_on_model_error`

- It covers single series as well as whole models. A missing day usually fails one series, inside a Spark UDF or while computing its metric, and that error never reached `evaluate_models`.
- Errors that fail the scoring of a whole model were already raised before this PR. They still are, with either value.

## Known limits

- **Negative targets are still clipped at 0** by the statsforecast, Prophet, MLForecast and NeuralForecast models, in the target and in the forecasts. Local models are also evaluated against clipped actuals, so their metrics on such a series are not comparable with those of the foundation models. Only the foundation models forecast negative prices. This is existing behaviour, now documented, and is worth a follow-up.
- With `raise_on_model_error=True`, a series that does not cover a backtest window of the panel is an error for global and foundation models. Do not combine it with `require_common_end_date=False` for them, unless the series end together.
- MLForecast rejects the whole panel when one series has a gap in the data it receives.

## Tests

New unit tests, on pandas and local Spark:

- **`tests/unit/test_train_window.py` (46)**
  - The exact history per origin, for a local and a foundation-style stub that record what they receive, at D, 15min, H, W and M (local) and at D and 15min (foundation-style), with and without a gap in the window.
  - Future regressor rows are kept while the history is cut.
  - `train_window=None` gives results identical to the previous backtest loop.
  - All three scoring paths, and the training data of global models.
  - `run_forecast` with AutoTheta and MLForecast: a windowed run equals a run on truncated history.
  - Validation and the short-window warning.
- **`tests/unit/test_data_quality_thresholds.py` (26)**
  - The negative check: default, relaxed and disabled.
  - Common end date, with and without `resample`.
  - Unknown keys and bad values.
  - The WARNING log.
- **`tests/unit/test_raise_on_model_error.py` (16)**
  - A failing local, global and foundation model, in both modes.
  - A failing series.
  - `run_forecast` with a day missing from one series.

**Results.** Python 3.12, PySpark 3.5.8, on CPU:

| Tree | Passed | Failed | Skipped |
|---|---|---|---|
| Base commit `e3387548` | 771 | 21 | 1 |
| This branch merged with the current tip of `feature/subhourly-freq` (`edc486e`) | 873 | 4 | 4 |

The 4 failures also occur on the base commit:

- `test_data_quality_checks.py::TestDataQualityChecksIntegration::test_full_pipeline_success` and `test_full_pipeline_with_removals`: their data breaks the common-end-date rule.
- `test_prediction_intervals_conf.py::test_native_interval_flags_match_the_model_classes`: fails only in a full run, in a working directory that an earlier test deleted; it passes on its own.
- `test_timesfm_native_quantiles.py::test_predict_single_quantile_columns_have_the_right_values`: an exact comparison that is off by 2e-15.

The base commit's 17 other failures are the sub-hourly tests, for the same deleted working directory, which `edc486e` fixes for them.

**Default behaviour, compared with the base commit.** `run_forecast` with no new parameter, on a 15min panel where the checks remove a negative and a short series, gives identical evaluation and scoring tables on both commits for SeasonalNaive, AutoTheta, MLForecastLGBM and ChronosBoltTiny. With `train_window=192`, ChronosBoltTiny received exactly 192 steps per series at every origin and at scoring.

Not run: Databricks, GPUs, and the TimesFM, Moirai and `FF*` models with real weights. The repository has no ruff configuration; the new files pass `ruff check` (E, F, I).

🤖 Generated with [Claude Code](https://claude.com/claude-code)
