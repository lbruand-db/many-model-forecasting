"""train_window: the history the models receive at each backtest origin, at training and at scoring.

The models are stubs that record the frames they get, so the windows are compared timestamp by timestamp; the last
tests run real models through Spark, with run_forecast.
"""
import contextlib
import logging
import os
from types import SimpleNamespace

import mlflow
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from pyspark.sql import functions as F

from mmf_sa import Forecaster, run_forecast
from mmf_sa.exceptions import ConfigurationError
from mmf_sa.frequency import parse
from mmf_sa.models.abstract_model import EvaluationRow, ForecastingRegressor
from mmf_sa.train_window import last_train_window, minimum_history, validate_train_window

EXOG = "load"  # a dynamic_future regressor: the row's position in its series, known in the future too


class LocalStub(ForecastingRegressor):
    """A local model that repeats the last value, and records each history it is given."""

    def __init__(self, params):
        super().__init__(params)
        self.histories, self.futures = [], []

    def prepare_data(self, df):
        return df

    def fit(self, x, y=None):
        self.fitted = x

    def predict(self, hist_df, val_df=None):
        self.histories.append(hist_df)
        self.futures.append(val_df)
        h = self.params["prediction_length"]
        last = hist_df[self.params["date_col"]].max()
        dates = [last + self.frequency.offset(i) for i in range(1, h + 1)]
        value = float(hist_df[self.params["target"]].iloc[-1])
        return pd.DataFrame({self.params["date_col"]: dates, self.params["target"]: [value] * h}), None

    def forecast(self, x, spark=None):
        observed = x[self.params["target"]].notna()
        return self.predict(x[observed], x[~observed])


class PanelStub(LocalStub):
    """A foundation-style model: one row per series, holding the horizon array."""

    def predict(self, hist_df, val_df=None):
        self.histories.append(hist_df)
        self.futures.append(val_df)
        h = self.params["prediction_length"]
        last = hist_df.groupby(self.params["group_id"])[self.params["target"]].last()
        return pd.DataFrame({self.params["group_id"]: last.index, self.params["target"]: [
            np.full(h, v) for v in last]}), None

    def calculate_metrics(self, hist_df, val_df, curr_date, spark=None):
        pred_df, _ = self.predict(hist_df, val_df)
        return self.series_metrics(pred_df, val_df, curr_date)


def _params(freq, train_window=None, prediction_length=2, stride=2, backtest_length=6, **extra):
    params = {"name": "stub", "group_id": "uid", "date_col": "ds", "target": "y", "freq": freq, "metric": "mae",
              "prediction_length": prediction_length, "stride": stride, "backtest_length": backtest_length,
              "dynamic_future_numerical": [EXOG], **extra}
    if train_window is not None:
        params["train_window"] = train_window
    return OmegaConf.create(params)


def _series(uid, freq, n, start="2024-01-01", drop=()):
    """A series of n steps without the rows at the positions in drop."""
    dates = pd.date_range(start, periods=n, freq=parse(freq).alias)
    df = pd.DataFrame({"uid": uid, "ds": dates, "y": 10.0 + np.arange(n), EXOG: np.arange(n, dtype=float)})
    return df.drop(index=list(drop)).reset_index(drop=True)


def _origins(df, model, start):
    end, h = df["ds"].max(), model.params["prediction_length"]
    origin, step = start + model.one_ts_offset, model.frequency.offset(model.params["stride"])
    while origin + model.frequency.offset(h) <= end + model.one_ts_offset:
        yield origin
        origin += step


def _expected(df, origin, freq, train_window):
    """The history of one origin, built from the grid: the train_window timestamps before it that exist in df."""
    grid = pd.date_range(end=origin, periods=train_window + 1, freq=parse(freq).alias)[:-1]
    return df[df["ds"].isin(grid)]


@pytest.mark.parametrize("freq", ["D", "15min", "H", "W", "M"])
@pytest.mark.parametrize("gap", [(), (20, 21, 22)], ids=["no gap", "gap in the window"])
def test_local_backtest_passes_the_window_of_each_origin(freq, gap):
    df = _series("a", freq, 30, drop=gap)
    model = LocalStub(_params(freq, train_window=7))
    start = pd.date_range("2024-01-01", periods=30, freq=parse(freq).alias)[23]
    res = model.backtest(df, start=start, group_id="a")
    origins = list(_origins(df, model, start))
    assert len(origins) == 3 and res["backtest_window_start_date"].tolist() == origins
    for origin, history in zip(origins, model.histories):
        pd.testing.assert_frame_equal(history, _expected(df, origin, freq, 7))  # the target and the regressor alike
    # The first origin is step 24, so its window is steps 17 to 23; the gap leaves 4 rows, not 7 older ones.
    assert model.histories[0][EXOG].tolist() == [i for i in range(17, 24) if i not in gap]


@pytest.mark.parametrize("freq", ["D", "15min"])
def test_panel_backtest_passes_the_window_of_each_series(freq):
    df = pd.concat([_series("a", freq, 30), _series("b", freq, 30, drop=(20, 21, 22))], ignore_index=True)
    model = PanelStub(_params(freq, train_window=7))
    start = pd.date_range("2024-01-01", periods=30, freq=parse(freq).alias)[23]
    res = model.backtest(df, start=start)
    origins = list(_origins(df, model, start))
    assert len(origins) == 3 and len(res) == 6
    for origin, history, future in zip(origins, model.histories, model.futures):
        pd.testing.assert_frame_equal(history.sort_index(), _expected(df, origin, freq, 7))
        # The window's actuals, which carry the future regressors, are not cut.
        assert (future.groupby("uid")[EXOG].count() == 2).all()
    assert model.histories[0].groupby("uid").size().to_dict() == {"a": 7, "b": 4}


def test_a_series_without_history_in_the_window_only_misses_that_origin(caplog):
    df = pd.concat([_series("a", "D", 30), _series("b", "D", 30, drop=range(20, 24))], ignore_index=True)
    model = PanelStub(_params("D", train_window=3, stride=1))
    with caplog.at_level(logging.WARNING, logger="mmf_sa.models.abstract_model"):
        res = model.backtest(df, start=pd.Timestamp("2024-01-24"))
    assert res.groupby("uid").size().to_dict() == {"a": 5, "b": 4}
    assert set(model.futures[0]["uid"]) == {"a"}  # no regressor rows for a series that is not in the history
    assert any("no history in the train_window of 3 steps" in r.getMessage() for r in caplog.records)

    local = LocalStub(_params("D", train_window=3, stride=1))
    b = df[df["uid"] == "b"]
    assert len(local.backtest(b, start=pd.Timestamp("2024-01-24"), group_id="b")) == 4


def _backtest_before_train_window(model, df, start, group_id):
    """ForecastingRegressor.backtest as it was before train_window: the expanding window."""
    p = model.params
    df = df.copy().sort_values(by=[p["date_col"]])
    end_date = df[p["date_col"]].max()
    curr_date = start + model.one_ts_offset
    results = []
    while curr_date + model.prediction_length_offset <= end_date + model.one_ts_offset:
        dates = df[p["date_col"]]
        hist = df[dates < np.datetime64(curr_date)]
        actuals = df[(dates >= np.datetime64(curr_date)) & (
            dates < np.datetime64(curr_date + model.prediction_length_offset))]
        metrics = model.calculate_metrics(hist, actuals, curr_date, None)
        results.append(EvaluationRow(group_id, metrics["curr_date"], metrics["metric_name"], metrics["metric_value"],
                                     metrics["forecast"], metrics["actual"], metrics["model_pickle"],
                                     metrics.get("forecast_quantiles")))
        curr_date += model.frequency.offset(p["stride"])
    return pd.DataFrame(results, columns=[p["group_id"], *EvaluationRow._fields[1:]])


@pytest.mark.parametrize("train_window", [None, 10_000], ids=["None", "longer than the history"])
def test_no_train_window_is_the_expanding_window(sample_time_series_data, train_window):
    pytest.importorskip("statsforecast")
    from mmf_sa.models.statsforecast.StatsFcForecastingPipeline import StatsFcAutoTheta
    params = OmegaConf.create({
        "name": "theta", "group_id": "group_id", "date_col": "date_col", "target": "target", "freq": "D",
        "metric": "smape", "prediction_length": 1, "stride": 1, "backtest_length": 4,
        "model_spec": {"season_length": 1, "decomposition_type": "multiplicative"}, "train_window": train_window})
    df = sample_time_series_data.assign(group_id="A")
    start = pd.Timestamp("2023-01-06")
    got = StatsFcAutoTheta(params).backtest(df, start=start, group_id="A").drop(columns="model_pickle")
    old = _backtest_before_train_window(StatsFcAutoTheta(params), df, start, "A").drop(columns="model_pickle")
    assert len(got) == 4
    pd.testing.assert_frame_equal(got, old, check_exact=True)


def _with_future(df, freq, n=2):
    """df followed by n rows per series with the regressor only, as scoring_data adds them."""
    rows = []
    for uid, s in df.groupby("uid"):
        for i in range(1, n + 1):
            rows.append({"uid": uid, "ds": s["ds"].max() + parse(freq).offset(i), "y": np.nan,
                         EXOG: s[EXOG].max() + i})
    return pd.concat([df, pd.DataFrame(rows)], ignore_index=True)


@pytest.mark.parametrize("freq", ["D", "15min", "M"])
def test_last_train_window_is_per_series_and_keeps_the_future_rows(freq):
    # b ends 5 steps before a, and has a gap in its window.
    df = pd.concat([_series("a", freq, 30), _series("b", freq, 25, drop=(22,))], ignore_index=True)
    out = last_train_window(_with_future(df, freq), "uid", "ds", "y", parse(freq), 7)
    history, future = out[out["y"].notna()], out[out["y"].isna()]
    assert history[history["uid"] == "a"][EXOG].tolist() == list(range(23, 30))
    assert history[history["uid"] == "b"][EXOG].tolist() == [18, 19, 20, 21, 23, 24]
    assert future[EXOG].tolist() == [30, 31, 25, 26]


def test_last_train_window_edge_cases():
    df = _series("a", "D", 10)
    assert last_train_window(df, "uid", "ds", "y", parse("D"), None) is df
    df.loc[8, "y"] = np.nan  # a missing target inside the window is history, and does not move the window
    assert last_train_window(df, "uid", "ds", "y", parse("D"), 3)[EXOG].tolist() == [7, 8, 9]
    only_future = _series("new", "D", 4).assign(y=np.nan)
    assert len(last_train_window(only_future, "uid", "ds", "y", parse("D"), 1)) == 4


def test_local_scoring_uses_the_window_and_the_future_rows():
    model = LocalStub(_params("15min", train_window=7))
    res = Forecaster.score_one_local_model(_with_future(_series("a", "15min", 30, drop=(25,)), "15min"), model)
    assert model.histories[0][EXOG].tolist() == [23, 24, 26, 27, 28, 29]
    assert model.futures[0][EXOG].tolist() == [30, 31]
    assert res["y"].iloc[0].tolist() == [39.0, 39.0]


def _forecaster(**conf):
    base = {"freq": "D", "backtest_length": 6, "group_id": "uid", "date_col": "ds", "target": "y", "metric": "mae",
            "prediction_length": 2, "stride": 2, "use_case_name": "uc", "active_models": [],
            "register_models": False, "scoring_output": "out"}
    return Forecaster(conf=OmegaConf.create({**base, **conf}), data_conf={}, spark=None, experiment_id="e")


def test_global_models_are_fitted_on_the_window(monkeypatch):
    monkeypatch.setattr(mlflow, "start_run", lambda **k: contextlib.nullcontext())
    for name in ("autolog", "set_tag", "set_logged_model_tags"):
        monkeypatch.setattr(mlflow, name, lambda *a, **k: None)
    f = _forecaster()
    df = pd.concat([_series("a", "D", 30), _series("b", "D", 30)], ignore_index=True)
    final, backtest = PanelStub(_params("D", 7)), PanelStub(_params("D", 7))
    for m in (final, backtest):
        m.register = lambda **k: SimpleNamespace(model_id="m", model_uri="models:/m")
    models, calls = [final, backtest], []
    monkeypatch.setattr(f, "prepare_data_for_global_model", lambda mode=None: (df, []))
    monkeypatch.setattr(f.model_registry, "get_model", lambda name, override_conf=None: models.pop(0))
    monkeypatch.setattr(f, "backtest_global_model", lambda **k: calls.append(k))
    f.evaluate_global_model(OmegaConf.create({"name": "stub", "train_window": 7}))
    for uid in ("a", "b"):
        assert final.fitted[final.fitted["uid"] == uid][EXOG].tolist() == list(range(23, 30))
        assert backtest.fitted[backtest.fitted["uid"] == uid][EXOG].tolist() == list(range(17, 24))
    assert len(calls[0]["train_df"]) == 48  # the backtest gets all the history, and applies the window per origin


@pytest.mark.parametrize("model_type", ["global", "foundation"])
def test_panel_scoring_uses_the_window_and_the_future_rows(monkeypatch, model_type):
    """The frame that score_global_model and score_foundation_model hand to the model."""
    f = _forecaster()
    df = _with_future(pd.concat([_series("a", "D", 30), _series("b", "D", 30)], ignore_index=True), "D")
    seen = []

    class Stop(Exception):
        pass

    def capture(frame, spark=None):
        seen.append(frame)
        raise Stop

    model = SimpleNamespace(predict=capture, forecast=capture)
    monkeypatch.setattr(f, "get_model_for_scoring", lambda conf: (model, "models:/m"))
    monkeypatch.setattr(f, "get_model_with_native_quantiles", lambda conf: model)
    monkeypatch.setattr(f, "prepare_data_for_global_model", lambda mode=None: (df, []))
    score = getattr(f, f"score_{model_type}_model")
    for train_window, first in ((7, 23), (None, 0)):
        with pytest.raises(Stop):
            score(OmegaConf.create({"name": "stub", "train_window": train_window}))
        for _, s in seen.pop().groupby("uid"):
            assert s[EXOG].tolist() == list(range(first, 32))  # the history, then the 2 future rows


@pytest.mark.parametrize("value", [0, -1, 1.5, 56.0, "56", True, [7]])
def test_invalid_train_window(value):
    with pytest.raises(ConfigurationError, match="train_window must be a positive integer"):
        validate_train_window(value)
    with pytest.raises(ConfigurationError, match="train_window"):
        _forecaster(train_window=value)
    with pytest.raises(ConfigurationError, match="train_window"):
        run_forecast(spark=None, train_data="t", group_id="uid", date_col="ds", target="y", freq="D",
                     prediction_length=1, backtest_length=1, stride=1, train_window=value)


def test_valid_train_window():
    assert validate_train_window(None) is None
    assert validate_train_window(np.int64(56)) == 56


@pytest.mark.parametrize("conf, needed", [
    ({"framework": "StatsForecast", "model_spec": {"season_length": 7}}, 14),
    ({"framework": "StatsForecast", "model_spec": {"season_length": [96, 672]}}, 1344),
    ({"framework": "StatsForecast", "model_spec": {"season_length": 7, "window_size": 3}}, 21),
    ({"framework": "StatsForecast", "model_spec": {"window_size": 7}}, 7),
    ({"framework": "StatsForecast", "model_spec": {"season_length": 1}}, None),
    ({"framework": "StatsForecast"}, None),
    ({"framework": "Chronos"}, None),
    ({"framework": "MLForecast", "features": {"lags": [1, 28], "target_transforms": ["differences_1_7"],
                                              "lag_transforms": {30: ["none"]}}}, 37),
    ({"framework": "MLForecast", "num_windows": 2, "prediction_length": 5, "feature_space": {
        "lags": [[1], [1, 14]], "target_transforms": ["none", "differences_1", "differences_7"],
        "lag_transforms": ["none", "rolling_mean_7"]}}, 32),
    ({"framework": "MLForecast", "season_length": 7}, 8),
    ({"framework": "NeuralForecast", "input_size_factor": 2, "prediction_length": 10}, 30),
    ({"framework": "NeuralForecast", "input_size": 192, "input_size_factor": 2, "prediction_length": 10}, 202),
])
def test_minimum_history(conf, needed):
    assert minimum_history(OmegaConf.create(conf)) == needed


def test_a_window_shorter_than_the_models_need_is_logged(caplog):
    conf = {"active_models": ["StatsForecastAutoETS", "StatsForecastBaselineNaive", "MLForecastLGBM"]}
    with caplog.at_level(logging.WARNING, logger="mmf_sa.Forecaster"):
        f = _forecaster(train_window=10, **conf)
        messages = [r.getMessage() for r in caplog.records]
        assert len(messages) == 2
        assert "train_window=10 is shorter than the 14 steps of history that StatsForecastAutoETS" in messages[0]
        assert "MLForecastLGBM" in messages[1]
        assert all(f.model_registry.get_model_conf(m)["train_window"] == 10 for m in conf["active_models"])
        caplog.clear()
        assert "train_window" not in _forecaster(**conf).model_registry.get_model_conf("StatsForecastAutoETS")
        _forecaster(train_window=56, **conf)
        assert not caplog.records


# run_forecast with real models, on a local Spark session.


@pytest.fixture(scope="module")
def spark(spark_session):
    spark_session.conf.set("spark.sql.shuffle.partitions", "4")
    try:
        spark_session.createDataFrame(pd.DataFrame({"a": [1]})).groupBy("a").applyInPandas(
            lambda p: p, "a long").collect()
    except Exception as err:  # PySpark 3.4 workers cannot start on Python 3.12
        pytest.skip(f"Spark Python workers unavailable: {type(err).__name__}")
    return spark_session


@pytest.fixture(scope="module")
def tmp(tmp_path_factory, spark, request):
    path = tmp_path_factory.mktemp("train_window")
    os.chdir(path)  # an earlier test can leave the working directory deleted (fixtures.temp_dir)
    mlflow.set_tracking_uri(f"sqlite:///{path}/mlruns.db")
    yield path
    os.chdir(request.config.rootpath)


H, WINDOW = 4, 42  # 42: more than the 30 steps that MLForecastLGBM needs (lag 28, one difference)


def _panel():
    rng = np.random.default_rng(0)
    t = np.arange(90)
    # A break after step 45: the models that see the older regime forecast differently.
    level = np.where(t < 45, 200.0, 50.0)
    return pd.concat([pd.DataFrame({
        "uid": uid, "ds": pd.date_range("2025-01-06", periods=90),
        EXOG: 5 * np.sin(2 * np.pi * t / 7), "y": level + 8 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 1, 90)})
        for uid in ("a", "b")], ignore_index=True)


def _run(spark, tmp, case, train, scoring, model, **kwargs):
    mlflow.create_experiment(f"{tmp}/{case}", artifact_location=(tmp / "artifacts" / case).as_uri())
    run_id = run_forecast(
        spark=spark, train_data=train, scoring_data=scoring, scoring_output=f"default.tw_{case}_scoring",
        evaluation_output=f"default.tw_{case}_eval", group_id="uid", date_col="ds", target="y", freq="D",
        prediction_length=H, backtest_length=H, stride=H, active_models=[model], experiment_path=f"{tmp}/{case}",
        use_case_name=case, register_models=False, dynamic_future_numerical=[EXOG],
        conf={"models": {"MLForecastLGBM": {"model_params": {"n_estimators": 20, "min_child_samples": 2}}}}, **kwargs)
    evaluation = (spark.table(f"default.tw_{case}_eval").filter(F.col("run_id") == run_id)
                  .select("uid", "forecast", "actual", "metric_value").orderBy("uid").toPandas())
    score = (spark.table(f"default.tw_{case}_scoring").filter(F.col("run_id") == run_id)
             .select("uid", "ds", "y").orderBy("uid").toPandas())
    return evaluation, score


@pytest.mark.parametrize("model, module", [
    ("StatsForecastAutoTheta", "statsforecast"), ("MLForecastLGBM", "mlforecast")])
def test_a_run_with_a_window_equals_a_run_on_the_truncated_history(spark, tmp, model, module):
    """A local and a global model, with a future regressor: scoring and the backtest window see WINDOW steps only."""
    pytest.importorskip(module)
    full = _panel()
    history = full.groupby("uid").head(90 - H).reset_index(drop=True)
    future = full.groupby("uid").tail(H).drop(columns="y").reset_index(drop=True)
    case = model.lower()
    evaluation, score = _run(spark, tmp, f"{case}_window", history, future, model, train_window=WINDOW)
    expanding_evaluation, expanding_score = _run(spark, tmp, f"{case}_expanding", history, future, model)
    assert len(evaluation) == len(score) == 2

    # Scoring: the same forecasts as from the last WINDOW steps alone.
    last = history.groupby("uid").tail(WINDOW).reset_index(drop=True)
    _, truncated_score = _run(spark, tmp, f"{case}_scoring", last, future, model)
    np.testing.assert_allclose(np.stack(score["y"]), np.stack(truncated_score["y"]))
    assert not np.allclose(np.stack(score["y"]), np.stack(expanding_score["y"]))

    # Backtest: the one origin is H steps before the end, so its history is the WINDOW steps before that.
    before = history.groupby("uid").tail(WINDOW + H).reset_index(drop=True)
    truncated_evaluation, _ = _run(spark, tmp, f"{case}_backtest", before, future, model)
    np.testing.assert_allclose(np.stack(evaluation["forecast"]), np.stack(truncated_evaluation["forecast"]))
    np.testing.assert_allclose(np.stack(evaluation["actual"]), np.stack(expanding_evaluation["actual"]))
    assert not np.allclose(np.stack(evaluation["forecast"]), np.stack(expanding_evaluation["forecast"]))
