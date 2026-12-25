"""raise_on_model_error: a failing model or series fails the run, instead of leaving a hole in the outputs."""
import logging
import os

import mlflow
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from pyspark.sql import functions as F

import mmf_sa
from mmf_sa import Forecaster, run_forecast
from mmf_sa.exceptions import DataPreparationError, ModelPredictionError
from mmf_sa.models.abstract_model import ForecastingRegressor

MODELS = ["StatsForecastBaselineNaive", "MLForecastLGBM", "ChronosBoltTiny"]  # local, global, foundation
KINDS = {"StatsForecastBaselineNaive": "local", "MLForecastLGBM": "global", "ChronosBoltTiny": "foundation"}


def _forecaster(**conf):
    base = {"freq": "D", "backtest_length": 4, "group_id": "uid", "date_col": "ds", "target": "y", "metric": "mae",
            "prediction_length": 2, "stride": 2, "use_case_name": "uc", "active_models": MODELS}
    return Forecaster(conf=OmegaConf.create({**base, **conf}), data_conf={}, spark=None, experiment_id="e")


def _fail_on(monkeypatch, f, step, failing, error):
    """Replaces f.evaluate_*_model or f.score_*_model with stubs, of which one raises; returns the models that ran."""
    ran = []

    def run(conf):
        ran.append(conf["name"])
        if conf["name"] == failing:
            raise error

    for kind in KINDS.values():
        monkeypatch.setattr(f, f"{step}_{kind}_model", run)
    return ran


@pytest.mark.parametrize("error", [ModelPredictionError("boom"), ValueError("boom")], ids=["MMF error", "other error"])
@pytest.mark.parametrize("failing", MODELS)
def test_evaluate_models(monkeypatch, caplog, failing, error):
    f = _forecaster()
    ran = _fail_on(monkeypatch, f, "evaluate", failing, error)
    # Default: logged, the other models run, and a failed global or foundation model is not scored.
    assert f.evaluate_models() == (set() if KINDS[failing] == "local" else {failing})
    assert ran == MODELS

    f = _forecaster(raise_on_model_error=True)
    ran = _fail_on(monkeypatch, f, "evaluate", failing, error)
    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="mmf_sa.Forecaster"), pytest.raises(type(error), match="boom"):
        f.evaluate_models()
    assert ran == MODELS[: MODELS.index(failing) + 1]
    assert any(failing in r.getMessage() for r in caplog.records)  # logged before it is raised


@pytest.mark.parametrize("raise_on_model_error", [False, True])
def test_score_models_raises_a_model_error_in_both_modes(monkeypatch, caplog, raise_on_model_error):
    f = _forecaster(raise_on_model_error=raise_on_model_error)
    _fail_on(monkeypatch, f, "score", "MLForecastLGBM", ValueError("boom"))
    with caplog.at_level(logging.ERROR, logger="mmf_sa.Forecaster"), pytest.raises(ValueError, match="boom"):
        f.score_models()
    logged = any("Error while scoring model MLForecastLGBM" in r.getMessage() for r in caplog.records)
    assert logged is raise_on_model_error


class _Stub(ForecastingRegressor):
    def prepare_data(self, df):
        return df

    def fit(self, x, y=None):
        pass

    def predict(self, hist_df, val_df=None):
        raise ModelPredictionError("boom")

    def forecast(self, x, spark=None):
        return "not a forecast", None


def _params(**extra):
    return OmegaConf.create({"name": "stub", "group_id": "uid", "date_col": "ds", "target": "y", "freq": "D",
                             "metric": "mae", "prediction_length": 2, "stride": 2, "backtest_length": 4, **extra})


def _frame(uid="a", n=20):
    return pd.DataFrame({"uid": uid, "ds": pd.date_range("2024-01-01", periods=n), "y": np.arange(n, dtype=float)})


def test_one_failing_series_of_a_local_model():
    assert Forecaster.evaluate_one_local_model(_frame(), _Stub(_params())).empty
    assert Forecaster.score_one_local_model(_frame(), _Stub(_params()))["y"].tolist() == [None]
    model = _Stub(_params(raise_on_model_error=True))
    with pytest.raises(ModelPredictionError, match="boom"):
        Forecaster.evaluate_one_local_model(_frame(), model)
    with pytest.raises(TypeError):
        Forecaster.score_one_local_model(_frame(), model)


def test_one_failing_series_of_a_global_or_foundation_model():
    pred = pd.DataFrame({"uid": ["a", "b"], "y": [np.ones(2), np.ones(2)]})
    actuals = pd.concat([_frame("a", 2), _frame("b", 1)])  # b misses a step of the window
    rows = _Stub(_params()).series_metrics(pred, actuals, pd.Timestamp("2024-01-01"))
    assert [row.key for row in rows] == ["a"]
    with pytest.raises(ValueError):
        _Stub(_params(raise_on_model_error=True)).series_metrics(pred, actuals, pd.Timestamp("2024-01-01"))


def test_a_series_without_history_in_the_train_window():
    df = _frame().drop(index=range(10, 16))
    start = pd.Timestamp("2024-01-16")
    assert _Stub(_params(train_window=3, stride=100)).backtest(df, start=start, group_id="a").empty
    with pytest.raises(DataPreparationError, match="no history in the train_window"):
        _Stub(_params(train_window=3, raise_on_model_error=True)).backtest(df, start=start, group_id="a")


@pytest.mark.parametrize("conf, kwargs, expected", [
    (None, {}, False),
    (None, {"raise_on_model_error": True}, True),
    ({"raise_on_model_error": True}, {}, True),
])
def test_run_forecast_passes_the_flag_through_the_conf(monkeypatch, conf, kwargs, expected):
    captured = {}

    class Capture:
        def __init__(self, conf, data_conf, spark, run_id):
            captured["conf"] = conf

        def evaluate_score(self, evaluate, score):
            return "run"

    monkeypatch.setattr(mmf_sa, "Forecaster", Capture)
    run_forecast(spark=None, train_data="t", group_id="uid", date_col="ds", target="y", freq="D", prediction_length=1,
                 backtest_length=1, stride=1, conf=conf, **kwargs)
    assert bool(captured["conf"].get("raise_on_model_error", False)) is expected


@pytest.fixture(scope="module")
def spark(spark_session):
    spark_session.conf.set("spark.sql.shuffle.partitions", "4")
    try:
        spark_session.createDataFrame(pd.DataFrame({"a": [1]})).groupBy("a").applyInPandas(
            lambda p: p, "a long").collect()
    except Exception as err:  # PySpark 3.4 workers cannot start on Python 3.12
        pytest.skip(f"Spark Python workers unavailable: {type(err).__name__}")
    return spark_session


@pytest.fixture
def workdir(tmp_path, spark, request):
    os.chdir(tmp_path)  # an earlier test can leave the working directory deleted (fixtures.temp_dir)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlruns.db")
    yield tmp_path
    os.chdir(request.config.rootpath)


@pytest.mark.parametrize("model, module, evaluated, error", [
    ("StatsForecastBaselineNaive", "statsforecast", ["DE"], "do not have the same number of rows"),
    # MLForecast rejects the whole panel when one series has a gap.
    ("MLForecastLGBM", "mlforecast", [], "missing or duplicate timestamps"),
])
def test_a_day_missing_from_the_source(spark, workdir, model, module, evaluated, error):
    """A day missing from one series' backtest period: by default the run succeeds, with rows missing."""
    pytest.importorskip(module)
    mlflow.create_experiment(f"{workdir}/exp", artifact_location=(workdir / "artifacts").as_uri())
    df = pd.concat([_frame("DE", 90), _frame("FR", 90)], ignore_index=True)
    df = df[~((df["uid"] == "FR") & (df["ds"] == df["ds"].max() - pd.Timedelta(days=1)))]
    table = f"default.missing_day_{model.lower()}"

    def run(**kwargs):
        return run_forecast(
            spark=spark, train_data=df, evaluation_output=table, group_id="uid", date_col="ds", target="y", freq="D",
            prediction_length=4, backtest_length=4, stride=4, active_models=[model], experiment_path=f"{workdir}/exp",
            use_case_name="uc", register_models=False,
            conf={"models": {"MLForecastLGBM": {"model_params": {"n_estimators": 5}}}}, **kwargs)

    run_id = run()
    rows = []
    if spark.catalog.tableExists(table):  # no model wrote to it otherwise
        rows = spark.table(table).filter(F.col("run_id") == run_id).select("uid").toPandas()["uid"].tolist()
    assert rows == evaluated
    with pytest.raises(Exception, match=error):
        run(raise_on_model_error=True)


@pytest.mark.parametrize("model_name", ["ChronosBoltTiny", "Chronos2"])
def test_a_series_missing_an_origin_day_with_the_chronos_models(monkeypatch, model_name):
    from mmf_sa.models.chronosforecast import ChronosPipeline

    ds = pd.date_range("2026-08-01", "2026-08-31")
    df = pd.concat([pd.DataFrame({"unique_id": u, "ds": ds, "y": np.arange(31.0)}) for u in ("a", "b")])
    df = df[(df["unique_id"] == "a") | (df["ds"] != "2026-08-21")]

    def predict(self, hist_df, val_df=None, curr_date=None, spark=None):
        ids = hist_df["unique_id"].unique()
        return pd.DataFrame({"unique_id": ids, "ds": [[curr_date]] * len(ids), "y": [np.array([1.0])] * len(ids)}), None

    model_class = getattr(ChronosPipeline, model_name)
    monkeypatch.setattr(model_class, "predict", predict)
    params = dict(name=model_name, freq="D", prediction_length=1, backtest_length=14, stride=1, metric="mae",
                  group_id="unique_id", date_col="ds", target="y")
    start = pd.Timestamp("2026-08-17")
    assert len(model_class(OmegaConf.create(params)).backtest(df, start=start)) == 27  # 2 x 14, minus the missing one
    with pytest.raises(KeyError):
        model_class(OmegaConf.create({**params, "raise_on_model_error": True})).backtest(df, start=start)
