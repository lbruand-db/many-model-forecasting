"""Configurable data quality checks: data_quality_thresholds, require_common_end_date and the log of removed series."""
import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

import mmf_sa
from mmf_sa import Forecaster, run_forecast
from mmf_sa.data_quality_checks import DataQualityChecks, DataQualityThresholds
from mmf_sa.exceptions import ConfigurationError, ParameterValidationError

LOGGER = "mmf_sa.data_quality_checks"
FAKE_SPARK = SimpleNamespace(createDataFrame=lambda df: df)  # the checks run in pandas


def _series(uid, y, freq="D", start="2024-01-01"):
    return pd.DataFrame({"uid": uid, "ds": pd.date_range(start, periods=len(y), freq=freq), "y": np.asarray(y, float)})


def _conf(freq="D", **extra):
    return OmegaConf.create({"group_id": "uid", "date_col": "ds", "target": "y", "freq": freq, "backtest_length": 10,
                             "prediction_length": 5, "train_predict_ratio": 1, "data_quality_check": True,
                             "resample": False, **extra})


def _checks(df, **conf):
    return DataQualityChecks(SimpleNamespace(toPandas=df.copy), _conf(**conf), FAKE_SPARK)


def _prices(n=100, negative=0.3):
    """A signed series (e.g. a system imbalance), of which the given share is negative."""
    y = np.full(n, 40.0)
    y[: int(n * negative)] = -25.0
    return np.random.default_rng(0).permutation(y)


@pytest.fixture
def signed_panel():
    return pd.concat([_series("DE", np.full(100, 40.0)), _series("BE", _prices())], ignore_index=True)


@pytest.mark.parametrize("thresholds, removed", [
    (None, ["BE"]),  # the default drops the series, as before
    ({}, ["BE"]),
    ({"negative_data_threshold": None}, []),
    ({"negative_data_threshold": 0.5}, []),
    ({"negative_data_threshold": 0.25}, ["BE"]),
    ({"missing_data_threshold": 0.5}, ["BE"]),  # the other thresholds keep their defaults
])
def test_negative_check(signed_panel, thresholds, removed):
    conf = {} if thresholds is None else {"data_quality_thresholds": thresholds}
    clean, got = _checks(signed_panel, **conf).run()
    assert got == removed
    assert set(clean["uid"]) == {"DE", "BE"} - set(removed)


def test_without_the_negative_check_values_are_kept_as_they_are(signed_panel):
    clean, _ = _checks(signed_panel, data_quality_thresholds={"negative_data_threshold": None}).run()
    kept = clean[clean["uid"] == "BE"].sort_values("ds")["y"].to_numpy()
    np.testing.assert_array_equal(kept, signed_panel[signed_panel["uid"] == "BE"]["y"].to_numpy())


def test_an_all_negative_series_has_training_data_only_without_the_negative_check():
    df = pd.concat([_series("DE", np.full(50, 40.0)), _series("BE", np.full(50, -25.0)),
                    _series("off", np.zeros(50))], ignore_index=True)
    checks = _checks(df)
    assert checks.run()[1] == ["BE", "off"]
    assert checks.metrics.removal_reasons == {"insufficient training data": 2}
    # Zeros are not data, with or without the check.
    assert _checks(df, data_quality_thresholds={"negative_data_threshold": None}).run()[1] == ["off"]


def test_min_train_predict_ratio_replaces_train_predict_ratio():
    df = _series("a", np.full(50, 40.0))  # 39 points before the backtest period, prediction_length 5
    assert _checks(df, train_predict_ratio=1).run()[1] == []
    with pytest.raises(Exception, match="No time series passed"):
        _checks(df, train_predict_ratio=8).run()
    assert _checks(df, train_predict_ratio=8, data_quality_thresholds={"min_train_predict_ratio": 7}).run()[1] == []
    with pytest.raises(Exception, match="No time series passed"):
        _checks(df, train_predict_ratio=1, data_quality_thresholds={"min_train_predict_ratio": 8}).run()
    # Other thresholds leave train_predict_ratio in charge.
    with pytest.raises(Exception, match="No time series passed"):
        _checks(df, train_predict_ratio=8, data_quality_thresholds={"missing_data_threshold": 0.1}).run()


def _short_panel(freq="D", missing=5):
    return pd.concat([_series("FR", np.full(100, 40.0), freq), _series("BE", np.full(100 - missing, 30.0), freq)],
                     ignore_index=True)


@pytest.mark.parametrize("freq", ["D", "15min"])
def test_common_end_date(freq):
    df = _short_panel(freq)
    assert _checks(df, freq=freq).run()[1] == ["BE"]
    assert _checks(df, freq=freq, require_common_end_date=True).run()[1] == ["BE"]
    clean, removed = _checks(df, freq=freq, require_common_end_date=False).run()
    assert removed == []
    pd.testing.assert_frame_equal(clean.sort_values(["uid", "ds"]).reset_index(drop=True)[["uid", "ds", "y"]],
                                  df.sort_values(["uid", "ds"]).reset_index(drop=True), check_dtype=False)


def test_common_end_date_with_resample():
    """With resample, a series that ends early is padded with zeros up to the panel's end, unless it lacks too much."""
    be = _checks(_short_panel(), resample=True).run()[0].query("uid == 'BE'").sort_values("ds")
    assert len(be) == 100 and (be["y"].iloc[-5:] == 0).all()
    be = _checks(_short_panel(), resample=True, require_common_end_date=False).run()[0].query("uid == 'BE'")
    assert len(be) == 95 and (be["y"] == 30).all()
    assert _checks(_short_panel(missing=30), resample=True).run()[1] == ["BE"]
    assert _checks(_short_panel(missing=30), resample=True, require_common_end_date=False).run()[1] == []


def test_gaps_inside_a_series_still_remove_it_without_a_common_end_date():
    df = _short_panel()
    df = df.drop(index=df[(df["uid"] == "BE") & (df["ds"] == pd.Timestamp("2024-02-01"))].index)
    assert _checks(df, require_common_end_date=False).run()[1] == ["BE"]


def test_removed_series_are_logged_with_their_reason(caplog):
    df = pd.concat([_series("DE", np.full(100, 40.0)), _series("BE", _prices()), _series("NL", _prices()),
                    _series("FR", np.full(95, 40.0)), _series("AT", np.full(100, 0.0))], ignore_index=True)
    checks = _checks(df)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        _, removed = checks.run()
    assert removed == ["AT", "BE", "FR", "NL"]
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    series, summary = messages[:4], messages[4:]
    negative = "negative data ratio exceeds threshold (0.2)"
    assert series[0].startswith("Data quality checks removed series AT: insufficient training data (0 points")
    assert series[1] == f"Data quality checks removed series BE: {negative} (30.0% of the values are negative)"
    assert series[2].startswith("Data quality checks removed series FR: missing entries detected")
    assert "5 of 100 steps missing, 5 of them after its last timestamp 2024-04-04" in series[2]
    assert "require_common_end_date" in series[2]
    assert "removed series NL" in series[3]
    assert sorted(summary) == sorted([
        "Data quality checks removed 1 of 5 series: insufficient training data",
        f"Data quality checks removed 2 of 5 series: {negative}",
        "Data quality checks removed 1 of 5 series: missing entries detected and resampling disabled",
    ])
    caplog.clear()
    _checks(df).run(log_removed=False)
    _checks(_series("DE", np.full(100, 40.0))).run()
    assert not caplog.records


def test_removed_series_are_logged_when_none_is_left(caplog):
    with caplog.at_level(logging.WARNING, logger=LOGGER), pytest.raises(Exception, match="No time series passed"):
        _checks(_series("BE", _prices())).run()
    assert any("removed series BE" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("thresholds", [
    {"negative_threshold": 0.5}, {"negative_data_threshold": None, "typo": 1}, {"negative_data_threshold": "0.5"},
    {"missing_data_threshold": None}, {"min_train_predict_ratio": True}, 0.5,
])
def test_invalid_thresholds_raise(thresholds):
    with pytest.raises(ConfigurationError, match="data_quality_thresholds"):
        DataQualityThresholds.from_conf(thresholds)
    with pytest.raises(ConfigurationError, match="data_quality_thresholds"):
        _forecaster(data_quality_thresholds=thresholds)
    with pytest.raises(ConfigurationError, match="data_quality_thresholds"):
        _run_forecast(data_quality_thresholds=thresholds)


def test_out_of_range_thresholds_raise():
    with pytest.raises(ParameterValidationError, match="negative_data_threshold must be between 0 and 1"):
        _run_forecast(data_quality_thresholds={"negative_data_threshold": 2})


def _forecaster(**conf):
    base = OmegaConf.to_container(_conf(use_case_name="uc", active_models=[], stride=1, metric="mae"))
    return Forecaster(conf=OmegaConf.create({**base, **conf}), data_conf={}, spark=FAKE_SPARK, experiment_id="e")


def _run_forecast(**kwargs):
    return run_forecast(spark=None, train_data="t", group_id="uid", date_col="ds", target="y", freq="D",
                        prediction_length=1, backtest_length=1, stride=1, **kwargs)


@pytest.mark.parametrize("conf, kwargs, thresholds, common_end", [
    (None, {}, None, True),
    (None, {"data_quality_thresholds": {"negative_data_threshold": None}, "require_common_end_date": False},
     {"negative_data_threshold": None}, False),
    ({"data_quality_thresholds": {"missing_data_threshold": 0.1, "negative_data_threshold": 0.3},
      "require_common_end_date": False},
     {"data_quality_thresholds": {"negative_data_threshold": None}},
     {"missing_data_threshold": 0.1, "negative_data_threshold": None}, False),
])
def test_run_forecast_passes_the_settings_through_the_conf(monkeypatch, conf, kwargs, thresholds, common_end):
    captured = {}

    class Capture:
        def __init__(self, conf, data_conf, spark, run_id):
            captured["conf"] = conf

        def evaluate_score(self, evaluate, score):
            return "run"

    monkeypatch.setattr(mmf_sa, "Forecaster", Capture)
    _run_forecast(conf=conf, **kwargs)
    assert captured["conf"].get("data_quality_thresholds") == thresholds
    assert captured["conf"].get("require_common_end_date", True) is common_end


def test_the_forecaster_logs_the_removed_series_once(signed_panel, caplog):
    """The checks run again for every model; their log does not repeat."""
    f = _forecaster()
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        for _ in range(3):
            assert f.run_quality_checks(SimpleNamespace(toPandas=signed_panel.copy))[1] == ["BE"]
    assert sum("removed series BE" in r.getMessage() for r in caplog.records) == 1
