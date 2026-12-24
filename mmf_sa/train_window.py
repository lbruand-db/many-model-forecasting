"""The calibration window (run_forecast's train_window): how much history the models see before each forecast origin.

train_window is a number of steps of the run's frequency. At an origin t (the first forecast step), a series' history
is the rows with t - offset(train_window) <= ds < t. The window is a span of time, not a number of rows, so a gap in
the series does not stretch it. None is the expanding window: all the history before t.
"""
import numbers
from collections.abc import Iterable, Mapping
from typing import Any, Optional

import pandas as pd

from mmf_sa.exceptions import ConfigurationError
from mmf_sa.frequency import Frequency


def validate_train_window(train_window: Any) -> Optional[int]:
    """train_window as an int, or None (expanding window); raises ConfigurationError unless it is a positive integer."""
    if train_window is None:
        return None
    if isinstance(train_window, bool) or not isinstance(train_window, numbers.Integral) or train_window <= 0:
        raise ConfigurationError(
            f"train_window must be a positive integer (a number of freq steps) or None, got {train_window!r}")
    return int(train_window)


def window_start(origin: pd.Timestamp, frequency: Frequency, train_window: int) -> pd.Timestamp:
    """The first timestamp of the window that ends just before origin."""
    return origin - frequency.offset(train_window)


def last_train_window(
        df: pd.DataFrame, group_id: str, date_col: str, target: str, frequency: Frequency, train_window: Optional[int],
) -> pd.DataFrame:
    """
    The rows of df that a model fitted on df, or forecasting from its end, may use: the last train_window steps of each
    series, up to and including the last timestamp where its target is known.
    Every column (target and regressors) is cut at the same rows. Rows after a series' last known target are always
    kept: they hold the future values of the dynamic_future_* regressors.
    Returns: df itself when train_window is None, a filtered copy otherwise.
    """
    if train_window is None:
        return df
    dates = pd.to_datetime(df[date_col])
    known = df[target].notna()
    last = dates[known].groupby(df.loc[known, group_id].to_numpy()).max()
    starts = {key: window_start(ts + frequency.offset(1), frequency, train_window) for key, ts in last.items()}
    # A series without any known target has no start (NaT), and only future rows: they are kept.
    start = pd.to_datetime(df[group_id].map(starts))
    return df[(dates >= start) | start.isna()].copy()


def _flatten(value) -> list:
    if value is None:
        return []
    if isinstance(value, Iterable) and not isinstance(value, (str, Mapping)):
        return [x for item in value for x in _flatten(item)]
    return [value]


def _differencing(transform) -> int:
    """Rows consumed by an MLForecast target transform: 8 for "differences_1_7", 0 for the other ones."""
    name, *lags = str(transform).split("_")
    return sum(int(lag) for lag in lags) if name == "differences" else 0


def _mlforecast_minimum(model_conf) -> int:
    auto = model_conf.get("feature_space")
    features = auto or model_conf.get("features") or {}
    lags = _flatten(features.get("lags"))
    lag_transforms = features.get("lag_transforms")
    if isinstance(lag_transforms, Mapping):
        lags += [lag for lag, names in lag_transforms.items() if any(str(n).lower() != "none" for n in names or [])]
    if not lags and not features:
        lags = _flatten(model_conf.get("season_length"))
    differencing = [_differencing(t) for t in _flatten(features.get("target_transforms"))]
    # The hyperparameter search picks one transform of the list, the fixed model applies all of them.
    consumed = (max if auto else sum)(differencing or [0])
    held_out = int(model_conf.get("num_windows", 0)) * int(model_conf.get("prediction_length", 0))
    return max([int(lag) for lag in lags] or [0]) + consumed + 1 + held_out


def minimum_history(model_conf: Mapping) -> Optional[int]:
    """
    Steps of history below which a model of the configuration cannot use its settings, or None when it has no such
    setting (e.g. the foundation models, Naive, Prophet). An estimate, for a warning:
    - seasonal models (model_spec.season_length): two seasons, or window_size seasons for SeasonalWindowAverage;
    - WindowAverage: window_size;
    - MLForecast: the largest lag, plus the differencing and one training row (and, for the hyperparameter search, its
      held-out windows);
    - NeuralForecast: input_size + prediction_length, one training window.
    """
    framework = model_conf.get("framework")
    if framework == "MLForecast":
        return _mlforecast_minimum(model_conf)
    if framework == "NeuralForecast":
        horizon = int(model_conf.get("prediction_length", 0))
        input_size = model_conf.get("input_size")
        if input_size is None:
            input_size = model_conf.get("input_size_factor", 0) * horizon
        return int(input_size) + horizon
    spec = model_conf.get("model_spec") or {}
    season = max([int(s) for s in _flatten(spec.get("season_length"))] or [1])
    window_size = int(spec.get("window_size") or 0)
    return max(2 * season if season > 1 else 0, window_size * season) or None
