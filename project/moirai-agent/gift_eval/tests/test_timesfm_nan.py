#  Copyright (c) 2024, Salesforce, Inc.
#  SPDX-License-Identifier: Apache-2
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import dataclasses
import logging
import sys
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import timesfm
import torch
from timesfm.timesfm_2p5 import timesfm_2p5_base, timesfm_2p5_torch

GIFT_EVAL_DIR = Path(__file__).resolve().parents[1]
if str(GIFT_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(GIFT_EVAL_DIR))

import agent
import tsf_models


def _make_tiny_timesfm(seed: int = 0):
    """Build a small random-init TimesFM 2.5 model using the real decode path."""
    torch.manual_seed(seed)
    base_cfg = timesfm_2p5_base.TimesFM_2p5_200M_Definition()
    small_tf = dataclasses.replace(
        base_cfg.stacked_transformers.transformer,
        model_dims=64,
        hidden_dims=64,
        num_heads=4,
    )
    small_st = dataclasses.replace(
        base_cfg.stacked_transformers,
        num_layers=2,
        transformer=small_tf,
    )
    small_cfg = dataclasses.replace(
        base_cfg,
        tokenizer=dataclasses.replace(
            base_cfg.tokenizer, hidden_dims=64, output_dims=64
        ),
        stacked_transformers=small_st,
        output_projection_point=dataclasses.replace(
            base_cfg.output_projection_point, input_dims=64, hidden_dims=64
        ),
        output_projection_quantiles=dataclasses.replace(
            base_cfg.output_projection_quantiles, input_dims=64, hidden_dims=64
        ),
    )

    class TinyModule(timesfm_2p5_torch.TimesFM_2p5_200M_torch_module):
        config = small_cfg

    class TinyTimesFM(timesfm_2p5_torch.TimesFM_2p5_200M_torch):
        pass

    model = TinyTimesFM()
    model.model = TinyModule()
    model.model.eval()
    return model


def _make_forecaster(seed: int = 0):
    tiny_model = _make_tiny_timesfm(seed=seed)
    with patch.object(
        timesfm.TimesFM_2p5_200M_torch, "from_pretrained", return_value=tiny_model
    ):
        tfm_fn = tsf_models.get_timesfm_forecast_fn(device="cpu")
    forecasters = object.__new__(agent.TimeSeriesForecasters)
    forecasters.model_names = ("timesfm",)
    forecasters.forecasters = {"timesfm": tfm_fn}
    return forecasters, tfm_fn


def _synthetic_series(length: int = 96, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 6 * np.pi, length)
    return (np.sin(t) + 10.0 + 0.1 * rng.normal(size=length)).tolist()


def _assert_valid_forecast(forecast: dict, pred_length: int) -> None:
    for key in agent.FORECAST_FEATURES:
        arr = np.asarray(forecast[key], dtype=float)
        assert arr.shape == (pred_length,)
        assert np.isfinite(arr).all(), f"Non-finite values in {key}: {arr}"


@pytest.mark.parametrize(
    "name,series",
    [
        ("clean_96", _synthetic_series(96)),
        (
            "internal_nans_96",
            _synthetic_series(96)[:20] + [np.nan] * 10 + _synthetic_series(96)[30:],
        ),
        ("trailing_nans_96", _synthetic_series(96)[:86] + [np.nan] * 10),
        ("leading_15_nans_96", [np.nan] * 15 + _synthetic_series(96)[15:]),
        ("leading_40_nans_96", [np.nan] * 40 + _synthetic_series(96)[40:]),
        ("leading_1_nan_len33", [np.nan] + _synthetic_series(32)),
        ("single_valid_in_nans_64", [np.nan] * 50 + [42.0] + [np.nan] * 13),
        ("cv_slice_leading_nans", ([np.nan] * 10 + _synthetic_series(80))[:-25]),
        ("all_nans_64", [np.nan] * 64),
    ],
)
def test_timesfm_handles_missing_values_without_nans(name: str, series: list[float]):
    forecasters, _ = _make_forecaster(seed=0)
    pred_length = 24
    preds = forecasters.get_forecasts(series, pred_length=pred_length)
    _assert_valid_forecast(preds["timesfm"], pred_length)


def test_timesfm_empty_series_raises_value_error():
    forecasters, _ = _make_forecaster(seed=0)
    with pytest.raises(ValueError, match="must not be empty"):
        forecasters.get_forecasts([], pred_length=24)


def test_timesfm_empty_batch_raises_value_error():
    _, tfm_fn = _make_forecaster(seed=0)
    with pytest.raises(ValueError, match="must not be empty"):
        tfm_fn([], [])


def test_timesfm_all_nans_warns_and_avoids_empty_array_deprecation(caplog):
    forecasters, _ = _make_forecaster(seed=0)
    with caplog.at_level(logging.WARNING, logger="tsf_models"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            preds = forecasters.get_forecasts([np.nan] * 64, pred_length=24)
    _assert_valid_forecast(preds["timesfm"], 24)
    assert any("only NaN values" in record.message for record in caplog.records)
    ambiguous_warnings = [
        w for w in caught if "truth value of an empty array" in str(w.message)
    ]
    assert ambiguous_warnings == []


def test_timesfm_mixed_length_batch_preserves_order_and_is_finite():
    _, tfm_fn = _make_forecaster(seed=0)
    clean_96 = _synthetic_series(96)
    short_40 = clean_96[:40]
    leading_nan_96 = [np.nan] * 40 + clean_96[40:]
    pred_lengths = [12, 24, 16]

    batch_outputs = tfm_fn([short_40, clean_96, leading_nan_96], pred_lengths)
    assert len(batch_outputs) == 3
    for out, pred_len in zip(batch_outputs, pred_lengths):
        _assert_valid_forecast(out, pred_len)

    # Confirm order and values match individual calls.
    for series, pred_len, batch_out in zip(
        [short_40, clean_96, leading_nan_96], pred_lengths, batch_outputs
    ):
        single_out = tfm_fn([series], [pred_len])[0]
        np.testing.assert_allclose(batch_out["median"], single_out["median"], atol=1e-5)


def test_timesfm_preserves_caller_input():
    _, tfm_fn = _make_forecaster(seed=0)
    series = _synthetic_series(96)
    series[20] = np.nan
    original = series.copy()
    _ = tfm_fn([series], [12])
    assert np.isnan(series[20])
    np.testing.assert_equal(np.asarray(series), np.asarray(original))
