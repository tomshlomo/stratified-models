"""Observable contracts of the optional notebooks' reusable components."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pytest
from numpy.typing import ArrayLike

pytest.importorskip("pandas")

from examples._support import (
    OffsetFeature,
    calibration_bins,
    classification_metrics,
    decode_offset,
    encode_offset,
    regression_metrics,
)
from stratified_models.data import FeatureBatch, TrainingBatch


def test_offset_component_preserves_owned_inputs_targets_and_row_order() -> None:
    batch = TrainingBatch(
        columns={"x": np.array([1.0, 3.0]), "group": np.array([0, 1])},
        targets=np.array([0.0, 1.0]),
        row_ids=np.array([8, 5]),
    )
    component = OffsetFeature(column="x", offset=0.25)
    transformed = component.transform(batch)
    np.testing.assert_array_equal(transformed.columns["x"], [1.25, 3.25])
    np.testing.assert_array_equal(batch.columns["x"], [1.0, 3.0])
    np.testing.assert_array_equal(transformed.columns["group"], batch.columns["group"])
    np.testing.assert_array_equal(transformed.targets, batch.targets)
    np.testing.assert_array_equal(transformed.row_ids, batch.row_ids)
    with pytest.raises(ValueError, match="Missing offset column"):
        component.transform(
            FeatureBatch(columns={"other": np.array([1.0])}, row_ids=np.array([0]))
        )


def test_offset_codec_roundtrip_preserves_component_identity() -> None:
    component = OffsetFeature(column="x", offset=-0.75)
    restored = decode_offset(encode_offset(component))
    assert restored == component
    assert restored.fingerprint == component.fingerprint
    assert decode_offset({"column": "x", "offset": 2}).offset == 2.0


@pytest.mark.parametrize(
    "state",
    (
        {"column": "x"},
        {"column": "x", "offset": 0.0, "unknown": 1},
        {"column": "x", "offset": True},
        {"column": "", "offset": 0.0},
        {"column": "x", "offset": np.inf},
        {"column": "x", "offset": "0.0"},
    ),
)
def test_offset_codec_rejects_invalid_serialized_state(
    state: Mapping[str, object],
) -> None:
    with pytest.raises(ValueError):
        decode_offset(state)


def test_calibration_includes_probability_extrema_and_omits_empty_bins() -> None:
    table = calibration_bins([0, 1, 0, 1], [0.0, 0.25, 0.25, 1.0], bins=4)
    np.testing.assert_array_equal(table["count"], [1, 2, 1])
    np.testing.assert_allclose(table["mean probability"], [0.0, 0.25, 1.0])
    np.testing.assert_allclose(table["observed fraction"], [0.0, 0.5, 1.0])


@pytest.mark.parametrize(
    ("target", "prediction"),
    (([0, 1], [[0], [1]]), ([], []), ([0, 1], [0]), ([0, np.nan], [0, 1])),
)
def test_regression_metrics_reject_broadcasting_empty_and_nonfinite_data(
    target: ArrayLike, prediction: ArrayLike
) -> None:
    with pytest.raises(ValueError, match="Metrics require"):
        regression_metrics(target, prediction)


@pytest.mark.parametrize(
    ("target", "probability"),
    (
        ([0, 1], [-0.1, 0.9]),
        ([0, 1], [0.2, 1.1]),
        ([0, 1], [[0.5, 0.6], [0.2, 0.8]]),
        ([0, 1], [[0.1], [0.9]]),
        ([0, 1], [0.2, np.nan]),
        ([-1, 1], [0.2, 0.9]),
    ),
)
def test_probability_scores_and_calibration_share_input_contract(
    target: ArrayLike, probability: ArrayLike
) -> None:
    with pytest.raises(ValueError):
        classification_metrics(target, probability)
    with pytest.raises(ValueError):
        calibration_bins(target, probability)


def test_probability_scores_accept_vector_or_two_column_predictions() -> None:
    probability = np.array([0.0, 0.8, 1.0])
    vector = classification_metrics([0, 1, 1], probability)
    matrix = classification_metrics(
        [0, 1, 1], np.column_stack((1 - probability, probability))
    )
    assert matrix == vector
    assert vector["Log loss"] == pytest.approx(-np.log(0.8) / 3, abs=1e-11)
    assert vector["Brier score"] == pytest.approx(0.04 / 3)
    with pytest.raises(ValueError, match="positive bin count"):
        calibration_bins([0], [0.5], bins=0)
