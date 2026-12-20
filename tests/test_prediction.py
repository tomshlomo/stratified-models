"""Prediction rejects arithmetic failure rather than returning invalid outputs."""

from collections.abc import Generator

import numpy as np
import pytest

from stratified_models import (
    L2,
    BinaryLogisticSpec,
    DataValidationError,
    FeatureBatch,
    FittedBinaryClassifier,
    FittedRegressor,
    FittedTransformChain,
    Pipeline,
    RegressionSpec,
    ReplayError,
    SchemaError,
    Standardize,
    compose,
    source_from_data,
)


def test_finite_regression_inputs_with_overflow_raise_explicitly() -> None:
    predictor = FittedRegressor(
        pipeline=Pipeline(
            preprocessing=compose(), model=RegressionSpec(features=("x",))
        ),
        transformers=FittedTransformChain(),
        coefficients=np.array([[1e308]]),
        weights={},
    )
    with pytest.raises(DataValidationError, match="prediction arithmetic"):
        predictor.predict({"x": np.array([2.0])})


def test_logistic_cancellation_does_not_silently_produce_nan_probabilities() -> None:
    predictor = FittedBinaryClassifier(
        pipeline=Pipeline(
            preprocessing=compose(), model=BinaryLogisticSpec(features=("a", "b"))
        ),
        transformers=FittedTransformChain(),
        coefficients=np.array([[1e308, -1e308]]),
        weights={},
    )
    with pytest.raises(DataValidationError, match="prediction arithmetic"):
        predictor.predict_proba({"a": np.array([2.0]), "b": np.array([2.0])})


def test_empty_classification_labels_keep_their_integer_type() -> None:
    predictor = FittedBinaryClassifier(
        pipeline=Pipeline(
            preprocessing=compose(), model=BinaryLogisticSpec(features=("x",))
        ),
        transformers=FittedTransformChain(),
        coefficients=np.array([[1.0]]),
        weights={},
    )
    assert predictor.predict({"x": np.empty(0)}).dtype == np.dtype(np.int64)
    assert predictor.predict_proba({"x": np.empty(0)}).shape == (0, 2)


def test_prediction_source_must_honor_its_declared_column_schema() -> None:
    class BadSource:
        snapshot_id = "unchanged"
        n_rows = 1
        column_names = ("x",)

        def batches(self) -> Generator[FeatureBatch]:
            yield FeatureBatch(
                columns={"x": np.ones(1), "unexpected": np.ones(1)},
                row_ids=np.array([0]),
            )

    predictor = FittedRegressor(
        pipeline=Pipeline(
            preprocessing=compose(), model=RegressionSpec(features=("x",))
        ),
        transformers=FittedTransformChain(),
        coefficients=np.ones((1, 1)),
        weights={},
    )
    with (
        predictor.predict_batches(BadSource()) as stream,
        pytest.raises(SchemaError, match="schema"),
    ):
        next(stream)


@pytest.mark.parametrize("with_standardization", [False, True])
def test_empty_predictions_still_require_the_fitted_input_schema(
    with_standardization: bool,
) -> None:
    training = source_from_data({"x": [0.0, 1.0]}, [0.0, 1.0])
    transforms = (
        compose(Standardize(columns=("x",))) if with_standardization else compose()
    )
    predictor = FittedRegressor(
        pipeline=Pipeline(
            preprocessing=transforms, model=RegressionSpec(features=("x",))
        ),
        transformers=transforms.fit(training),
        coefficients=np.ones((1, 1)),
        weights={},
    )
    with pytest.raises(SchemaError, match="missing"):
        predictor.predict({"wrong": np.empty(0)})
    assert predictor.predict({"x": np.empty(0)}).shape == (0,)


def test_prediction_counts_cannot_be_changed_to_hide_a_short_replay() -> None:
    class Source:
        snapshot_id = "stable"
        n_rows = 2
        column_names = ("x",)

        def batches(self) -> Generator[FeatureBatch]:
            yield FeatureBatch(columns={"x": [1.0]}, row_ids=[0])
            self.n_rows = 1

    predictor = FittedRegressor(
        pipeline=Pipeline(
            preprocessing=compose(), model=RegressionSpec(features=("x",))
        ),
        transformers=FittedTransformChain(),
        coefficients=np.ones((1, 1)),
        weights={},
    )
    with predictor.predict_batches(Source()) as stream, pytest.raises(ReplayError):
        list(stream)


def test_fitted_predictor_weights_must_be_real() -> None:
    recipe = Pipeline(
        preprocessing=compose(),
        model=RegressionSpec(
            features=("x",), penalties=(L2(name="ridge", weight=1, features=("x",)),)
        ),
    )
    with pytest.raises(DataValidationError, match="real scalars"):
        FittedRegressor(
            pipeline=recipe,
            transformers=FittedTransformChain(),
            coefficients=np.ones((1, 1)),
            weights={"ridge": np.complex128(1 + 2j)},
        )
