"""Solver cache ownership, bounds, and key isolation."""

import numpy as np
import pytest

from stratified_models.solvers.cache import SolverCache
from stratified_models.solvers.types import (
    ADMM,
    ADMMContinuation,
    ConjugateGradient,
    Newton,
    QuadraticSolver,
    QuadraticStatistics,
)


def test_cache_enforces_lru_budget_and_dependency_keys() -> None:
    cache = SolverCache(max_bytes=32)
    first = np.array([1.0, 2.0])
    assert cache.put(("design-a", 1.0), first)
    assert cache.put(("design-b", 1.0), first)
    assert cache.get(("design-a", 2.0)) is None
    np.testing.assert_array_equal(cache.get(("design-a", 1.0)), first)
    assert cache.put(("design-c", 1.0), first)
    assert cache.get(("design-b", 1.0)) is None
    snapshot = cache.snapshot()
    assert snapshot.bytes_used == 32
    assert snapshot.evictions == 1
    assert snapshot.hits == 1


def test_cache_owns_arrays_and_skips_oversize_payloads() -> None:
    cache = SolverCache(max_bytes=16)
    original = np.array([1.0, 2.0])
    assert cache.put("factor", original)
    original[0] = 100.0
    stored = cache.get("factor")
    assert isinstance(stored, np.ndarray)
    assert stored[0] == 1.0
    assert not stored.flags.writeable
    assert not cache.put("too-large", np.zeros(3))
    assert cache.snapshot().bytes_used == 16


def test_cache_owns_nested_factor_payloads() -> None:
    cache = SolverCache(max_bytes=64)
    matrix = np.array([[2.0]])
    payload = ["cholesky", [matrix, True]]
    assert cache.put("factor", payload)
    matrix[0, 0] = 100.0
    payload.clear()
    stored = cache.get("factor")
    assert isinstance(stored, tuple)
    assert stored[0] == "cholesky"
    assert isinstance(stored[1], tuple)
    factor = stored[1][0]
    assert isinstance(factor, np.ndarray)
    np.testing.assert_array_equal(factor, [[2.0]])
    with pytest.raises(ValueError, match="WRITEABLE"):
        factor.setflags(write=True)


@pytest.mark.parametrize("payload", [{"values": [1]}, np.array([{}], dtype=object)])
def test_cache_rejects_mutable_payloads_even_with_explicit_size(
    payload: object,
) -> None:
    cache = SolverCache(max_bytes=64)
    with pytest.raises(TypeError, match="payload|object"):
        cache.put("invalid", payload, nbytes=16)
    assert cache.snapshot().entries == 0


def test_explicit_size_cannot_underreport_array_storage() -> None:
    cache = SolverCache(max_bytes=16)
    with pytest.raises(ValueError, match="smaller"):
        cache.put("too-large", np.zeros(3), nbytes=8)
    assert cache.snapshot().bytes_used == 0


def test_quadratic_statistics_owns_validated_arrays() -> None:
    xtx = np.ones((1, 1, 1))
    statistics = QuadraticStatistics(xtx=xtx, xty=np.ones((1, 1)), yty=1.0)
    xtx[0, 0, 0] = 2.0
    assert statistics.xtx[0, 0, 0] == 1.0
    assert not statistics.xtx.flags.writeable
    with pytest.raises(ValueError, match="xty"):
        QuadraticStatistics(xtx=xtx, xty=np.ones((2, 1)), yty=1.0)


@pytest.mark.parametrize(
    "values",
    [np.array([[[1.0 + 2.0j]]]), np.array([[[1.0 + 2.0j]]], dtype=object)],
)
def test_statistics_reject_complex_values_instead_of_discarding_them(
    values: np.ndarray,
) -> None:
    with pytest.raises(ValueError, match="real|complex"):
        QuadraticStatistics(xtx=values, xty=np.ones((1, 1)), yty=1.0)


def test_quadratic_solver_rejects_a_nonlinear_solver_configuration() -> None:
    with pytest.raises(ValueError, match="DirectSolve|ConjugateGradient"):
        QuadraticSolver(linear_solver=Newton())


@pytest.mark.parametrize("shape", [(3,), (2, 1, 1), (3, 0, 1)])
def test_admm_continuation_rejects_invalid_rank_or_block_count(
    shape: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match="shape|block"):
        ADMMContinuation(
            fingerprint="snapshot",
            x=np.zeros(shape),
            u=np.zeros(shape),
            z=np.zeros(shape[1:]),
            rho=np.ones(shape[0]),
        )


@pytest.mark.parametrize(
    "kwargs", [{"rho": 0.0}, {"atol": float("nan")}, {"max_passes": -1}]
)
def test_admm_rejects_invalid_configuration(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        ADMM(**kwargs)


@pytest.mark.parametrize("value", [np.complex128(1 + 2j), np.array([1.0])])
@pytest.mark.parametrize(
    "configuration,field",
    [
        (ADMM, "rho"),
        (ADMM, "atol"),
        (ADMM, "rtol"),
        (ConjugateGradient, "tol"),
        (Newton, "atol"),
        (Newton, "rtol"),
    ],
)
def test_solver_scalars_reject_complex_and_nonscalar_values(
    configuration: type[ADMM] | type[ConjugateGradient] | type[Newton],
    field: str,
    value: float,
) -> None:
    with pytest.raises(ValueError, match="scalar|complex"):
        configuration(**{field: value})


@pytest.mark.parametrize("value", [np.complex128(1 + 2j), np.array([1.0])])
def test_statistics_yty_requires_a_real_scalar(value: float) -> None:
    with pytest.raises(ValueError, match="scalar|complex"):
        QuadraticStatistics(xtx=np.ones((1, 1, 1)), xty=np.ones((1, 1)), yty=value)


def test_configurations_and_statistics_own_numpy_scalar_inputs() -> None:
    value = np.array(0.25)
    admm = ADMM(rho=value, atol=value, rtol=value)
    cg = ConjugateGradient(tol=value)
    newton = Newton(atol=value, rtol=value)
    statistics = QuadraticStatistics(
        xtx=np.ones((1, 1, 1)), xty=np.ones((1, 1)), yty=value
    )
    value[...] = 2.0
    assert (
        admm.rho,
        admm.atol,
        admm.rtol,
        cg.tol,
        newton.atol,
        newton.rtol,
        statistics.yty,
    ) == (0.25,) * 7
