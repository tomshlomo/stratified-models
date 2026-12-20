"""Paper-data integrity and feature-engineering contracts; no external network required."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path
from urllib.request import Request

import numpy as np
import pandas as pd
import pytest

from examples._paper_data import (
    HOUSE_FEATURES,
    HOUSE_LATITUDE,
    HOUSE_LONGITUDE,
    DataArtifact,
    DataIntegrityError,
    PaperDataset,
    PaperModel,
    binary_metrics,
    extract_verified,
    fetch_artifact,
    house_price_recipe,
    inclusive_bin_width,
    mean_penalty_weight,
    mesothelioma_recipe,
    prepare_house_prices,
    prepare_mesothelioma,
    regression_metrics,
    synthetic_house_prices,
    synthetic_mesothelioma,
)
from stratified_models.data import source_from_data


@pytest.fixture
def artifact() -> DataArtifact:
    return DataArtifact(
        name="fixture",
        url="https://example.invalid/data.zip",
        member="data.csv",
        sha256=hashlib.sha256(b"x,y\n1,2\n").hexdigest(),
        citation_url="https://example.invalid/source",
        license_name="test fixture",
        license_url="https://example.invalid/license",
    )


def archive_bytes(content: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("data.csv", content)
    return buffer.getvalue()


@pytest.fixture
def mesothelioma_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [19.0, 85.0],
            "gender": [1, 0],
            "city": [0, 1],
            "keep side": [0, 1],
            "type of MM": [0, 1],
            "habit of cigarette": [0, 1],
            "diagnosis method": [1, 2],
            "class of diagnosis": [1, 2],
            "glucose": [90, 110],
        }
    )


def test_download_requires_explicit_opt_in_and_checks_existing_cache(
    artifact: DataArtifact,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_network(*_args: object, **_kwargs: object) -> None:
        pytest.fail("network access occurred without explicit opt-in")

    monkeypatch.setattr(
        "examples._paper_data.urllib.request.urlopen", unexpected_network
    )
    with pytest.raises(FileNotFoundError, match="explicit data download"):
        fetch_artifact(artifact, cache_dir=tmp_path, allow_download=False)
    cached = tmp_path / artifact.member
    cached.write_bytes(b"x,y\n1,2\n")
    assert (
        fetch_artifact(artifact, cache_dir=tmp_path, allow_download=False)
        == cached.read_bytes()
    )
    cached.write_bytes(b"changed")
    with pytest.raises(DataIntegrityError, match="checksum mismatch"):
        fetch_artifact(artifact, cache_dir=tmp_path, allow_download=False)


def test_only_verified_member_is_cached_after_opt_in(
    artifact: DataArtifact,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = b"x,y\n1,2\n"
    requests: list[str] = []

    def download(request: Request, *, timeout: int) -> io.BytesIO:
        requests.append(request.full_url)
        assert timeout > 0
        return io.BytesIO(archive_bytes(content))

    monkeypatch.setattr("examples._paper_data.urllib.request.urlopen", download)
    result = fetch_artifact(artifact, cache_dir=tmp_path / "cache", allow_download=True)
    assert result == content
    assert requests == [artifact.url]
    assert list((tmp_path / "cache").iterdir()) == [
        tmp_path / "cache" / artifact.member
    ]


def test_changed_archive_contents_are_rejected(artifact: DataArtifact) -> None:
    with pytest.raises(DataIntegrityError, match="checksum mismatch"):
        extract_verified(archive_bytes(b"unreviewed replacement"), artifact)


def test_mesothelioma_removes_outcome_leak_and_preserves_declared_categories(
    mesothelioma_rows: pd.DataFrame,
) -> None:
    raw = mesothelioma_rows
    original = raw.copy(deep=True)
    prepared = prepare_mesothelioma(raw, sha256="fixture")
    assert prepared.frame["sex"].tolist() == ["Male", "Female"]
    np.testing.assert_array_equal(prepared.y, [0, 1])
    assert "diagnosis method" not in prepared.frame.columns
    assert "class of diagnosis" not in prepared.frame.columns
    assert "age" not in prepared.features
    assert "sex" not in prepared.features
    assert "target" not in prepared.features
    assert "city_8" in prepared.features
    assert prepared.frame["city_8"].eq(0).all()
    pd.testing.assert_frame_equal(raw, original)
    with pytest.raises(DataIntegrityError, match="category"):
        prepare_mesothelioma(raw.assign(city=99), sha256="fixture")


@pytest.mark.parametrize("invalid", [np.nan, np.inf, "unknown"])
def test_mesothelioma_rejects_invalid_covariates_at_ingestion(
    mesothelioma_rows: pd.DataFrame, invalid: object
) -> None:
    with pytest.raises(DataIntegrityError, match="snapshot contains"):
        prepare_mesothelioma(
            mesothelioma_rows.assign(glucose=invalid), sha256="fixture"
        )


def test_mesothelioma_rejects_schema_collisions_after_trimming(
    mesothelioma_rows: pd.DataFrame,
) -> None:
    raw = mesothelioma_rows.assign(**{" glucose ": [90, 110]})
    with pytest.raises(DataIntegrityError, match="unique"):
        prepare_mesothelioma(raw, sha256="fixture")


def test_paper_snapshot_is_detached_from_constructor_and_analysis_mutation() -> None:
    original = synthetic_house_prices(n_rows=8)
    source = original.frame
    snapshot = PaperDataset(
        name=original.name,
        frame=source,
        features=original.features,
        provenance=original.provenance,
    )
    expected = source.copy(deep=True)
    source.loc[:, "target"] = 0.0
    analysis = snapshot.frame
    analysis.loc[:, "target"] = 100.0
    covariates = snapshot.x
    covariates.loc[:, "sqft_living"] = 0.0
    targets = snapshot.y
    targets[:] = -1
    pd.testing.assert_frame_equal(snapshot.frame, expected)
    pd.testing.assert_frame_equal(snapshot.x, expected.drop(columns="target"))
    np.testing.assert_array_equal(snapshot.y, expected["target"].to_numpy())


def test_house_target_filter_and_covariates_match_declared_experiment() -> None:
    raw = pd.DataFrame({feature: [1.0, 2.0, 3.0] for feature in HOUSE_FEATURES})
    raw["lat"] = [47.3, 47.6, 47.4]
    raw["long"] = [-122.4, -121.8, -121.5]
    raw["price"] = [100_000.0, 400_000.0, 200_000.0]
    raw["date"] = ["unused metadata"] * 3
    original = raw.copy(deep=True)
    prepared = prepare_house_prices(raw, sha256="fixture")
    assert prepared.features == HOUSE_FEATURES
    assert prepared.provenance.n_raw == 3
    assert prepared.provenance.n_used == 2
    np.testing.assert_allclose(prepared.y, np.log([100_000.0, 400_000.0]))
    assert "price" not in prepared.frame.columns
    assert "target" not in prepared.x.columns
    pd.testing.assert_frame_equal(raw, original)
    with pytest.raises(DataIntegrityError, match="strictly positive"):
        prepare_house_prices(raw.assign(price=0), sha256="fixture")


@pytest.mark.parametrize("longitude", [np.nan, np.inf, "unknown"])
def test_house_selection_does_not_silently_discard_malformed_longitude(
    longitude: object,
) -> None:
    raw = pd.DataFrame({feature: [1.0, 2.0] for feature in HOUSE_FEATURES})
    raw["lat"] = [47.3, 47.6]
    raw["long"] = [-122.4, longitude]
    raw["price"] = [100_000.0, 400_000.0]
    with pytest.raises(DataIntegrityError, match="snapshot contains"):
        prepare_house_prices(raw, sha256="fixture")


@pytest.mark.parametrize(
    "member", ["../data.csv", "/tmp/data.csv", "..\\data.csv", "C:data.csv", ".."]
)
def test_artifact_member_cannot_escape_cache_directory(member: str) -> None:
    with pytest.raises(ValueError, match="single cache filename"):
        DataArtifact(
            name="invalid",
            url="https://example.invalid/data.zip",
            member=member,
            sha256="0" * 64,
            citation_url="https://example.invalid/source",
            license_name="fixture",
            license_url="https://example.invalid/license",
        )


@pytest.mark.parametrize("kind", ["not_zip", "missing", "duplicate"])
def test_archive_requires_one_unambiguous_reviewed_member(
    artifact: DataArtifact, kind: str
) -> None:
    if kind == "not_zip":
        archive = b"not a zip file"
    else:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as zipped:
            if kind == "missing":
                zipped.writestr("other.csv", b"x,y\n1,2\n")
            else:
                zipped.writestr("data.csv", b"x,y\n1,2\n")
                with pytest.warns(UserWarning, match="Duplicate"):
                    zipped.writestr("data.csv", b"x,y\n1,2\n")
        archive = buffer.getvalue()
    with pytest.raises(DataIntegrityError, match="archive"):
        extract_verified(archive, artifact)


def test_compressed_member_and_existing_cache_share_size_limit(
    artifact: DataArtifact, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("examples._paper_data.MAX_ARCHIVE_BYTES", 1024)
    oversized = b"x" * 2048
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        zipped.writestr("data.csv", oversized)
    with pytest.raises(DataIntegrityError, match="data size limit"):
        extract_verified(buffer.getvalue(), artifact)
    (tmp_path / artifact.member).write_bytes(oversized)
    with pytest.raises(DataIntegrityError, match="data size limit"):
        fetch_artifact(artifact, cache_dir=tmp_path, allow_download=False)


@pytest.mark.parametrize("loss_multiplier", [1.0, 0.5])
def test_mean_conversion_preserves_complete_objective(loss_multiplier: float) -> None:
    residual = np.array([-2.0, 1.0, 3.0, -1.0])
    coefficients = np.array([0.3, -0.7])
    original_weight = 4.2
    old_loss = float(np.sum(residual**2))
    penalty = float(0.5 * np.sum(coefficients**2))
    converted = mean_penalty_weight(
        original_weight, n_train=len(residual), loss_multiplier=loss_multiplier
    )
    new_objective = loss_multiplier * old_loss / len(residual) + converted * penalty
    expected = loss_multiplier * (old_loss + original_weight * penalty) / len(residual)
    assert new_objective == pytest.approx(expected)


def test_unhalved_local_penalty_requires_its_own_factor_conversion() -> None:
    n_train = 11
    residual_sum = 7.3
    squared_norm = 2.7
    graph_energy = 1.9
    local_weight, graph_weight = 0.6, 3.2
    original = (
        residual_sum + local_weight * squared_norm + graph_weight * graph_energy / 2
    )
    converted_local = mean_penalty_weight(
        2 * local_weight, n_train=n_train, loss_multiplier=0.5
    )
    converted_graph = mean_penalty_weight(
        graph_weight, n_train=n_train, loss_multiplier=0.5
    )
    converted = (
        residual_sum / (2 * n_train)
        + converted_local * squared_norm / 2
        + converted_graph * graph_energy / 2
    )
    assert converted_local == pytest.approx(local_weight / n_train)
    assert converted_graph == pytest.approx(graph_weight / (2 * n_train))
    assert converted == pytest.approx(original / (2 * n_train))


def test_offline_adaptations_are_replayable_and_explicitly_labeled() -> None:
    for factory in (synthetic_mesothelioma, synthetic_house_prices):
        first = factory(seed=123, n_rows=40)
        second = factory(seed=123, n_rows=40)
        assert first.provenance.kind == "synthetic_adaptation"
        assert "adaptation" in first.name
        pd.testing.assert_frame_equal(first.frame, second.frame)
        assert np.isfinite(first.y).all()


def test_metrics_use_stable_logistic_loss_and_log_price_rmse() -> None:
    target = np.array([0.0, 1.0])
    scores = np.array([-1_000.0, 1_000.0])
    metrics = binary_metrics(target, scores)
    assert metrics["anll"] == pytest.approx(0.0)
    assert metrics["error"] == 0.0
    regression = regression_metrics(np.array([10.0, 12.0]), np.array([11.0, 11.0]))
    assert regression == {"rmse": 1.0, "r2": 0.0}


@pytest.mark.parametrize("domain", [HOUSE_LATITUDE, HOUSE_LONGITUDE])
@pytest.mark.parametrize("n_bins", [3, 50, 256])
def test_fixed_geographic_grid_includes_both_reviewed_extrema(
    domain: tuple[float, float],
    n_bins: int,
) -> None:
    width = inclusive_bin_width(domain, n_bins=n_bins)
    assert domain[0] + width * n_bins > domain[1]
    encoded = np.floor((np.asarray(domain) - domain[0]) / width).astype(int)
    np.testing.assert_array_equal(encoded, [0, n_bins - 1])


@pytest.mark.parametrize("model_name", ["Common", "Separate", "Stratified"])
@pytest.mark.parametrize("penalize_intercept", [True, False])
def test_classification_recipe_preserves_paper_masks_and_global_mean_scaling(
    model_name: PaperModel, penalize_intercept: bool
) -> None:
    recipe = mesothelioma_recipe(
        model_name,
        features=("glucose",),
        age_nodes=(19, 20),
        n_train=100,
        multiplier=2.0,
        graph_scale=0.5,
        penalize_intercept=penalize_intercept,
    )
    local, *graphs = recipe.model.penalties
    assert local.features == (
        ("glucose", "intercept") if penalize_intercept else ("glucose",)
    )
    assert local.weight == pytest.approx(
        {"Common": 0.004, "Separate": 12.9, "Stratified": 0.52}[model_name] * 2 / 100
    )
    assert len(recipe.model.axes) == (0 if model_name == "Common" else 2)
    if model_name == "Stratified":
        assert {graph.name: graph.weight for graph in graphs} == {
            "sex_graph": 0.1,
            "age_graph": 5.0,
        }
        assert all(graph.features == ("glucose", "intercept") for graph in graphs)
    else:
        assert not graphs


def test_spatial_recipe_uses_reviewed_domain_and_its_own_loss_conversion() -> None:
    recipe = house_price_recipe(
        "Stratified",
        features=("sqft_living",),
        grid_size=50,
        n_train=100,
        multiplier=2.0,
        graph_scale=0.5,
    )
    penalties = {penalty.name: penalty for penalty in recipe.model.penalties}
    assert penalties["local_l2"].weight == pytest.approx(0.00001)
    assert penalties["local_l2"].features == ("sqft_living",)
    for name in ("latitude_graph", "longitude_graph"):
        assert penalties[name].weight == pytest.approx(0.0925)
        assert penalties[name].features == ("sqft_living", "intercept")
    source = source_from_data(
        {
            "sqft_living": np.array([100.0, 300.0]),
            "lat": np.array(HOUSE_LATITUDE),
            "long": np.array(HOUSE_LONGITUDE),
        },
        np.array([1.0, 2.0]),
    )
    transformed = recipe.preprocessing.fit(source).transform(next(source.batches()))
    for axis in ("latitude_bin", "longitude_bin"):
        np.testing.assert_array_equal(transformed.columns[axis], [0, 49])
    np.testing.assert_array_equal(transformed.columns["intercept"], [1, 1])
    np.testing.assert_allclose(transformed.columns["sqft_living"], [-1, 1])
