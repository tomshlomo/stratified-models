"""Review-export configuration fails before launching work on invalid inputs."""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

import pytest

from scripts.check_notebooks import _bundle_assets, check_notebooks


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_notebook_export_requires_finite_positive_time_budget(
    timeout: float, tmp_path: Path
) -> None:
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="positive and finite"):
        check_notebooks((), output_dir=output, timeout=timeout, check_only=False)
    assert not output.exists()


def test_notebook_export_rejects_colliding_filenames_before_overwriting(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="unique"):
        check_notebooks(
            (tmp_path / "first" / "demo.py", tmp_path / "second" / "demo.py"),
            output_dir=tmp_path / "output",
            timeout=10.0,
            check_only=False,
        )


@pytest.mark.parametrize("recognized_prefix", [True, False])
def test_bundler_rewrites_matching_frontend_or_reports_incompatible_format(
    recognized_prefix: bool,
    tmp_path: Path,
) -> None:
    pytest.importorskip("marimo")
    prefix = (
        f"https://cdn.jsdelivr.net/npm/@marimo-team/frontend@{version('marimo')}/dist/"
    )
    notebook = Path("demo.py")
    exported = tmp_path / "demo.html"
    exported.write_text(
        f'<script src="{prefix if recognized_prefix else "https://changed.invalid/"}assets/main.js"></script>',
        encoding="utf-8",
    )
    if not recognized_prefix:
        with pytest.raises(RuntimeError, match="Review the exporter format"):
            _bundle_assets(tmp_path, (notebook,))
    else:
        _bundle_assets(tmp_path, (notebook,))
        assert 'src="_marimo/assets/main.js"' in exported.read_text(encoding="utf-8")
        assert (tmp_path / "_marimo" / "assets").is_dir()
