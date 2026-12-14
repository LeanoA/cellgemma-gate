"""Tests for reproducible public asset fetcher targeting sandbox_data/."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.fetch_public_assets import PUBLIC_ASSET_PATHS, fetch_public_assets


def test_fetch_public_assets_writes_manifest_and_blocks_traversal(tmp_path: Path) -> None:
    sandbox = tmp_path / "sandbox_data"
    sandbox.mkdir()

    def fake_downloader(repo_id: str, rel_path: str, dest: Path, revision: str) -> None:
        assert repo_id == "google/cellgemma-e4b"
        assert revision == "main"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(f"stub:{rel_path}", encoding="utf-8")

    manifest = fetch_public_assets(
        sandbox_root=sandbox,
        downloader=fake_downloader,
        revision="main",
    )

    assert manifest["repo_id"] == "google/cellgemma-e4b"
    assert set(manifest["assets"].keys()) == set(PUBLIC_ASSET_PATHS)
    for rel_path in PUBLIC_ASSET_PATHS:
        target = sandbox / rel_path
        assert target.exists()
        assert manifest["assets"][rel_path]["bytes"] == target.stat().st_size
        assert len(manifest["assets"][rel_path]["sha256"]) == 64

    manifest_file = sandbox / "manifest.json"
    assert manifest_file.exists()
    assert (
        json.loads(manifest_file.read_text(encoding="utf-8"))["repo_id"] == "google/cellgemma-e4b"
    )

    with pytest.raises(ValueError, match="outside configured sandbox_data"):
        fetch_public_assets(
            sandbox_root=sandbox,
            asset_paths=("../escape.json",),
            downloader=fake_downloader,
        )
