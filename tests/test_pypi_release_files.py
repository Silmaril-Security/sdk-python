import hashlib
import runpy
from pathlib import Path

import pytest

TOOLS = runpy.run_path(str(Path(__file__).parents[1] / "scripts/pypi_release_files.py"))


def test_missing_files_use_only_matching_qualified_distributions(tmp_path):
    names = TOOLS["expected_names"]("1.0.11")
    for name in names:
        (tmp_path / name).write_bytes(name.encode())

    wheel = {"digests": {"sha256": hashlib.sha256(names[0].encode()).hexdigest()}}
    missing_files = TOOLS["missing_files"]
    assert missing_files("1.0.11", tmp_path, {}) == [tmp_path / name for name in names]
    assert missing_files("1.0.11", tmp_path, {names[0]: wheel}) == [tmp_path / names[1]]

    sdist = {"digests": {"sha256": hashlib.sha256(names[1].encode()).hexdigest()}}
    assert missing_files("1.0.11", tmp_path, {names[0]: wheel, names[1]: sdist}) == []

    for conflicting in (sdist, {**wheel, "yanked": True}):
        with pytest.raises(ValueError, match="differs from the qualified build"):
            missing_files("1.0.11", tmp_path, {names[0]: conflicting})
