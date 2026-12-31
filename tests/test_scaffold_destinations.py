"""Exercise the scaffold CLI from outside the source checkout."""
import subprocess
import sys

import pytest


@pytest.mark.parametrize("destination", [None, "examples/my study"])
def test_scaffold_seeds_the_requested_directory(tmp_path, destination):
    args = [sys.executable, "-m", "kognita.cli", "scaffold", "--template", "governed-agent"]
    if destination is not None:
        args.extend(["--dest", destination])
    subprocess.run(args, cwd=tmp_path, check=True)

    root = tmp_path / (destination or "governed-agent")
    assert (root / "app.py").is_file()
    assert (root / "kognita.db").stat().st_size > 0
    assert list(tmp_path.rglob("kognita.db")) == [root / "kognita.db"]
