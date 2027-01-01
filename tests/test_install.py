"""The launcher for the application menu, installed into a folder of the test."""
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("name", ["lookpoint", "my $own & copy"])
def test_the_launcher_starts_the_window_of_this_copy(tmp_path, name):
    copy, data = tmp_path / name, tmp_path / "data"
    for part in ("scripts", "share"):
        shutil.copytree(ROOT / part, copy / part)
    program = copy / ".venv/bin/lookpoint"
    program.parent.mkdir(parents=True)
    program.write_text('#!/bin/sh\necho "started $1" > "$(dirname "$0")/started"\n')
    program.chmod(0o755)
    subprocess.run([copy / "scripts/install-desktop.sh"], env={**os.environ, "XDG_DATA_HOME": str(data)}, check=True)
    launcher = data / "applications/lookpoint.desktop"
    assert (data / "icons/hicolor/scalable/apps/lookpoint.svg").exists()
    if shutil.which("desktop-file-validate"):
        subprocess.run(["desktop-file-validate", launcher], check=True)
    if shutil.which("gio"):  # what the desktop does when the user clicks it
        subprocess.run(["gio", "launch", launcher], check=True)
        started, end = program.with_name("started"), time.monotonic() + 10
        while not (started.exists() and started.read_text()) and time.monotonic() < end:
            time.sleep(0.05)
        assert started.read_text() == "started gui\n"
