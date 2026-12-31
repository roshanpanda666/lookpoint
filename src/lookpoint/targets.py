"""The controls that snapping can choose from."""
import json
import subprocess
import threading
import time
from pathlib import Path

from .core.snap import Box

SYSTEM_PYTHON = "/usr/bin/python3"


def available():
    """Whether the system's Python has the accessibility bindings."""
    test = "import gi; gi.require_version('Atspi', '2.0'); from gi.repository import Atspi"
    try:
        return subprocess.run([SYSTEM_PYTHON, "-c", test], capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


class TargetFinder:
    """Boxes of the active window's controls, in pixels of one monitor."""
    MAX_AGE = 3.5  # seconds; older ones may not be there any more

    def __init__(self, monitor):
        self._m, self._boxes, self._at = monitor, [], 0.0
        self._process = subprocess.Popen([SYSTEM_PYTHON, str(Path(__file__).with_name("atspi_scan.py"))],
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        threading.Thread(target=self._read, daemon=True).start()

    def __call__(self):
        return self._boxes if time.monotonic() - self._at < self.MAX_AGE else []

    def _read(self):
        for line in self._process.stdout:
            self._boxes = on_monitor(json.loads(line), self._m)
            self._at = time.monotonic()

    def close(self):
        self._process.terminate()
        self._process.wait(5)


def on_monitor(raw, m):
    """Desktop boxes [x, y, width, height] to boxes on this monitor, cut at its edges."""
    boxes = []
    for x, y, w, h in raw:
        b = Box(max(0, x - m.x), max(0, y - m.y), min(m.width, x - m.x + w), min(m.height, y - m.y + h))
        if b.r > b.l and b.b > b.t:
            boxes.append(b)
    return boxes
