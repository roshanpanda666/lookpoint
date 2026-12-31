"""The saved calibration: numbers only, never pictures."""
import json
import os
from dataclasses import dataclass
from pathlib import Path

from .core.gaze import GazeModel


def path():
    base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share"
    return Path(base) / "lookpoint" / "calibration.json"


@dataclass(frozen=True)
class Saved:
    model: GazeModel
    camera: str  # name; its /dev number changes between starts
    monitor: str
    width: int
    height: int
    error_deg: float
    error_cm: float


def save(s):
    f = path()
    f.parent.mkdir(parents=True, exist_ok=True)
    new = f.with_suffix(".new")
    new.write_text(json.dumps({**vars(s), "model": s.model.to_json()}))
    new.chmod(0o600)
    new.replace(f)


def load():
    """None if there is no usable calibration."""
    try:
        d = json.loads(path().read_text())
        return Saved(**{**d, "model": GazeModel.from_json(d["model"])})
    except (OSError, ValueError, TypeError, KeyError):
        return None
