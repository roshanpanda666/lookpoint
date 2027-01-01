"""What Lookpoint keeps: the calibration and the settings of the control window. Never pictures."""
import json
import os
from dataclasses import dataclass
from pathlib import Path

from .core.gaze import GazeModel


def folder():
    base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share"
    return Path(base) / "lookpoint"


def path():
    return folder() / "calibration.json"


def settings_path():
    return folder() / "settings.json"


@dataclass(frozen=True)
class Saved:
    model: GazeModel
    camera: str  # name; its /dev number changes between starts
    monitor: str
    width: int
    height: int
    error_deg: float
    error_cm: float


def _write(f, data):
    f.parent.mkdir(parents=True, exist_ok=True)
    new = f.with_suffix(".new")
    new.write_text(json.dumps(data))
    new.chmod(0o600)
    new.replace(f)


def save(s):
    _write(path(), {**vars(s), "model": s.model.to_json()})


def load():
    """None if there is no usable calibration."""
    try:
        d = json.loads(path().read_text())
        return Saved(**{**d, "model": GazeModel.from_json(d["model"])})
    except (OSError, ValueError, TypeError, KeyError):
        return None


SCROLL_SPEED, SENSITIVITY = (1, 10), (0.3, 3.0)  # smallest and largest


@dataclass
class Settings:
    """What the control window remembers between runs."""
    camera: str | None = None  # name, as in Saved; None means the built-in one
    monitor: str | None = None
    mode: str = "eyes"  # eyes: the gaze moves the cursor; hand: the hand does
    snap: bool = True
    scroll: bool = True
    scroll_speed: int = 3  # wheel steps per flick
    sensitivity: float = 1.0  # how far the cursor travels when the hand moves
    pause_key: str = "ctrl+alt+p"
    quit_key: str = "ctrl+alt+q"
    preview: bool = False


def save_settings(s):
    _write(settings_path(), vars(s))


def load_settings():
    """Always usable settings: anything missing or strange falls back to the default."""
    s = Settings()
    try:
        d = json.loads(settings_path().read_text())
    except (OSError, ValueError):
        return s
    if not isinstance(d, dict):
        return s
    for name in ("camera", "monitor", "pause_key", "quit_key"):
        if isinstance(d.get(name), str) and d[name]:
            setattr(s, name, d[name])
    if d.get("mode") in ("eyes", "hand"):
        s.mode = d["mode"]
    for name in ("snap", "scroll", "preview"):
        if isinstance(d.get(name), bool):
            setattr(s, name, d[name])
    s.scroll_speed = _number(d.get("scroll_speed"), s.scroll_speed, *SCROLL_SPEED, int)
    s.sensitivity = _number(d.get("sensitivity"), s.sensitivity, *SENSITIVITY, float)
    return s


def _number(value, fallback, low, high, kind):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return fallback
    return min(max(kind(value), low), high)
