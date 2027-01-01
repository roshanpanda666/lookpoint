"""The settings the control window keeps between runs."""
import json

from lookpoint import store


def test_settings_are_kept_and_read_back(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert store.load_settings() == store.Settings()  # nothing saved yet: the defaults
    s = store.load_settings()
    s.mode, s.snap, s.scroll_speed, s.sensitivity, s.camera = "hand", False, 8, 1.7, "C270"
    store.save_settings(s)
    assert store.load_settings() == s
    assert store.settings_path().stat().st_mode & 0o777 == 0o600


def test_strange_settings_fall_back_to_the_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    store.save_settings(store.Settings())
    store.settings_path().write_text(json.dumps(
        {"mode": "telepathy", "snap": "yes", "scroll_speed": 99, "sensitivity": -4,
         "pause_key": "", "quit_key": "ctrl+alt+x", "camera": 7}))
    s, fresh = store.load_settings(), store.Settings()
    assert (s.mode, s.snap, s.camera) == (fresh.mode, fresh.snap, fresh.camera)
    assert s.scroll_speed == 10 and s.sensitivity == 0.3  # kept inside their range
    assert s.pause_key == fresh.pause_key and s.quit_key == "ctrl+alt+x"


def test_a_damaged_file_is_no_reason_to_stop(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    store.settings_path().parent.mkdir(parents=True)
    store.settings_path().write_text("{not json")
    assert store.load_settings() == store.Settings()
    store.settings_path().write_text("[1, 2]")
    assert store.load_settings() == store.Settings()


def test_the_settings_do_not_touch_the_calibration(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    store.save_settings(store.Settings())
    assert store.load() is None and store.settings_path() != store.path()
