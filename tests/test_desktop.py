"""The real X11 code on a virtual screen, so the tests never touch your mouse. Needs xvfb."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
from Xlib import X, display

from lookpoint.targets import available, on_monitor
from lookpoint.x11 import Monitor, choose_monitor, parse_shortcut

LAPTOP = Monitor("eDP-1", 1920, 0, 1920, 1080, 344, False)
DESK = Monitor("HDMI-1", 0, 0, 1920, 1080, 477, True)


def test_monitor_choice_and_scale():
    assert choose_monitor([DESK, LAPTOP]) is LAPTOP
    assert choose_monitor([DESK, LAPTOP], beside_builtin_camera=False) is DESK
    assert choose_monitor([DESK, LAPTOP], "hdmi-1") is DESK
    with pytest.raises(LookupError, match="eDP-1"):
        choose_monitor([DESK, LAPTOP], "DP-9")
    assert LAPTOP.px_per_cm == pytest.approx(55.8, abs=0.1) and LAPTOP.deg == pytest.approx(58, abs=1)
    assert Monitor("x", 0, 0, 100, 100, 0, True).px_per_cm > 0  # size unknown


def test_shortcuts_are_checked():
    assert parse_shortcut("Ctrl+Alt+P")[1] == ord("p")
    for bad in ("p", "ctrl+", "hyper+p", "ctrl+nokey"):
        with pytest.raises(ValueError):
            parse_shortcut(bad)


def test_boxes_are_moved_to_the_monitor_and_cut():
    (b,) = on_monitor([[1900, 10, 100, 20], [0, 0, 100, 100]], LAPTOP)
    assert (b.l, b.t, b.r, b.b) == (0, 10, 80, 30)


needs_xvfb = pytest.mark.skipif(not shutil.which("Xvfb"), reason="needs xvfb")


@pytest.fixture
def screen(tmp_path):
    r, w = os.pipe()
    x = subprocess.Popen(["Xvfb", "-displayfd", str(w), "-screen", "0", "1920x1080x24", "-nolisten", "tcp"],
                         pass_fds=[w], stderr=subprocess.DEVNULL)
    os.close(w)
    with os.fdopen(r) as f:
        number = f.readline().strip()
    runtime = tmp_path / "run"
    runtime.mkdir(mode=0o700)
    yield {**os.environ, "DISPLAY": f":{number}", "XDG_DATA_HOME": str(tmp_path / "data"),
           "XDG_RUNTIME_DIR": str(runtime), "XDG_SESSION_TYPE": "x11", "NO_AT_BRIDGE": "0"}
    x.terminate()
    x.wait(10)


def session(name, screen, seconds):
    r = subprocess.run([sys.executable, str(Path(__file__).with_name(name))],
                       env=screen, capture_output=True, text=True, timeout=seconds)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


@needs_xvfb
def test_calibrate_follow_click_scroll_pause_and_quit(screen, tmp_path):
    """A simulated person uses the whole program; see desktop_session.py."""
    assert "SESSION OK" in session("desktop_session.py", screen, 120)


@needs_xvfb
def test_the_control_window_starts_pauses_and_keeps_its_settings(screen, tmp_path):
    """The real window with a simulated camera; see gui_session.py."""
    assert "WINDOW OK" in session("gui_session.py", screen, 120)
    assert (tmp_path / "data/lookpoint/settings.json").exists()


GTK = """
import gi; gi.require_version('Gtk', '3.0')
from gi.repository import Gtk
w = Gtk.Window(title='lookpoint test'); w.set_default_size(600, 400); w.move(300, 200)
f = Gtk.Fixed(); b = Gtk.Button(label='x'); b.set_size_request(120, 40); f.put(b, 50, 60); w.add(f); w.show_all()
Gtk.main()
"""


@needs_xvfb
@pytest.mark.skipif(not available() or not shutil.which("dbus-run-session"), reason="needs AT-SPI bindings and dbus")
def test_scanner_finds_a_button_where_it_is(screen):
    """On its own message bus, so it never asks the programs you have open."""
    scan = Path(__file__).parents[1] / "src/lookpoint/atspi_scan.py"
    p = subprocess.Popen(["dbus-run-session", "--", "sh", "-c", '/usr/bin/python3 -c "$0" & exec /usr/bin/python3 "$1"',
                          GTK, str(scan)], env=screen, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                         start_new_session=True)
    d = display.Display(screen["DISPLAY"])
    try:
        end = time.monotonic() + 20
        for line in p.stdout:
            for w in d.screen().root.query_tree().children:  # no window manager here to focus it
                if w.get_wm_name() == "lookpoint test" and w.get_attributes().map_state == X.IsViewable:
                    w.set_input_focus(X.RevertToParent, X.CurrentTime)
                    d.sync()
            if line.startswith("[["):
                assert json.loads(line) == [[350, 260, 120, 40]]
                return
            assert time.monotonic() < end, "no button found"
    finally:
        d.close()
        os.killpg(p.pid, 15)
        p.wait(10)
