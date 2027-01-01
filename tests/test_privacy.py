"""Alone (pytest tests/test_privacy.py) this also proves that the block reaches threads that already run.
In a full run, pytest itself has loaded the models before, and this test's process inherits its block."""
import subprocess
import sys

CODE = """
import socket, subprocess, sys, threading
go, seen = threading.Event(), []

def refused(family):
    try:
        socket.socket(family).close()
        return False
    except PermissionError:
        return True

older = threading.Thread(target=lambda: (go.wait(), seen.append(refused(socket.AF_INET))), daemon=True)
older.start()
print('open before:', not refused(socket.AF_INET))
import lookpoint.tracking
go.set(); older.join()
assert seen == [True], 'thread from before'
assert refused(socket.AF_INET) and refused(socket.AF_INET6)
assert not refused(socket.AF_UNIX), 'X11 and D-Bus need this'
child = "import socket; socket.socket()"
assert b'PermissionError' in subprocess.run([sys.executable, '-c', child], capture_output=True).stderr
print('OFFLINE')
"""


def test_loading_the_models_takes_the_network_away():
    r = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, timeout=30)
    print(r.stdout)
    assert "OFFLINE" in r.stdout, r.stderr


def test_the_control_window_has_no_network_either():
    code = "import lookpoint.gui, socket; socket.socket()"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert "PermissionError" in r.stderr
