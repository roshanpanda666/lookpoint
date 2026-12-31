#!/usr/bin/python3
"""Prints where the controls of the active window are, one JSON list of [x, y, width, height] per scan.

Runs as a separate process with the system's Python, which has the accessibility bindings, so that a
program that answers slowly can never stall the cursor. Reads positions only, never names or text.
"""
import json
import time

import gi

gi.require_version("Atspi", "2.0")
from gi.repository import Atspi  # noqa: E402

# Never query the compositor: walking gnome-shell's tree can crash it, which ends the whole X11 session.
SKIP_APPS = {"gnome-shell", "mutter-x11-frames"}
R, S, T = Atspi.Role, Atspi.StateType, Atspi.CollectionMatchType
ROLES = [R.PUSH_BUTTON, R.TOGGLE_BUTTON, R.CHECK_BOX, R.RADIO_BUTTON, R.MENU, R.MENU_ITEM, R.CHECK_MENU_ITEM,
         R.RADIO_MENU_ITEM, R.LINK, R.COMBO_BOX, R.SPIN_BUTTON, R.PAGE_TAB, R.LIST_ITEM, R.TREE_ITEM, R.TABLE_CELL,
         R.SLIDER, R.ICON,
         # Large areas where people click at any place. They keep the cursor from jumping to a button nearby.
         R.ENTRY, R.PASSWORD_TEXT, R.TEXT, R.TERMINAL, R.DOCUMENT_WEB, R.DOCUMENT_FRAME, R.DOCUMENT_TEXT]
POPUPS = {R.WINDOW, R.MENU, R.POPUP_MENU, R.COMBO_BOX}
MOST, WALK_SECONDS = 800, 0.4


def children(node, most=400):
    for i in range(min(node.get_child_count(), most)):
        c = node.get_child_at_index(i)
        if c is not None:
            yield c


def has(node, state):
    return node.get_state_set().contains(state)


def active_windows():
    """The active window and the open menus of the same program."""
    for app in children(Atspi.get_desktop(0)):
        try:
            if (app.get_name() or "").lower() in SKIP_APPS:
                continue
            windows = list(children(app, 50))
            active = next((w for w in windows if has(w, S.ACTIVE)), None)
            if active is None:
                continue
            # GTK 4 cannot say where on the screen its controls are.
            if app.get_toolkit_name().upper() == "GTK" and app.get_toolkit_version().startswith("4."):
                return []
            return [active] + [w for w in windows if w != active and w.get_role() in POPUPS and has(w, S.SHOWING)]
        except Exception:
            continue
    return []


def controls(window):
    """One call to the program if it supports searching, else a walk through its visible elements."""
    try:
        if window.get_collection_iface() is not None:
            rule = Atspi.MatchRule.new(Atspi.StateSet.new([S.SHOWING]), T.ALL, {}, T.ALL, ROLES, T.ANY, [], T.ALL, False)
            found = Atspi.Collection.get_matches(window, rule, Atspi.CollectionSortOrder.CANONICAL, MOST, True)
            if found:
                return [n for n in found if n is not None]
    except Exception:
        pass
    found, todo, end = [], [window], time.monotonic() + WALK_SECONDS
    while todo and len(found) < MOST and time.monotonic() < end:
        try:
            for c in children(todo.pop()):
                if has(c, S.SHOWING):
                    todo.append(c)
                    if c.get_role() in ROLES:
                        found.append(c)
        except Exception:
            continue
    return found


def box(node):
    e = node.get_extents(Atspi.CoordType.SCREEN)
    return [e.x, e.y, e.width, e.height]


def scan():
    boxes = []
    for i, w in enumerate(active_windows()):
        if i:  # a menu covers what is below it
            x, y, ww, hh = box(w)
            boxes = [b for b in boxes if not (x <= b[0] + b[2] / 2 <= x + ww and y <= b[1] + b[3] / 2 <= y + hh)]
        for n in controls(w):
            try:
                b = box(n)
            except Exception:
                continue
            if b[2] > 1 and b[3] > 1:
                boxes.append(b)
    return boxes


def main():
    Atspi.set_timeout(300, 1000)
    while True:
        t = time.monotonic()
        try:
            boxes = scan()
        except Exception:
            boxes = []
        print(json.dumps(boxes), flush=True)
        # Slow programs are asked less often.
        time.sleep(min(2.0, max(0.4, 4 * (time.monotonic() - t))))


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, BrokenPipeError):
        pass
