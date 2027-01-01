"""The control window: start, stop, calibrate and the settings, in one place.

Tk, like the other windows, and on the main thread only. It does not do any tracking itself: it drives
the same App that the command line uses, so both work exactly alike.
"""
import argparse
import signal
import tkinter as tk

from . import store, tracking
from .cli import App, _only_one
from .ui import ACCENT, BACK, INK, StatusLabel
from .x11 import choose_monitor, connect, monitors, parse_shortcut

PANEL, MUTED, LINE = "#121a24", "#8a94a0", "#1d2833"
AUTOMATIC = "Automatic"
MODES = (("eyes", "Eyes and hand"), ("hand", "Hand only"))
TITLE = ("Sans", 11, "bold")
TEXT = ("Sans", 10)
SMALL = ("Sans", 9)


def open_window(args):
    """Runs until the window closes."""
    lock = _only_one()
    d = connect()
    found = monitors(d)
    d.close()
    root = tk.Tk(className="Lookpoint")
    window = ControlWindow(root, args, found)
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: window.quit())
    try:
        root.mainloop()
    finally:
        window.close()
        lock.close()
    return 0


class ControlWindow:
    """Everything the window does is a method here, so a test can use it without clicking."""
    PICTURE = (400, 225)  # the camera preview, pixels
    TICK = 100  # ms between refreshes
    HINT = "The camera picture appears here."

    def __init__(self, root, args, found):
        self.root, self.args, self.monitors = root, args, found
        self.settings = store.load_settings()
        self.app = App(root, args)
        self.app.quit_on_failure = False  # a camera that stops must not close the window
        self.cameras = []
        self.photo = None  # the preview picture; Tk keeps only a weak hold on it
        self.preview_engine, self._preview_path, self._camera_error = None, None, None
        self._save_job = None
        self._build()
        self._check_shortcuts()
        self._show_calibration()
        self.say("Looking for cameras…")
        root.after(30, self.refresh_devices)
        self._tick()

    # --- what the buttons do ---

    def start(self):
        """Takes the mouse over, with the eyes or with the hand alone."""
        if self.app.status is not None or self.app.calibrating:
            return
        camera, monitor = self._chosen()
        if camera is None:
            return self.say(f"The camera '{self.settings.camera}' is not connected."
                            if self.settings.camera else "No camera found.")
        if monitor is None:
            return self.say(f"The monitor '{self.settings.monitor}' is not there."
                            if self.settings.monitor else "No monitor found.")
        saved = None
        if self.settings.mode == "eyes":
            saved = store.load()
            if saved is None:
                return self.say("There is no calibration yet. Press Calibrate, or choose hand only.")
            if (saved.camera, saved.monitor, saved.width, saved.height) != \
                    (camera.name, monitor.name, monitor.width, monitor.height):
                return self.say(f"The calibration belongs to {saved.camera} on {saved.monitor}. "
                                "Calibrate again for this camera and monitor, or choose hand only.")
        self._drop_preview()  # the camera can only be open once
        self.app.args, self.app.error = self._namespace(), None
        try:
            self.app.control(camera, monitor, saved)
        except (RuntimeError, LookupError, ValueError) as e:
            self.app.stop_control()
            return self.say(str(e))
        self.say(f"{self.settings.pause_key} pauses, {self.settings.quit_key} quits, "
                 "wherever you are.")

    def stop(self):
        """Gives the mouse and the shortcuts back."""
        was = self.app.status is not None
        self.app.stop_control()
        if was:
            self.say("Stopped. The mouse is yours again.")

    def start_or_stop(self):
        self.stop() if self.app.status is not None else self.start()

    def pause(self):
        """Turns the camera off and leaves the cursor alone; the same again resumes."""
        if self.app.status is not None:
            self.app.toggle()

    def calibrate(self):
        if self.app.calibrating:
            return
        self.stop()
        camera, monitor = self._chosen()
        if camera is None or monitor is None:
            return self.say("A camera and a monitor are needed for a calibration.")
        self._drop_preview()
        self.app.args, self.app.error = self._namespace(), None
        try:
            self.app.calibrate(camera, monitor, then=self._calibrated)
        except (RuntimeError, LookupError, ValueError) as e:
            return self.say(str(e))
        self.say(f"Calibrating on {monitor.name}. Esc stops it.")

    def quit(self):
        self.root.quit()

    def close(self):
        """After the main loop has ended."""
        self._save_now()
        self._drop_preview()
        self.app.close()
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    # --- the settings ---

    def set_mode(self, mode):
        """'eyes' or 'hand', or the label of either."""
        self.settings.mode = next((k for k, label in MODES if mode in (k, label)), self.settings.mode)
        self.mode.set(dict(MODES)[self.settings.mode])
        self._changed(restart=True)
        self._show_calibration()

    def set_camera(self, name):
        self.camera.set(name)
        self.settings.camera = None if name == AUTOMATIC else name
        self._drop_preview()  # it may be another camera now
        self._changed(restart=True)

    def set_monitor(self, name):
        self.monitor.set(name)
        self.settings.monitor = None if name == AUTOMATIC else name
        self._changed(restart=True)

    def set_snap(self, on=None):
        self.settings.snap = self._flag(self.snap, on)
        self._changed(restart=True)

    def set_scroll(self, on=None):
        self.settings.scroll = self._flag(self.scroll, on)
        self._changed()

    def set_scroll_speed(self, value):
        self.speed.set(int(float(value)))
        self.settings.scroll_speed = self.speed.get()
        self._changed()

    def set_sensitivity(self, value):
        self.sensitivity.set(round(float(value), 1))
        self.settings.sensitivity = self.sensitivity.get()
        self._changed()

    def set_preview(self, on=None):
        self.settings.preview = self._flag(self.preview, on)
        self._changed()

    def set_shortcut(self, which, text=None):
        """which: 'pause_key' or 'quit_key'. A shortcut that is not one is refused."""
        box = self.shortcuts[which]
        if text is not None:
            box.set(text)
        wish = box.get().strip().lower()
        try:
            parse_shortcut(wish)
        except ValueError as e:
            box.set(getattr(self.settings, which))
            return self.say(str(e))
        other = self.settings.quit_key if which == "pause_key" else self.settings.pause_key
        if parse_shortcut(wish) == parse_shortcut(other):
            box.set(getattr(self.settings, which))
            return self.say(f"{wish} is already the other shortcut.")
        if wish != getattr(self.settings, which):
            setattr(self.settings, which, wish)
            box.set(wish)
            self._changed(restart=True)

    # --- devices ---

    def refresh_devices(self):
        """Reads the cameras and the monitors again; they come and go."""
        try:
            self.cameras = tracking.cameras()
            d = connect()
            self.monitors = monitors(d)
            d.close()
        except (RuntimeError, OSError) as e:
            return self.say(str(e))
        self._fill(self._camera_menu, self.camera, [c.name for c in self.cameras], self.set_camera,
                   self.settings.camera)
        self._fill(self._monitor_menu, self.monitor, [m.name for m in self.monitors], self.set_monitor,
                   self.settings.monitor)
        if not self.cameras:
            return self.say("No camera found. Connect one and press ↻.")
        self.say("")

    def _fill(self, widget, variable, names, command, wish):
        """The entries of one of the menus. A device that is not there stays in it, so that the window
        never pretends to use another one."""
        menu = widget["menu"]
        menu.delete(0, "end")
        for value in [AUTOMATIC] + names + ([wish] if wish and wish not in names else []):
            menu.add_command(label=value, command=lambda v=value: command(v))
        variable.set(wish or AUTOMATIC)

    def _chosen(self):
        """The camera and the monitor to use, or None when the wished one is not there."""
        if self.settings.camera:
            camera = next((c for c in self.cameras if c.name == self.settings.camera), None)
        else:
            camera = next((c for c in self.cameras if c.builtin), self.cameras[0] if self.cameras else None)
        if not self.monitors:
            return camera, None
        if self.settings.monitor:
            monitor = next((m for m in self.monitors if m.name == self.settings.monitor), None)
        else:
            monitor = choose_monitor(self.monitors, None, bool(camera and camera.builtin))
        return camera, monitor

    # --- the picture ---

    def _sync_preview(self):
        """The preview uses the camera of the running control; on its own only while nothing runs."""
        camera, _ = self._chosen()
        if self.app.engine:
            self.app.engine.keep_frame = bool(self.preview.get())
        alone = self.preview.get() and camera is not None and self.app.status is None \
            and not self.app.calibrating
        if self.preview_engine and (not alone or self._preview_path != camera.path):
            self._drop_preview()
        if alone and not self.preview_engine:
            self._preview_path = camera.path
            self.preview_engine = tracking.Engine(camera.path, None, None, self._camera_failed)
            self.preview_engine.keep_frame = True

    def _drop_preview(self):
        if self.preview_engine:
            self.preview_engine.stop()
            self.preview_engine, self._preview_path = None, None

    def _camera_failed(self, text):
        self._camera_error = text  # the camera's own thread; _tick picks it up

    def _show_picture(self):
        if not self.preview.get():
            if self.photo is not None:
                self.photo = None
                self._picture.config(image="", text=self.HINT)
            return
        engine = self.app.engine or self.preview_engine
        frame = engine.frame if engine else None
        if frame is None:
            return
        import cv2
        try:
            small = cv2.flip(cv2.resize(frame, self.PICTURE), 1)  # a mirror, as people expect
            ok, raw = cv2.imencode(".ppm", cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
            if not ok:
                raise RuntimeError("the picture cannot be converted")
            self.photo = tk.PhotoImage(master=self.root, data=raw.tobytes())
            self._picture.config(image=self.photo, text="")
        except Exception as e:  # noqa: BLE001 - a preview is never worth ending the session for
            self.set_preview(False)
            self.say(f"The preview does not work here: {e}")

    # --- the loop ---

    def _tick(self):
        if self._camera_error:
            text, self._camera_error = self._camera_error, None
            self.set_preview(False)
            self._drop_preview()
            self.say(text)
        if self.app.error:
            text, self.app.error = self.app.error, None
            self.stop()
            self.say(text)
        self._sync_preview()
        self._show_state()
        self._show_picture()
        self.root.after(self.TICK, self._tick)

    def _show_state(self):
        state = self.app.status
        text, colour = StatusLabel.LOOKS[state] if state else ("Not running", MUTED)
        if self.app.calibrating:
            text, colour = "Calibrating", ACCENT
        self._state.config(text="● " + text, fg=colour)
        engine = self.app.engine
        self._detail.config(text=f"{engine.fps:.0f} pictures a second" if engine and engine.fps else "")
        running = state is not None
        self._start_button.config(text="Stop" if running else "Start")
        self._pause_button.config(state="normal" if running else "disabled",
                                  text="Resume" if state == "off" else "Pause")
        self._calibrate_button.config(state="disabled" if self.app.calibrating else "normal")

    def _calibrated(self, window):
        error, self.app.error = self.app.error, None
        saved = store.load()
        if error:
            self.say(error)
        elif window.run.outcome and saved:
            self.say(f"Calibrated: {saved.error_cm:.1f} cm off on average. Press Start.")
        else:
            self.say("The calibration was stopped.")
        self._show_calibration()

    def _show_calibration(self):
        s = store.load()
        if s:
            text = (f"Last calibration: {s.error_cm:.1f} cm ({s.error_deg:.1f}°) off on average, "
                    f"{s.camera} on {s.monitor}.")
        elif self.settings.mode == "eyes":
            text = "No calibration yet. Eyes and hand needs one."
        else:
            text = "No calibration yet. Hand only does not need one."
        self._calibration.config(text=text)

    # --- settings that reach the running parts ---

    def _namespace(self):
        """The settings as the command line would have them."""
        return argparse.Namespace(
            command="gui", camera=self.settings.camera, monitor=self.settings.monitor,
            no_snap=not self.settings.snap, no_scroll=not self.settings.scroll,
            scroll_speed=self.settings.scroll_speed, sensitivity=self.settings.sensitivity,
            pause_key=self.settings.pause_key, quit_key=self.settings.quit_key)

    def _changed(self, restart=False):
        self.app.args = self._namespace()
        if c := self.app.controller:
            c.scroll.enabled = self.settings.scroll
            c.scroll.clicks = self.settings.scroll_speed
            c.set_sensitivity(self.settings.sensitivity)
        self._save_soon()
        if restart and self.app.status is not None:  # the running parts cannot take these on the fly
            self.stop()
            self.start()

    def _flag(self, variable, on):
        if on is not None:
            variable.set(bool(on))
        return bool(variable.get())

    def _save_soon(self):
        """Dragging a slider must not write the file on every pixel."""
        if self._save_job:
            self.root.after_cancel(self._save_job)
        self._save_job = self.root.after(400, self._save_now)

    def _save_now(self):
        if self._save_job:
            self.root.after_cancel(self._save_job)
            self._save_job = None
        try:
            store.save_settings(self.settings)
        except OSError as e:
            self.say(f"The settings cannot be saved: {e}")

    def _check_shortcuts(self):
        for name in ("pause_key", "quit_key"):
            try:
                parse_shortcut(getattr(self.settings, name))
            except ValueError:
                setattr(self.settings, name, getattr(store.Settings(), name))
        if parse_shortcut(self.settings.pause_key) == parse_shortcut(self.settings.quit_key):
            self.settings.pause_key, self.settings.quit_key = store.Settings().pause_key, store.Settings().quit_key
        for name, text in self.shortcuts.items():
            text.set(getattr(self.settings, name))

    def say(self, text):
        self._message.config(text=text)

    # --- the window itself ---

    def _build(self):
        s, r = self.settings, self.root
        r.title("Lookpoint")
        r.configure(bg=BACK)
        r.resizable(False, False)
        r.protocol("WM_DELETE_WINDOW", self.quit)
        self.mode = tk.StringVar(r, dict(MODES)[s.mode])
        self.camera = tk.StringVar(r, s.camera or AUTOMATIC)
        self.monitor = tk.StringVar(r, s.monitor or AUTOMATIC)
        self.snap, self.scroll = tk.BooleanVar(r, s.snap), tk.BooleanVar(r, s.scroll)
        self.preview = tk.BooleanVar(r, s.preview)
        self.speed, self.sensitivity = tk.IntVar(r, s.scroll_speed), tk.DoubleVar(r, s.sensitivity)
        self.shortcuts = {"pause_key": tk.StringVar(r, s.pause_key), "quit_key": tk.StringVar(r, s.quit_key)}

        page = tk.Frame(r, bg=BACK, padx=20, pady=18)
        page.pack(fill="both", expand=True)
        left, right = tk.Frame(page, bg=BACK), tk.Frame(page, bg=BACK)
        left.pack(side="left", fill="y")
        tk.Frame(page, bg=LINE, width=1).pack(side="left", fill="y", padx=20)
        right.pack(side="left", fill="y")

        # Left: what it does now.
        self._state = tk.Label(left, text="● Not running", bg=BACK, fg=MUTED, font=("Sans", 15, "bold"), anchor="w")
        self._state.pack(fill="x")
        self._detail = tk.Label(left, text="", bg=BACK, fg=MUTED, font=SMALL, anchor="w")
        self._detail.pack(fill="x", pady=(0, 8))
        row = tk.Frame(left, bg=BACK)
        row.pack(fill="x", pady=(0, 12))
        self._start_button = _button(row, "Start", self.start_or_stop, accent=True)
        self._pause_button = _button(row, "Pause", self.pause)
        self._calibrate_button = _button(row, "Calibrate", self.calibrate)
        for i, button in enumerate((self._start_button, self._pause_button, self._calibrate_button)):
            row.columnconfigure(i, weight=1, uniform="buttons")
            button.grid(row=0, column=i, sticky="ew", padx=(8 if i else 0, 0))
        box = tk.Frame(left, bg=PANEL, width=self.PICTURE[0], height=self.PICTURE[1])
        box.pack(anchor="w")
        box.pack_propagate(False)
        self._picture = tk.Label(box, text=self.HINT, bg=PANEL, fg=MUTED, font=SMALL)
        self._picture.pack(fill="both", expand=True)
        _check(left, "Camera preview", self.preview, self.set_preview).pack(fill="x", pady=(6, 0))
        self._message = tk.Label(left, text="", bg=BACK, fg=ACCENT, font=SMALL, anchor="nw", height=3,
                                 justify="left", wraplength=self.PICTURE[0])
        self._message.pack(fill="x", pady=(8, 0))

        # Right: what to use, and the settings.
        grid = tk.Frame(right, bg=BACK)
        grid.pack(fill="x")
        _menu(grid, 0, "Control with", self.mode, [label for _, label in MODES], self.set_mode)
        self._camera_menu = _menu(grid, 1, "Camera", self.camera, [AUTOMATIC], self.set_camera)
        self._monitor_menu = _menu(grid, 2, "Monitor", self.monitor, [AUTOMATIC], self.set_monitor)
        _button(grid, "↻", self.refresh_devices, narrow=True).grid(row=1, column=2, padx=(6, 0))
        self._calibration = tk.Label(right, text="", bg=BACK, fg=MUTED, font=SMALL, anchor="nw", height=2,
                                     justify="left", wraplength=self.PICTURE[0])
        self._calibration.pack(fill="x", pady=(8, 4))
        tk.Frame(right, bg=LINE, height=1).pack(fill="x", pady=6)
        tk.Label(right, text="Settings", bg=BACK, fg=INK, font=TITLE, anchor="w").pack(fill="x", pady=(2, 4))
        _check(right, "Jump to buttons, links and text fields", self.snap, self.set_snap).pack(fill="x", pady=1)
        _check(right, "Scroll when the index finger flicks", self.scroll, self.set_scroll).pack(fill="x", pady=1)
        table = tk.Frame(right, bg=BACK)
        table.pack(fill="x", pady=(8, 0))
        _slider(table, 0, "Scroll speed", self.speed, *store.SCROLL_SPEED, 1, self.set_scroll_speed)
        _slider(table, 1, "Hand sensitivity", self.sensitivity, *store.SENSITIVITY, 0.1, self.set_sensitivity)
        for i, (name, label) in enumerate((("pause_key", "Pause shortcut"), ("quit_key", "Quit shortcut"))):
            _label(table, 2 + i, label)
            entry = tk.Entry(table, textvariable=self.shortcuts[name], bg=PANEL, fg=INK, font=TEXT, width=20,
                             relief="flat", insertbackground=INK, highlightthickness=1,
                             highlightbackground=LINE, highlightcolor=ACCENT)
            entry.grid(row=2 + i, column=1, sticky="ew", pady=3, ipady=4)
            entry.bind("<Return>", lambda e, n=name: self.set_shortcut(n))
            entry.bind("<FocusOut>", lambda e, n=name: self.set_shortcut(n))


def _button(parent, text, command, accent=False, narrow=False):
    return tk.Button(parent, text=text, command=command, font=("Sans", 10, "bold"), relief="flat", bd=0,
                     padx=8 if narrow else 16, pady=4 if narrow else 7, cursor="hand2", highlightthickness=0,
                     bg=ACCENT if accent else PANEL, fg=BACK if accent else INK,
                     activebackground=ACCENT if accent else LINE, activeforeground=BACK if accent else INK,
                     disabledforeground=MUTED)


def _check(parent, text, variable, command):
    return tk.Checkbutton(parent, text=text, variable=variable, command=command, bg=BACK, fg=INK, font=TEXT,
                          activebackground=BACK, activeforeground=INK, selectcolor=PANEL, anchor="w",
                          highlightthickness=0, bd=0, padx=0)


def _label(parent, row, text):
    tk.Label(parent, text=text, bg=BACK, fg=MUTED, font=TEXT, width=14, anchor="w").grid(row=row, column=0, sticky="w")


def _menu(parent, row, label, variable, values, command):
    _label(parent, row, label)
    widget = tk.OptionMenu(parent, variable, *values, command=command)
    widget.config(bg=PANEL, fg=INK, font=TEXT, relief="flat", bd=0, highlightthickness=1, width=24, anchor="w",
                  highlightbackground=LINE, highlightcolor=ACCENT,
                  activebackground=LINE, activeforeground=INK, indicatoron=False, pady=5)
    menu = widget.nametowidget(widget["menu"])
    menu.config(bg=PANEL, fg=INK, font=TEXT, activebackground=ACCENT, activeforeground=BACK, bd=0)
    widget.grid(row=row, column=1, sticky="ew", pady=3)
    arrow = tk.Label(widget, text="▾", bg=PANEL, fg=MUTED, font=TEXT)
    arrow.place(relx=1, x=-6, rely=0.5, anchor="e")
    arrow.bind("<Button-1>", lambda e: menu.tk_popup(widget.winfo_rootx(), widget.winfo_rooty() + widget.winfo_height()))
    return widget


def _slider(parent, row, label, variable, low, high, step, command):
    """The number stands beside it: Tk would print it in the colour of the handle."""
    _label(parent, row, label)
    tk.Scale(parent, variable=variable, from_=low, to=high, resolution=step, orient="horizontal", showvalue=False,
             command=command, bg=ACCENT, troughcolor=PANEL, bd=0, highlightthickness=1, highlightbackground=BACK,
             highlightcolor=ACCENT, sliderrelief="flat", sliderlength=16, width=12, activebackground=INK) \
        .grid(row=row, column=1, sticky="ew", pady=7)
    tk.Label(parent, textvariable=variable, bg=BACK, fg=INK, font=TEXT, width=4, anchor="e").grid(row=row, column=2)
