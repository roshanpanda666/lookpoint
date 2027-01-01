# Lookpoint

Move the mouse with your eyes and click with a pinch, using nothing but a laptop webcam. For Linux with X11; built on Debian 13 with GNOME.

The webcam tracks your iris centres and your head. After a calibration with dots, the mouse cursor follows your gaze. Touch thumb and index finger in view of the webcam, and Lookpoint clicks where you were looking when the fingers met.

It is the desktop version of the Android app *interactive-interaction-with-phone-with-eyeball* and reuses its ideas.

**Expect to hit buttons, not letters.** Webcam gaze is typically off by a few centimetres. Snapping and nudging (below) make up for part of that. The calibration tells you your own error.

## Set up

```sh
sudo apt install python3-tk python3-gi gir1.2-atspi-2.0   # the last two are for snapping
./scripts/fetch-models.sh                                 # MediaPipe models, 11 MB
uv sync --python /usr/bin/python3
```

Use Debian's Python as shown. The one that uv downloads draws text badly in the calibration window. Without uv: `python3 -m venv .venv && .venv/bin/pip install -e .`

The session must be X11, not Wayland (`echo $XDG_SESSION_TYPE`). At the login screen, choose *GNOME on Xorg*.

## Run

```sh
.venv/bin/lookpoint check       # camera, monitors, shortcuts; tells you what is missing
.venv/bin/lookpoint preview     # what the camera sees; practise the pinch and the flick, the mouse stays yours
.venv/bin/lookpoint             # calibrates the first time, then takes control
.venv/bin/lookpoint calibrate   # calibrate again
.venv/bin/lookpoint gui         # the control window, with everything in it
```

For a launcher in the application menu:

```sh
./scripts/install-desktop.sh   # only for you, no root; prints how to remove it
```

By default it uses the built-in camera and the laptop's own screen. For others:

```sh
.venv/bin/lookpoint calibrate --camera C270 --monitor HDMI-1
```

Use the camera that sits on the monitor you want to control. A calibration belongs to one camera and one monitor, and later runs use the same two. While you look at another monitor the cursor stays where it is.

The models print a few `INFO:` lines at the start. They mean nothing.

## Use

| Do this | It does |
|---|---|
| Look | The cursor follows. It rests while your eyes rest |
| Pinch and let go | Left click where you looked when the fingers met, even if your eyes have moved on |
| Pinch, move the hand, let go | Moves the locked cursor first, for small targets. Then clicks |
| Pinch, then make a fist or take the hand away | Cancels the click |
| Flick the index finger down, or up | Scrolls down, or up, under the cursor. The finger on its way back does nothing |
| Hold a fist for half a second | Pauses. Hold an open palm to resume |
| **Ctrl+Alt+P**, or click the label in the corner | Pauses and turns the camera off. The same resumes |
| **Ctrl+Alt+Q** | Quits |
| Move the real mouse | The mouse wins. The eyes take over 1.5 seconds after it rests |

Change the shortcuts with `--pause-key` and `--quit-key`, for example `--pause-key super+shift+e`.

**The flick** is a quick bend or stretch of the index finger, with the thumb held apart. Keep the hand relaxed or point with the index finger; a flat open palm does not scroll. Lookpoint measures the finger on the hand, so carrying, turning or tilting the whole hand scrolls nothing. Neither does a pinch, a fist or the finger on its way back. After a click, rest the finger for a moment (0.15 s) before you flick. To change direction, do the same. Turn it off with `--no-scroll`, or set the wheel steps per flick with `--scroll-speed` (1 to 10, normally 3).

`--sensitivity` (0.3 to 3, normally 1) sets how far the cursor goes when you move the pinched hand.

The label in the bottom right corner shows the state: following, no face, looking away, mouse in use, pinch, paused.

**Calibration** takes about two minutes. Look at 21 dots, then keep looking at 4 more while you nod, turn, lean and sway as told. That teaches Lookpoint what head movement does. 7 last dots, which it has not seen before, measure the error. Dots that did not fit are shown again. A poor result does not replace a better one.

**Snapping** moves the cursor to the most probable button, link or text field near your gaze. It needs programs that report their controls:

- GTK 3, Qt and Firefox usually do.
- Chrome and Electron programs do once accessibility is on: `gsettings set org.gnome.desktop.interface toolkit-accessibility true`, then restart them.
- GTK 4 programs (most new GNOME ones, Ghostty) do not report positions, so there the cursor simply follows your gaze.

Turn it off with `--no-snap`.

## The control window

`lookpoint gui` has everything in one window:

- Start, stop, pause and calibrate, and what Lookpoint is doing at the moment
- The camera picture, to check light and framing. To practise pinch and flick, use `lookpoint preview`
- Camera, monitor, and the error of the last calibration
- **Eyes and hand** or **hand only**
- Snapping, scrolling and its speed, hand sensitivity, and the two shortcuts

It remembers all this in `~/.local/share/lookpoint/settings.json`. The command line does not use that file; it has its own options. Only one Lookpoint can run at a time. The quit shortcut closes the window, too.

**Hand only** needs no calibration. The open hand carries the cursor, a pinch clicks, and a flick scrolls. To move your hand back without the cursor, make a short fist or take the hand out of view, like lifting a mouse. Hold the fist for half a second and it pauses. While pinched, the hand moves the cursor slower, for small targets.

## If it is not accurate

- `lookpoint check` says the picture is black: open the camera shutter, or turn on a light.
- Fewer than about 25 pictures a second: more light on your face. Webcams slow down in the dark.
- Sit 50 to 70 cm away, with the whole face in view and no window behind you.
- Calibrate again when you change your seat, the screen angle or the light.

## Privacy

Camera frames exist only in memory, and each is dropped after it is measured. The preview in the control window holds the newest picture for as long as it is shown, and that one too is overwritten by the next. Nothing is recorded and nothing can be sent: MediaPipe, the library with the models, tries to report usage to Google, so before loading it Lookpoint has the kernel refuse all internet connections of its own process (`offline.py`). It keeps two files, both numbers and names: `~/.local/share/lookpoint/calibration.json` and `settings.json` from the control window. For snapping it reads the positions of controls, never their text.

## How it works

| Part | Where |
|---|---|
| Camera, MediaPipe face and hand models, eye model | `src/lookpoint/tracking.py` |
| Gaze calibration: ridge regression on iris, lids, head pose and eye model | `core/gaze.py` |
| Course of the calibration, accuracy check | `core/calibration.py` |
| Steady cursor, and which moment a click meant | `core/fixation.py` |
| Choice of the most probable control | `core/snap.py` |
| Pinch, nudge, fist, palm and the scroll flick | `core/hand.py` |
| Ties eyes, hand and mouse together | `control.py` |
| Mouse, wheel, monitors, shortcuts | `x11.py` |
| Positions of controls, in its own process | `targets.py`, `atspi_scan.py` |
| No network for this process | `offline.py` |
| Calibration and settings on disk | `store.py` |
| Windows, control window, command line | `ui.py`, `gui.py`, `cli.py` |

Eyes and hand come from the same frames, so a pinch is matched to the gaze at the moment the fingers met, however long the processing took. One exception, taken from the phone app: if your eyes had arrived somewhere new less than 90 ms before the pinch, the click goes to the place before, because nobody finds and clicks a target that fast.

`atspi_scan.py` never queries GNOME Shell itself. Doing so can crash the shell and end the session.

## Tests

```sh
sudo apt install xvfb
./scripts/fetch-test-photos.sh
.venv/bin/pytest -n 4
```

The tests never touch your mouse or camera. Two of them run the whole program on a virtual screen with a simulated person: one calibrates, follows, pinches a real button, flicks to scroll it, pauses, takes over with the mouse and quits; the other opens the control window, uses the hand alone, pauses, changes settings, calibrates and lets the eyes take over. The simulation shows that the logic is right. It says nothing about the accuracy with your eyes, or about how well the flick suits your hand.

## Limits

- Left click and scrolling only: no right click, drag or sideways scrolling.
- The flick is tested with simulated hands only. How often it is missed or comes by accident with a real hand is not measured.
- A flick scrolls whatever is under the cursor, so look at what you want to scroll.
- A flick that brings the index finger to the thumb is a pinch, and clicks.
- After a flick, a finger that stays away for more than 1.5 seconds starts afresh, so a quick way back then scrolls.
- One face and one hand. A hand in front of the face interrupts the gaze; the cursor then waits.
- Tracking goes on behind the lock screen. Pause before you leave.

## Third-party material

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The eye model's weights come from a dataset released for non-commercial use.
