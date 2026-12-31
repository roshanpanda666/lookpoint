from math import exp


class LidGate:
    """Tells when the lids move or are shut. Closing lids drag the measured gaze down, so those frames
    must not move the cursor. Looking down lowers the lids too, hence the slowly adapting baseline."""
    RISE = 0.15  # above the baseline
    BLINK = 350  # a closure that outlasts a blink is most likely a look downwards
    UP, DOWN = 1500.0, 200.0  # how quickly the baseline follows
    MAX = 0.45

    def __init__(self):
        self._base, self._last, self._since = None, None, None

    def steady(self, score, t):
        """score: 0 for open eyes, 1 for shut."""
        if self._base is None:  # open eyes score differently from person to person
            self._base = min(self.MAX, score)
        dt = 0 if self._last is None else max(0, t - self._last)
        self._last = t
        moving = score > self._base + self.RISE
        self._since = (t if self._since is None else self._since) if moving else None
        if not moving or t - self._since > self.BLINK:
            tau = self.UP if score > self._base else self.DOWN
            self._base = min(self.MAX, self._base + (1 - exp(-dt / tau)) * (score - self._base))
        return not moving
