"""Streams PyBoy's per-frame audio to the speakers.

PyBoy produces a few hundred signed 8-bit stereo samples per emulated frame.
Frames are queued here and a sounddevice callback drains the queue.  If the
emulator gets ahead (e.g. speed > 1x) the oldest audio is dropped to keep
latency low; if it falls behind the callback plays silence.
"""

import collections
import threading

import numpy as np


class AudioOut:
    def __init__(self, sample_rate: int, max_latency: float = 0.12):
        self.enabled = False
        self.muted = False
        self.volume = 1.0            # 0..1, from the Volume setting
        self.sample_rate = sample_rate
        self._max_buffered = int(sample_rate * max_latency)
        self._chunks = collections.deque()
        self._buffered = 0
        self._lock = threading.Lock()
        self._stream = None

        try:
            import sounddevice as sd
            self._stream = sd.OutputStream(
                samplerate=sample_rate,
                channels=2,
                dtype="int16",
                blocksize=512,
                latency="low",
                callback=self._callback,
            )
            self._stream.start()
            self.enabled = True
        except Exception as e:  # no sounddevice / no output device
            print(f"Audio disabled: {e}")

    def push(self, samples: np.ndarray) -> None:
        """Queue one frame of PyBoy audio: (n, 2) int8."""
        if not self.enabled or self.muted or len(samples) == 0:
            return
        chunk = samples.astype(np.int16) << 8
        if self.volume < 1.0:
            chunk = (chunk * max(self.volume, 0.0)).astype(np.int16)
        with self._lock:
            self._chunks.append(chunk)
            self._buffered += len(chunk)
            while self._buffered > self._max_buffered and len(self._chunks) > 1:
                self._buffered -= len(self._chunks.popleft())

    def _callback(self, outdata, frames, _time, _status):
        filled = 0
        with self._lock:
            while filled < frames and self._chunks:
                chunk = self._chunks[0]
                take = min(frames - filled, len(chunk))
                outdata[filled:filled + take] = chunk[:take]
                filled += take
                self._buffered -= take
                if take == len(chunk):
                    self._chunks.popleft()
                else:
                    self._chunks[0] = chunk[take:]
        if filled < frames:
            outdata[filled:] = 0

    def toggle_mute(self) -> None:
        self.muted = not self.muted
        if self.muted:
            with self._lock:
                self._chunks.clear()
                self._buffered = 0

    def close(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
