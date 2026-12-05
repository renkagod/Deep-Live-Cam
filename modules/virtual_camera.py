"""Virtual camera output for Live: video call and streaming apps (Zoom,
Discord, Teams, OBS, a browser) can pick the swapped picture as a camera.

Uses pyvirtualcam with the camera OBS Studio installs ("OBS Virtual Camera",
Windows and macOS), Unity Capture on Windows, or v4l2loopback on Linux.
Frames go out as I420 converted by OpenCV: pyvirtualcam's own BGR conversion
holds the GIL for ~2 ms a 720p frame, this way costs ~0.5 ms and the colours
come out the same (within 1/255 through OBS Virtual Camera).
"""
from typing import Any, Callable, Optional

import cv2
import numpy as np

NOT_INSTALLED = "Virtual camera needs the pyvirtualcam package: pip install pyvirtualcam"
ON = "Virtual camera on"
NO_DEVICE = ("No virtual camera found. Install OBS Studio: it adds the "
             "\"OBS Virtual Camera\" device (no need to keep OBS running).")


class VirtualCamera:
    """Opens on the first frame sent, reopens when the frame size changes.

    ``report`` gets a status line when the camera opens or can't be opened;
    a failure is reported once and not retried every frame until
    :meth:`close` (switching the option off and on tries again).
    """

    def __init__(self, fps: float, report: Callable[[str], None] = print) -> None:
        self._fps = max(float(fps), 1.0)
        self._report = report
        self._cam: Any = None
        self._size: Optional[tuple] = None
        self._failed = False

    @property
    def device(self) -> Optional[str]:
        return getattr(self._cam, "device", None)

    def _open(self, width: int, height: int) -> bool:
        try:
            import pyvirtualcam
        except ImportError:
            self._report(NOT_INSTALLED)
            return False
        try:
            self._cam = pyvirtualcam.Camera(width, height, self._fps,
                                            fmt=pyvirtualcam.PixelFormat.I420)
        except Exception as e:
            print(f"[virtual camera] {e}")
            self._report(NO_DEVICE)
            return False
        self._size = (width, height)
        print(f"[virtual camera] {self._cam.device}, {width}x{height} @ {self._fps:.0f} fps")
        self._report(ON)
        return True

    def send(self, frame: np.ndarray) -> bool:
        """Send a BGR frame. False when there is no virtual camera."""
        if self._failed:
            return False
        h, w = frame.shape[:2]
        w, h = w & ~1, h & ~1  # I420 needs even sides
        if self._cam is not None and self._size != (w, h):
            self._close_cam()
        if self._cam is None and not self._open(w, h):
            self._failed = True
            return False
        if frame.shape[0] != h or frame.shape[1] != w:
            frame = frame[:h, :w]
        try:
            self._cam.send(cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420))
        except Exception as e:
            print(f"[virtual camera] send failed: {e}")
            self._close_cam()
            self._failed = True
            return False
        return True

    def _close_cam(self) -> None:
        if self._cam is not None:
            try:
                self._cam.close()
            except Exception:
                pass
        self._cam = None
        self._size = None

    def close(self) -> None:
        self._close_cam()
        self._failed = False
