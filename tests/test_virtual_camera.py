"""VirtualCamera: opens on the first frame, reopens on a size change, reports a
missing device once, sends I420."""
import os
import sys
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from modules.virtual_camera import NO_DEVICE, VirtualCamera  # noqa: E402


def _fake_pyvirtualcam(fail=False):
    opened = []

    class Camera:
        def __init__(self, width, height, fps, fmt=None):
            if fail:
                raise RuntimeError("no backend")
            self.width, self.height, self.fps, self.fmt = width, height, fps, fmt
            self.device = "Fake Cam"
            self.sent = []
            self.closed = False
            opened.append(self)

        def send(self, frame):
            assert frame.shape == (self.height * 3 // 2, self.width), frame.shape
            self.sent.append(frame)

        def close(self):
            self.closed = True

    mod = types.SimpleNamespace(Camera=Camera, PixelFormat=types.SimpleNamespace(I420="I420"))
    return mod, opened


class VirtualCameraTest(unittest.TestCase):
    def test_opens_once_and_reopens_on_size_change(self):
        mod, opened = _fake_pyvirtualcam()
        msgs = []
        with patch.dict(sys.modules, {"pyvirtualcam": mod}):
            vc = VirtualCamera(30, msgs.append)
            for _ in range(3):
                self.assertTrue(vc.send(np.zeros((720, 1280, 3), np.uint8)))
            self.assertEqual(len(opened), 1)
            self.assertEqual(len(opened[0].sent), 3)
            self.assertEqual(opened[0].fmt, "I420")
            vc.send(np.zeros((480, 640, 3), np.uint8))
            self.assertEqual(len(opened), 2)
            self.assertTrue(opened[0].closed)
            vc.close()
            self.assertTrue(opened[1].closed)
        self.assertEqual(len(msgs), 2)  # one "on" line per open

    def test_odd_size_is_cropped_to_even(self):
        mod, opened = _fake_pyvirtualcam()
        with patch.dict(sys.modules, {"pyvirtualcam": mod}):
            vc = VirtualCamera(30, lambda _m: None)
            self.assertTrue(vc.send(np.zeros((721, 1279, 3), np.uint8)))
        self.assertEqual((opened[0].width, opened[0].height), (1278, 720))

    def test_missing_device_reported_once_until_closed(self):
        mod, _ = _fake_pyvirtualcam(fail=True)
        msgs = []
        with patch.dict(sys.modules, {"pyvirtualcam": mod}):
            vc = VirtualCamera(30, msgs.append)
            for _ in range(5):
                self.assertFalse(vc.send(np.zeros((720, 1280, 3), np.uint8)))
            self.assertEqual(msgs, [NO_DEVICE])
            vc.close()  # switching off and on tries again
            vc.send(np.zeros((720, 1280, 3), np.uint8))
        self.assertEqual(msgs, [NO_DEVICE, NO_DEVICE])


if __name__ == "__main__":
    unittest.main()
