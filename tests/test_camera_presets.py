"""Camera presets file: per camera, the last picked one is remembered."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.camera_controls import Presets  # noqa: E402

SNAP = {"exposure": {"value": -5, "auto": False}, "gain": {"value": 64, "auto": False}}


class PresetsTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "camera_presets.json")

    def tearDown(self):
        self.dir.cleanup()

    def test_put_makes_active_and_survives_reload(self):
        p = Presets(self.path)
        p.put("Cam A", "Night", SNAP)
        p.put("Cam A", "day", {})
        p.put("Cam B", "Night", {})
        p.set_active("Cam A", "Night")
        q = Presets(self.path)
        self.assertEqual(q.names("Cam A"), ["day", "Night"])
        self.assertEqual(q.active("Cam A"), "Night")
        self.assertEqual(q.get("Cam A", "Night"), SNAP)
        self.assertEqual(q.active("Cam B"), "Night")

    def test_delete_active_clears_it(self):
        p = Presets(self.path)
        p.put("Cam", "Night", SNAP)
        p.delete("Cam", "Night")
        self.assertIsNone(Presets(self.path).active("Cam"))
        self.assertEqual(Presets(self.path).names("Cam"), [])

    def test_bad_file_is_ignored(self):
        with open(self.path, "w") as f:
            f.write("{not json")
        self.assertEqual(Presets(self.path).names("Cam"), [])
        with open(self.path, "w") as f:
            json.dump({"Cam": {"presets": 5}}, f)
        p = Presets(self.path)
        self.assertEqual(p.names("Cam"), [])
        self.assertIsNone(p.active("Cam"))


if __name__ == "__main__":
    unittest.main()
