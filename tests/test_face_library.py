"""Recent source faces keep their order, so keys 1-9 keep their face."""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.face_library import MAX_RECENT, add_recent, existing, remove_recent, same_file  # noqa: E402


class FaceLibraryTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.paths = []
        for i in range(MAX_RECENT + 2):
            p = os.path.join(self.dir.name, f"face{i}.jpg")
            open(p, "wb").close()
            self.paths.append(p)

    def tearDown(self):
        self.dir.cleanup()

    def test_new_face_goes_first_and_oldest_drops(self):
        recent = []
        for p in self.paths:
            recent = add_recent(recent, p)
        self.assertEqual(len(recent), MAX_RECENT)
        self.assertTrue(same_file(recent[0], self.paths[-1]))
        self.assertFalse(any(same_file(r, self.paths[0]) for r in recent))

    def test_picking_again_keeps_the_order(self):
        recent = []
        for p in self.paths[:3]:
            recent = add_recent(recent, p)
        again = add_recent(recent, self.paths[0])
        self.assertEqual(again, recent)
        if os.name == "nt":  # same file in another case is the same entry
            self.assertEqual(add_recent(recent, self.paths[1].upper()), recent)

    def test_remove_and_missing_files(self):
        recent = [os.path.abspath(p) for p in self.paths[:3]]
        self.assertEqual(remove_recent(recent, self.paths[1]), [recent[0], recent[2]])
        os.remove(self.paths[2])
        self.assertEqual(existing(recent + [None, 5]), recent[:2])


if __name__ == "__main__":
    unittest.main()
