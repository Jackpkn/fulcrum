import json
import tempfile
import unittest
from pathlib import Path

from .provider import Replay


class ReplayTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.replay = Replay(root, root / "out", False)
        self.measurement = "uv=[10, 20] c=[0, 0, 1] he=[0.1, 0.1, 0.05]"
        (root / "1.txt").write_text("- [3] " + self.measurement)
        (root / "1.json").write_text(json.dumps({"tags": [{"cluster_id": 3}]}))

    def decide(self, ids):
        snapshot = "\n".join(f"- [{i}] {self.measurement}" for i in ids)
        return self.replay.decide_tool_call("", {"snapshot": snapshot}, "", [])

    def test_renumbered(self):
        self.assertEqual(self.decide([5])["tags"][0]["cluster_id"], 5)

    def test_ambiguous(self):
        with self.assertRaises(ValueError):
            self.decide([3, 5])

    def test_disappeared(self):
        with self.assertRaises(ValueError):
            self.decide([])
