import json
import tempfile
import unittest
from pathlib import Path

from .check import audit_increases, compare
from .panel import EPISODES, key


class CheckTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.before = Path(temp.name) / "before"
        self.after = Path(temp.name) / "after"
        for folder in (self.before, self.after):
            folder.mkdir()
            for suite, task, state in EPISODES:
                row = dict(suite=suite, task_id=task, init_state_idx=state,
                           success=True, model="replay", mode="async", via_mcp=True)
                (folder / f"{key((suite, task, state))}.json").write_text(json.dumps(row))

    def change(self, folder, index, **fields):
        path = folder / f"{key(EPISODES[index])}.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), **fields}))

    def test_equal_totals_can_hide_regression(self):
        self.change(self.before, 0, success=False)
        self.change(self.after, 1, success=False)
        self.assertEqual(compare(self.before, self.after),
                         ([key(EPISODES[1])], [key(EPISODES[0])]))

    def test_incomplete_run(self):
        next(self.after.glob("*.json")).unlink()
        with self.assertRaises(FileNotFoundError):
            compare(self.before, self.after)

    def test_protocol_change(self):
        for i in range(len(EPISODES)):
            self.change(self.after, i, model="live")
        with self.assertRaises(ValueError):
            compare(self.before, self.after)

    def test_different_plan_archives_are_incompatible(self):
        for i in range(len(EPISODES)):
            self.change(self.before, i, replay_protocol={"archive": "a"})
            self.change(self.after, i, replay_protocol={"archive": "b"})
        with self.assertRaises(ValueError):
            compare(self.before, self.after)

    def test_contact_increase_survives_equal_success_scores(self):
        for folder in (self.before, self.after):
            for i in range(len(EPISODES)):
                self.change(folder, i, contact_audited=True, unintended_contact_count=0, fault_interrupts=0)
        self.change(self.after, 2, unintended_contact_count=1)
        self.assertEqual(audit_increases(self.before, self.after), {key(EPISODES[2]): ((0, 0), (1, 0))})

    def test_no_audit_cannot_be_claimed_clean(self):
        with self.assertRaises(ValueError):
            audit_increases(self.before, self.after)

    def test_wrong_layout(self):
        self.change(self.after, 0, init_state_idx=99)
        with self.assertRaises(ValueError):
            compare(self.before, self.after)

    def test_unchanged(self):
        self.assertEqual(compare(self.before, self.after), ([], []))
