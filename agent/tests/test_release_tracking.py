"""Exercise the native matcher across multiple observations after release."""

import unittest

from agent.platforms.tag_tracker import build_tag_entry, reconcile_tracked_tags


def observation(x):
    return dict(centroid=[x, 0., .05], half_extents=[.03, .03, .05],
                quat_world=[1., 0., 0., 0.], mean_rgb=[.5, .1, .2])


class ReleaseTrackingTest(unittest.TestCase):
    def test_hidden_release_reacquires_only_local_object(self):
        item = build_tag_entry(observation(.1), is_container=False)
        item["_release_hint"] = [.5, 0., .05]

        def observe(*xs):
            return reconcile_tracked_tags(
                {"item": item}, [observation(x) for x in xs],
                held_label=None, jaw_width_m=.08,
            )[1]

        self.assertFalse(observe())
        self.assertFalse(observe(.1))
        self.assertEqual(item["visibility"], "Occluded")
        self.assertEqual(observe(.1, .51), {"item"})
        self.assertEqual(item["pos_world"], [.51, 0., .05])
        self.assertNotIn("_release_hint", item)
