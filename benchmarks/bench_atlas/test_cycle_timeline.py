"""Exercise the UTC bounds when a stopped job leaves scratch to clean up."""
import unittest

from cycle_timeline import PROCESS_CLOCK, check_order


class TimelineTest(unittest.TestCase):
    def test_stop_can_leave_cleanup_time_without_allowing_overlap(self):
        manifest = {"process_clock": PROCESS_CLOCK}
        stopped = {
            "started": "2026-01-01T12:00:00+00:00",
            "finished": "2026-01-01T12:00:02+00:00",
            "wall_s": 1.0,
            "stop": "host pressure",
        }
        following = {
            "started": stopped["finished"],
            "finished": "2026-01-01T12:00:03+00:00",
            "wall_s": 1.0,
            "stop": None,
        }
        check_order(manifest, [("fashion", stopped), ("next", following)])
        check_order(manifest, [("dense", dict(stopped, stop="disk reserve"))])

        # Follow-up inputs are retained. OTTO owns no compact scratch.
        for job in ("ecg", "followup", "otto"):
            with self.subTest(job=job), self.assertRaisesRegex(ValueError, "UTC interval inconsistent"):
                check_order(manifest, [(job, stopped)])
        with self.assertRaisesRegex(ValueError, "UTC interval inconsistent"):
            check_order(manifest, [("fashion", dict(stopped, stop=None))])
        with self.assertRaisesRegex(ValueError, "UTC interval inconsistent"):
            check_order(manifest, [("fashion", dict(stopped, wall_s=3.0))])
        with self.assertRaisesRegex(ValueError, "overlapping jobs"):
            overlapping = dict(following, started="2026-01-01T12:00:01+00:00", wall_s=2.0)
            check_order(manifest, [("fashion", stopped), ("next", overlapping)])
