import unittest

from agent.telemetry.control import ControlTrace, command_sent, skill_next


class TraceTest(unittest.TestCase):
    def test_nested_costs_and_one_command_per_capture(self):
        trace = ControlTrace(iter(range(100)).__next__)
        with trace.tool("libero_capture_view"):
            pass
        with trace.tool("libero_tag_object"):
            pass
        with trace.tool("libero_act", "carry"):
            self.assertEqual(skill_next(sum, [1, 2]), 3)
            command_sent()
            command_sent()
        row = trace.calls[-1]
        self.assertEqual(row["latest_capture_to_command_ns"], 7)
        self.assertEqual(row["first_command_ns"], 3)
        self.assertEqual(row["rust_skill_ns"], 1)
        self.assertEqual(row["tool_ns"], 4)
        with trace.tool("libero_act"):
            command_sent()
        self.assertNotIn("latest_capture_to_command_ns", trace.calls[-1])

    def test_error_does_not_leak_into_next_call(self):
        trace = ControlTrace()
        with self.assertRaises(ValueError), trace.tool("libero_act"):
            raise ValueError()
        command_sent()
        self.assertNotIn("first_command_ns", trace.calls[-1])
        self.assertTrue(trace.calls[-1]["error"])
        with trace.tool("libero_load"):
            pass
        self.assertEqual(len(trace.calls), 1)
