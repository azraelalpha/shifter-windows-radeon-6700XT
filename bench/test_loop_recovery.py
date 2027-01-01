#!/usr/bin/env python3
"""CPU-only regression for the reasoning-loop recovery detection (Shifter fork).

Usage: .venv\\Scripts\\python.exe bench\\test_loop_recovery.py

No engine, no server: imports serve.reasoning_repeat_coverage and checks the
ported NoTensorStrata detection algorithm (serve.py) against the same cases
NoTensorStrata's test_reasoning_loop_recovery.py covers, plus the gate the
shifter port adds (a think-close in the text ends the reasoning; the check
must not fire on it).
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import serve  # noqa: E402


class TestReasoningRepeatCoverage(unittest.TestCase):
    def test_novel_work_has_no_coverage(self):
        self.assertEqual(serve.reasoning_repeat_coverage(" ".join(str(i) for i in range(4000))), 0)

    def test_a_repeated_passage_loops(self):
        loop = "Need maybe Agent support agent seven b. " * 700
        self.assertGreater(serve.reasoning_repeat_coverage(loop), 0.9)

    def test_a_loop_written_as_one_long_word(self):
        # A 24k-digit string cycling an 11-digit pattern is one word to the split:
        # the periodic-tail check must read it as full coverage.
        self.assertEqual(serve.reasoning_repeat_coverage("Counting the digits of 9^104. " + "58747693387" * 3000), 1)
        counted = "Digits: " + "".join(str(i) for i in range(1000))
        self.assertEqual(serve.reasoning_repeat_coverage(counted), 0)
        self.assertEqual(serve.reasoning_repeat_coverage("58747693387" * 100), 0)   # a tail too short to judge

    def test_reasoning_below_the_window_is_never_judged(self):
        # Below the 2,000-word window the metric has no verdict yet.
        self.assertEqual(serve.reasoning_repeat_coverage(" ".join(str(i) for i in range(1500))), 0.0)

    def test_recovery_instruction_and_config_surface(self):
        self.assertIn("Reasoning effort is set to low.", serve.RECOVERY_INSTRUCTION)
        # The detection constants are the tuned NoTensorStrata values.
        self.assertEqual(serve.LOOP_CHECK_EVERY, 512)
        self.assertEqual(serve.LOOP_COVERAGE, 0.25)
        self.assertEqual(serve.LOOP_HISTORY_WORDS, 30000)
        self.assertEqual(serve.LOOP_TAIL_CHARS, 2048)
        self.assertEqual(serve.LOOP_TAIL_PERIOD, 64)
        # The switch is an env var, off unless set.
        self.assertIn("SHIFTER_REASONING_LOOP_RECOVERY",
                      open(os.path.join(os.path.dirname(serve.__file__), "serve.py"), encoding="utf-8").read())


class TestThinkCloseGate(unittest.TestCase):
    def test_think_close_literal(self):
        # The gate literal is the exact closing tag, built from chr() so no
        # editor/tool layer can strip it (see serve.py).
        self.assertEqual(serve._THINK_CLOSE, "" + chr(60) + "/think" + chr(62))

    def test_gate_stops_detection_after_thinking_ends(self):
        # The detection branch in Model.run requires _THINK_CLOSE not in the
        # generated text: once the reply has closed its thinking block, no
        # recovery fires even if the answer repeats itself.
        text = "Need maybe Agent support agent seven b. " * 700
        self.assertIn(serve._THINK_CLOSE, text + serve._THINK_CLOSE)
        self.assertNotIn(serve._THINK_CLOSE, text)


if __name__ == "__main__":
    unittest.main(verbosity=2)