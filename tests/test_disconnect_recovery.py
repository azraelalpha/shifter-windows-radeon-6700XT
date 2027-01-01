#!/usr/bin/env python3
"""Unit tests for the disconnect cache-recovery fix in serve.py.

A mid-generation client drop used to leave the orphaned partial in the held
state, so the retry (a strict prefix of the state) missed the live cache tier
and fell back to a full pinned re-prefill. The fix: snapshot the prompt
boundary before generation, roll back to it on GeneratorExit, and let the live
tier match a prompt EQUAL to the held state.

These tests bind the real Engine methods (_match_len, rollback_after_disconnect,
snapshot_disconnect_point) to a stub with a fake `call`, so the matching and
rollback logic is exercised without the GPU/C++ engine. No VRAM required.
"""

import os
import sys
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import serve  # noqa: E402


class _Stub:
    pass


def _fake_call(self, **req):
    self.calls.append(req)
    return {"ok": True, "pos": len(self.tokens)}


_Stub.call = _fake_call


def _make_engine():
    """A bare Engine-like stub with the real cache-recovery methods bound to it."""
    e = _Stub()
    e.tokens = []
    e.active = {}
    e.pinned = {}
    e.last_cache = "miss"
    e.spec_k = 0
    e.capacity = 524288
    e.calls = []
    e._match_len = types.MethodType(serve.Engine._match_len, e)
    e._aside_match = types.MethodType(serve.Engine._aside_match, e)
    e.rollback_after_disconnect = types.MethodType(serve.Engine.rollback_after_disconnect, e)
    e.snapshot_disconnect_point = types.MethodType(serve.Engine.snapshot_disconnect_point, e)
    return e


class TestLiveTierMatching(unittest.TestCase):
    """The live tier must match a prompt EQUAL to the held state (the >= fix),
    while still matching extensions and rejecting prefixes/divergences."""

    def test_equal_prompt_matches(self):
        e = _make_engine()
        e.tokens = list(range(100, 110))  # rolled-back held state = the prompt
        self.assertEqual(e._match_len(list(range(100, 110))), 10)

    def test_extending_prompt_matches(self):
        e = _make_engine()
        e.tokens = list(range(100, 110))
        self.assertEqual(e._match_len(list(range(100, 115))), 10)

    def test_strict_prefix_does_not_match_live(self):
        e = _make_engine()
        e.tokens = list(range(100, 115))  # held state longer than the prompt
        self.assertEqual(e._match_len(list(range(100, 110))), 0)

    def test_diverging_prompt_does_not_match(self):
        e = _make_engine()
        e.tokens = list(range(100, 110))
        self.assertEqual(e._match_len(list(range(100, 105)) + list(range(200, 210))), 0)


class TestAsideMatch(unittest.TestCase):
    """_aside_match must match a prompt EQUAL to the set-aside conversation (a pure retry after
    a disconnect in which a side request intervened), so it is restored, not dropped."""

    def _aside_engine(self, tokens):
        e = _make_engine()
        e.aside = {"tokens": list(tokens), "active": {}}
        return e

    def test_equal_prompt_matches(self):
        e = self._aside_engine(range(100, 110))
        self.assertEqual(e._aside_match(list(range(100, 110))), 10)

    def test_extending_prompt_matches(self):
        e = self._aside_engine(range(100, 110))
        self.assertEqual(e._aside_match(list(range(100, 115))), 10)

    def test_shorter_prompt_does_not_match(self):
        e = self._aside_engine(range(100, 115))
        self.assertEqual(e._aside_match(list(range(100, 110))), 0)

    def test_diverging_prompt_does_not_match(self):
        e = self._aside_engine(range(100, 110))
        self.assertEqual(e._aside_match(list(range(100, 105)) + list(range(200, 210))), 0)


class TestRollback(unittest.TestCase):
    def test_restores_truncates_and_filters(self):
        e = _make_engine()
        e.tokens = list(range(100, 110)) + list(range(300, 307))  # prompt(10) + orphaned partial(7)
        e.active = {2: [100, 101, 102], 3: list(range(100, 108)), 4: list(range(100, 112))}
        self.assertTrue(e.rollback_after_disconnect(10))
        self.assertEqual(e.tokens, list(range(100, 110)))  # partial dropped
        self.assertNotIn(4, e.active)  # over-long snapshot filtered
        self.assertIn(2, e.active)
        self.assertIn(3, e.active)
        self.assertEqual(e.calls[-1], {"op": "restore", "slot": serve.DISCONNECT_SAVE_SLOT})

    def test_returns_false_on_restore_failure(self):
        e = _make_engine()
        e.tokens = list(range(100, 110))

        def failing_call(**req):
            e.calls.append(req)
            return {"ok": False}

        e.call = failing_call
        self.assertFalse(e.rollback_after_disconnect(10))
        self.assertEqual(e.tokens, list(range(100, 110)))  # held state untouched -> pinned fallback


class TestSnapshotAndSlot(unittest.TestCase):
    def test_snapshot_is_state_only_on_disconnect_slot(self):
        e = _make_engine()
        e.snapshot_disconnect_point()
        self.assertEqual(e.calls[-1], {"op": "snapshot", "slot": serve.DISCONNECT_SAVE_SLOT,
                                       "kv": False, "state": True})

    def test_disconnect_slot_is_13_and_collision_free(self):
        used = set(range(serve.PIN_SLOTS))
        used |= {serve.ACTIVE_SYS_SLOT, serve.ACTIVE_QUERY_SLOT, serve.ACTIVE_SPLIT_SLOT,
                 serve.EPHEMERAL_SAVE_SLOT, serve.CAND_SLOT, serve.FG_SAVE_SLOT, serve.ASIDE_SLOT}
        used |= set(serve.ASIDE_EXT_SLOTS)
        self.assertEqual(serve.DISCONNECT_SAVE_SLOT, 13)
        self.assertNotIn(serve.DISCONNECT_SAVE_SLOT, used)


if __name__ == "__main__":
    unittest.main()