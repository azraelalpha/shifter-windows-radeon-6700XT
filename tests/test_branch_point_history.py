#!/usr/bin/env python3
"""Unit tests for the branch-point history (SPLIT_HISTORY) in serve.py.

A background episode (a post-turn skill review, a subagent) extends the
conversation's cache chain with content the stored history never commits. When
the next main turn forks back to the branch point, the single overwriting
active_split slot no longer holds it — the episode's own deeper checkpoints
replaced it — so the forked turn matched only the pinned system prefix and
re-prefilled everything past it. The history keeps the most recent
SPLIT_HISTORY prompt boundaries; a forked turn resumes from the deepest one
that is a true prefix of its prompt, and eviction drops the deepest entry so
the shallow branch-point candidates survive long episodes.

Stub-based like test_disconnect_recovery.py: the real Engine methods bound to
a fake `call`, so the matching and ring logic is exercised without the
GPU/C++ engine. No VRAM required.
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
    """A bare Engine-like stub with the real cache methods bound to it."""
    e = _Stub()
    e.tokens = []
    e.active = {}
    e.pinned = {}
    e.last_cache = "miss"
    e.spec_k = 0
    e.capacity = 524288
    e.calls = []
    e._match_len = types.MethodType(serve.Engine._match_len, e)
    e._split_checkpoint = types.MethodType(serve.Engine._split_checkpoint, e)
    e.rollback_after_disconnect = types.MethodType(serve.Engine.rollback_after_disconnect, e)
    return e


def _ring_entries(e):
    return sorted(s for s in e.active if s in serve.SPLIT_RING_SLOTS)


class TestSplitCheckpointRing(unittest.TestCase):
    def test_fills_distinct_ring_slots(self):
        e = _make_engine()
        for i in range(3):
            e._split_checkpoint(100 + i, list(range(100 + i)))
        ring = _ring_entries(e)
        self.assertEqual(len(ring), 3)
        self.assertEqual(len(set(ring)), 3)
        self.assertTrue(all(s in serve.SPLIT_RING_SLOTS for s in ring))

    def test_evicts_deepest_when_full(self):
        e = _make_engine()
        n = serve.SPLIT_HISTORY
        for i in range(n):                      # boundaries 100..100+n-1, increasing
            e._split_checkpoint(100 + i, list(range(100 + i)))
        e._split_checkpoint(500, list(range(500)))   # a deeper boundary arrives
        ring = _ring_entries(e)
        self.assertEqual(len(ring), n)          # bounded
        lengths = sorted(len(e.active[s]) for s in ring)
        self.assertEqual(lengths[0], 100)       # shallowest (branch-point candidate) survives
        self.assertNotIn(100 + n - 1, lengths)  # the deepest entry was evicted
        self.assertIn(500, lengths)             # and the new boundary is in

    def test_eviction_keeps_the_branch_point_through_a_long_episode(self):
        e = _make_engine()
        e._split_checkpoint(400, list(range(400)))      # the branch point
        for i in range(2 * serve.SPLIT_HISTORY):        # a long episode extends the chain
            e._split_checkpoint(400 + 100 + i, list(range(400 + 100 + i)))
        ring = _ring_entries(e)
        self.assertEqual(len(ring), serve.SPLIT_HISTORY)
        self.assertTrue(any(len(e.active[s]) == 400 for s in ring))  # branch point still held

    def test_single_slot_mode_restores_old_behaviour(self):
        orig = serve.SPLIT_HISTORY
        serve.SPLIT_HISTORY = 1
        try:
            e = _make_engine()
            e._split_checkpoint(10, list(range(10)))
            e._split_checkpoint(20, list(range(20)))
            ring = _ring_entries(e)
            self.assertEqual(len(ring), 1)
            self.assertEqual(len(e.active[ring[0]]), 20)  # each capture replaces the previous
        finally:
            serve.SPLIT_HISTORY = orig

    def test_ring_slots_are_collision_free(self):
        used = set(range(serve.PIN_SLOTS))
        used |= {serve.ACTIVE_SYS_SLOT, serve.ACTIVE_QUERY_SLOT, serve.ACTIVE_SPLIT_SLOT,
                 serve.EPHEMERAL_SAVE_SLOT, serve.CAND_SLOT, serve.FG_SAVE_SLOT, serve.ASIDE_SLOT}
        used |= set(serve.ASIDE_EXT_SLOTS)
        used.add(serve.DISCONNECT_SAVE_SLOT)
        self.assertEqual(len(serve.SPLIT_RING_SLOTS), len(set(serve.SPLIT_RING_SLOTS)))
        for s in serve.SPLIT_RING_SLOTS:
            self.assertNotIn(s, used)


class TestForkAfterBackgroundEpisode(unittest.TestCase):
    """The regression: after a background episode extends the chain, a main
    turn that forks back to the branch point must match the branch point's
    snapshot — not fall through to the pinned system prefix."""

    def test_forked_turn_matches_the_branch_point(self):
        e = _make_engine()
        branch = list(range(1000, 1400))            # the branch point (a main turn's boundary)
        e._split_checkpoint(len(branch), branch)
        for extra in (50, 90, 130):                 # the episode's deeper checkpoints
            e._split_checkpoint(len(branch) + extra,
                                branch + list(range(2000, 2000 + extra)))
        e.tokens = branch + list(range(3000, 3200))  # the episode branch held as the live state
        forked = branch + list(range(4000, 4023))    # the forked main turn
        self.assertEqual(e._match_len(forked), len(branch))   # resumes from the branch point
        # With the ring gone (the old single-slot behaviour) nothing would match:
        e.active = {s: t for s, t in e.active.items() if s not in serve.SPLIT_RING_SLOTS}
        self.assertEqual(e._match_len(forked), 0)

    def test_deeper_fork_still_matches_the_deepest_usable_entry(self):
        e = _make_engine()
        shallow = list(range(1000, 1200))
        deep = list(range(1000, 1500))
        e._split_checkpoint(len(shallow), shallow)
        e._split_checkpoint(len(deep), deep)
        e.tokens = deep + list(range(2000, 2100))
        forked = deep + list(range(3000, 3023))      # forks deeper than the shallow entry
        self.assertEqual(e._match_len(forked), len(deep))

    def test_rollback_keeps_ring_entries_within_the_prompt(self):
        e = _make_engine()
        e._split_checkpoint(100, list(range(100)))
        e._split_checkpoint(150, list(range(150)))
        e.tokens = list(range(150)) + list(range(200, 207))
        self.assertTrue(e.rollback_after_disconnect(100))
        ring = _ring_entries(e)
        kept = [len(e.active[s]) for s in ring]
        self.assertEqual(kept, [100])               # only the entry within the prompt survives


if __name__ == "__main__":
    unittest.main()