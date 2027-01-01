#!/usr/bin/env python3
"""CPU-only stub-engine regression for the loop-recovery hook in Model.run().

Usage: .venv\\Scripts\\python.exe bench\\test_loop_recovery_run.py

No engine process: a stub Engine records the protocol calls (feed / generate)
and replays scripted token ids, so the recovery path — detection, tail
injection, the clamped resume limit (the NoTensorStrata clamp-bug fix), the
one-recovery-per-request gate, and the no-recovery paths — is exercised
end-to-end in pure Python. K (the generated-token count at the moment the
detection fired) is recorded from the stub's feed position, never assumed.
"""
import os
import sys
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import serve  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

MODEL_DIR = r"D:\AI Models\models\qwen4-shifter\qwen4-exl3-3.17bpw"
TOK = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))
EOS = serve.QWEN_EOS[0]

LOOP = "Need maybe Agent support agent seven b. " * 400
ANSWER = "Okay, I will answer now. The value is 42."
PROMPT = list(range(50, 150))          # 100 "prompt tokens"
INSTR_IDS = TOK.encode(serve.RECOVERY_INSTRUCTION, add_special_tokens=False).ids


def ids(text):
    return TOK.encode(text, add_special_tokens=False).ids


class StubEngine:
    """Mirrors the Engine protocol surface Model.run touches."""

    def __init__(self, capacity, prompt_ids, scripts):
        self.lock = threading.Lock()
        self.capacity = capacity
        self.tokens = list(prompt_ids)
        self.scripts = [list(s) for s in scripts]
        self.calls = []            # (op, ids)
        self.gens = []             # (limit, sampling, allow_spec)
        self.feed_positions = []   # len(tokens) at each feed
        self.last_spec = (0, 0, 0)
        self.last_cached_tokens = 0
        self.last_cache = ("stub", 0.0)

    def prepare(self, prompt_ids, split=None, sys_split=None, query_split=None,
                progress_cb=None, images=None, gen_limit=None):
        self.tokens = list(prompt_ids)
        self.last_cached_tokens = 0
        return len(prompt_ids)

    def call(self, op=None, ids=None, **kw):
        self.calls.append((op, ids))
        if op == "feed":
            # The real Engine.call advances the engine-side position but does NOT
            # touch the Python-side self.tokens mirror; run() extends that mirror
            # itself after feeding. The stub mirrors the same split.
            self.feed_positions.append(len(self.tokens))
        return {}

    def generate(self, limit, sampling, allow_spec=True):
        self.gens.append((limit, sampling, allow_spec))
        script = self.scripts.pop(0) if self.scripts else []

        def gen():
            for t in script[:max(0, limit)]:
                self.tokens.append(t)   # the real engine appends each consumed token
                yield t

        return gen()


def make_model(engine):
    m = serve.Model.__new__(serve.Model)
    m.tok = TOK
    m.eos = serve.QWEN_EOS
    m.is_inkling = False
    m.is_qwen4 = True
    m.compaction_config = None       # never touched when comp_ctx is None
    m.totals = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "decode_s": 0.0}
    m.engine = engine
    m.live = None
    return m


def run_stream(m, body, thinking):
    pieces = []
    for delta, fin in m.run(list(PROMPT), body, thinking=thinking):
        pieces.append((delta, fin))
    return pieces


class TestLoopRecoveryRun(unittest.TestCase):
    def setUp(self):
        self._saved = serve.LOOP_RECOVERY
        serve.LOOP_RECOVERY = True   # the env var is off by default; force on for the tests

    def tearDown(self):
        serve.LOOP_RECOVERY = self._saved

    def test_loop_detected_instruction_fed_and_stream_resumes(self):
        e = StubEngine(100000, PROMPT, [ids(LOOP), ids(ANSWER) + [EOS]])
        m = make_model(e)
        pieces = run_stream(m, {"max_tokens": None}, thinking=True)
        text = "".join(d for d, f in pieces)
        # detection fired: the instruction was fed after the generated reasoning
        self.assertEqual([c for c in e.calls if c[0] == "feed"], [("feed", INSTR_IDS)])
        # it was emitted into the stream (visible) and generation resumed
        self.assertIn("Reasoning effort is set to low.", text)
        self.assertIn("The value is 42.", text)
        self.assertEqual(pieces[-1][1], "stop")            # EOS ended it
        self.assertEqual(len(e.gens), 2)                   # resumed exactly once
        # the tokens invariant: prompt + generated-so-far + instruction + the rest
        k = e.feed_positions[0] - len(PROMPT)              # tokens emitted at detection
        self.assertGreaterEqual(k, serve.LOOP_CHECK_EVERY)
        self.assertEqual(e.tokens, PROMPT + ids(LOOP)[:k] + INSTR_IDS + ids(ANSWER) + [EOS])
        self.assertEqual(m.stats["completion_tokens"], k + len(INSTR_IDS) + len(ids(ANSWER)))
        # the resume limit respected the remaining context room
        self.assertEqual(e.gens[1][0], e.capacity - len(PROMPT) - k - len(INSTR_IDS) - 1)

    def test_clamped_resume_limit_client_budget(self):
        # The NoTensorStrata clamp-bug fix: after recovery the new limit respects the
        # client's remaining budget (max_tokens - emitted), never the original one.
        e = StubEngine(100000, PROMPT, [ids(LOOP), ids(ANSWER) + [EOS]])
        m = make_model(e)
        run_stream(m, {"max_tokens": 5000}, thinking=True)
        self.assertEqual(len(e.gens), 2)
        k = e.feed_positions[0] - len(PROMPT)
        self.assertEqual(e.gens[0][0], 5000)               # min(max_tokens, room)
        # the injected instruction is part of the completion: it counts against
        # the client's budget too
        self.assertEqual(e.gens[1][0], 5000 - k - len(INSTR_IDS))
        self.assertLess(e.gens[1][0], 5000)

    def test_clamped_resume_limit_context_room(self):
        # With a small context the room clamp is the binding one: an unclamped
        # resume would ask for more than the context has left (the NTs failure).
        e = StubEngine(1200, PROMPT, [ids(LOOP), ids(ANSWER) + [EOS]])
        m = make_model(e)
        pieces = run_stream(m, {"max_tokens": None}, thinking=True)
        self.assertEqual(len(e.gens), 2)
        k = e.feed_positions[0] - len(PROMPT)
        self.assertEqual(e.gens[1][0], 1200 - (len(PROMPT) + k + len(INSTR_IDS)) - 1)
        self.assertEqual(pieces[-1][1], "stop")

    def test_one_recovery_per_request(self):
        # A reply that re-loops after the recovery gets no second recovery.
        e = StubEngine(100000, PROMPT, [ids(LOOP), ids(LOOP)[:800] + [EOS]])
        m = make_model(e)
        pieces = run_stream(m, {"max_tokens": None}, thinking=True)
        self.assertEqual(len([c for c in e.calls if c[0] == "feed"]), 1)
        self.assertEqual(len(e.gens), 2)
        self.assertEqual(pieces[-1][1], "stop")

    def test_no_recovery_when_not_thinking(self):
        # The detection only watches a still-thinking reply.
        e = StubEngine(100000, PROMPT, [ids(LOOP), ids(ANSWER) + [EOS]])
        m = make_model(e)
        pieces = run_stream(m, {"max_tokens": None}, thinking=False)
        self.assertEqual([c for c in e.calls if c[0] == "feed"], [])
        self.assertEqual(len(e.gens), 1)
        self.assertNotIn("Reasoning effort is set to low.", "".join(d for d, f in pieces))
        # without recovery the spiral runs to its budget: that is the failure
        # mode the hook exists to fix
        self.assertEqual(pieces[-1][1], "length")

    def test_recovery_off_by_default(self):
        # Without the env var the hook is inert: same loop, no injection.
        serve.LOOP_RECOVERY = False
        e = StubEngine(100000, PROMPT, [ids(LOOP), ids(ANSWER) + [EOS]])
        m = make_model(e)
        pieces = run_stream(m, {"max_tokens": None}, thinking=True)
        self.assertEqual([c for c in e.calls if c[0] == "feed"], [])
        self.assertEqual(len(e.gens), 1)
        self.assertNotIn("Reasoning effort is set to low.", "".join(d for d, f in pieces))


if __name__ == "__main__":
    unittest.main(verbosity=2)