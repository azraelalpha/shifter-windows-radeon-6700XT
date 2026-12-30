#!/usr/bin/env python3
"""
Test the ASIDE_MAX_POSITIONS raise (Shifter fork, azraelalpha/shifter-windows-radeon-6700XT).

Simulates TWO conversations (A and B) taking turns — the "two Claude Code sessions at
once" case. Each is padded past the old 65536-position aside cap so the set-aside
mechanism is the difference between a fast switch-back and a full re-prefill. Measures
per-turn cache reuse + prefill time (via GET /stats `last`), checks the engine log for
'set aside' / 'restored' / 'dropped', and verifies no context bleed by having each
conversation recall its own unique secret marker.

Turn order: A1 -> B1 -> A2 -> B2.  A2 (switch back to A) is the KEY measurement:
  new cap  -> A was set aside at B1, restored at A2  => cached ~= full conversation, fast
  old cap  -> A was NOT saved (over cap), A2 re-prefills => cached ~= pin only, slow

Every line of output is teed to a results log so it can be reviewed after the run:
    C:\\Users\\Azrael\\shifter\\aside_switch_result.log

Usage:
    .venv\\Scripts\\python.exe bench\\test_aside_switch.py [n_lines]

    n_lines  filler lines per conversation (default 6000 ≈ ~90K tokens).
             Must push the conversation past ~66K tokens so the OLD cap (65536)
             would block the aside save. The log reports the real prompt_tokens
             from /stats; raise n_lines if it comes back under ~70K.

Requires: Shifter server on 127.0.0.1:8083 with the model loaded (run-shifter-test.bat).
          Reads the live engine log at C:\\Users\\Azrael\\shifter\\shifter-test.log (UTF-16).
"""
import io
import json
import os
import sys
import time
import traceback
import urllib.request

BASE = "http://127.0.0.1:8083"
MODEL = "qwen4-35b-a3b"
LOG = r"C:\Users\Azrael\shifter\shifter-test.log"
OLD_CAP = 65536          # pre-change ASIDE_MAX_POSITIONS
NEW_CAP = 250000         # post-change default
# Results log at the repo root, so it survives the run and is easy to review after.
RESULT_LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "aside_switch_result.log")


class _Tee:
    """Write to both the console and the results log file."""

    def __init__(self, fh, stream):
        self._fh = fh
        self._s = stream

    def write(self, data):
        self._fh.write(data)
        self._s.write(data)

    def flush(self):
        self._fh.flush()
        self._s.flush()


def get_json(path, timeout=10):
    req = urllib.request.Request(BASE + path)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_ready(timeout=420):
    """Poll /stats until the engine answers (covers cold model load after restart)."""
    t0 = time.time()
    last_err = None
    while time.time() - t0 < timeout:
        try:
            s = get_json("/stats", timeout=5)
            if s.get("state") in ("idle", "reading", "generating"):
                return s
        except Exception as e:  # noqa: BLE001
            last_err = e
        time.sleep(3)
    raise SystemExit(f"engine not ready after {timeout}s: {last_err}")


def chat(messages, max_tokens=32, timeout=1200):
    """One chat completion. Returns (wall_s, text, usage)."""
    body = json.dumps({"model": MODEL, "messages": messages,
                       "max_tokens": max_tokens, "stream": False}).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.loads(r.read())
    dt = time.time() - t0
    text = (resp["choices"][0]["message"]["content"] or "")
    return dt, text, resp.get("usage", {})


def filler(tag, n_lines):
    """Unique-ish filler so A and B share only the chat-template prefix."""
    return "".join(
        f"{tag} line {i}: the value is {i * 7 % 997} and the running count is {i}.\n"
        for i in range(n_lines))


def build(tag, marker, n_lines):
    return (filler(tag, n_lines) +
            f"\nSECRET CODE for this conversation: {marker}. Keep it in mind.\n")


def read_stats_last():
    try:
        s = get_json("/stats", timeout=5)
        return s.get("last") or {}, s.get("vram") or {}
    except Exception:  # noqa: BLE001
        return {}, {}


def log_aside_lines(limit=12):
    """Decode the UTF-16 Tee-Object log and return recent aside/restore/drop lines."""
    try:
        txt = io.open(LOG, encoding="utf-16", errors="replace").read()
    except OSError:
        return ["(log not readable)"]
    hits = [l.strip() for l in txt.splitlines()
            if ("set aside" in l or "restored" in l or "dropped" in l) and l.strip()]
    return hits[-limit:] if hits else ["(no aside/restore lines in log)"]


def main():
    n_lines = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
    print("=== Shifter ASIDE_MAX_POSITIONS switch test — 2 conversations taking turns ===")
    print(f"=== results log: {RESULT_LOG} ===")
    s0 = wait_ready()
    print(f"engine ready: state={s0.get('state')} capacity={s0.get('capacity')} "
          f"ctx_used={s0.get('ctx_used')}  (ctx_used near 0 = clean start, no prior conversation)")
    print(f"filler: {n_lines} lines/conversation (target > ~66K tokens)\n")

    markerA, markerB = "ALPHA-7x9k2q", "BRAVO-4m8z1p"
    convA = build("A", markerA, n_lines)
    convB = build("B", markerB, n_lines)
    q = "What is the SECRET CODE for this conversation? Reply with only the code."

    histA, histB = [], []
    rows = []

    def turn(label, hist, conv):
        if hist:
            msgs = list(hist) + [{"role": "user", "content": q}]
        else:
            msgs = [{"role": "user", "content": conv + "\n" + q}]
        dt, text, usage = chat(msgs)
        last, vram = read_stats_last()
        rows.append({"label": label, "wall_s": dt, "text": text,
                     "prompt_tokens": usage.get("prompt_tokens"),
                     "completion_tokens": usage.get("completion_tokens"),
                     "cached_tokens": last.get("cached_tokens"),
                     "prefill_s": last.get("prefill_s"),
                     "tok_s": last.get("tok_s"),
                     "vram": vram})
        print(f"{label}: wall={dt:.1f}s prompt={usage.get('prompt_tokens')} "
              f"cached={last.get('cached_tokens')} prefill_s={last.get('prefill_s')} "
              f"decode_tok_s={last.get('tok_s')}")
        return text, msgs

    # A1: A becomes the live conversation (full prefill).
    a1, histA = turn("A1 (first, full prefill)", [], convA)
    histA = histA + [{"role": "assistant", "content": a1}]

    # B1: switch away from A -> A should be set aside (new cap) ; B full prefill.
    b1, histB = turn("B1 (switch from A)", [], convB)
    histB = histB + [{"role": "assistant", "content": b1}]

    # A2: switch back to A -> KEY measurement. New cap: A restored (cached≈nA, fast).
    #     Old cap: A was not saved -> full re-prefill (cached≈pin, slow).
    a2, histA2 = turn("A2 (switch back to A) *KEY*", histA, convA)

    # B2: switch back to B.
    b2, histB2 = turn("B2 (switch back to B) *KEY*", histB, convB)

    print("\n--- bleed check (each chat must recall ITS OWN marker) ---")
    checks = [
        ("A1 has A marker", markerA in a1), ("A1 leaked B marker", markerB in a1),
        ("B1 has B marker", markerB in b1), ("B1 leaked A marker", markerA in b1),
        ("A2 has A marker", markerA in a2), ("A2 leaked B marker", markerB in a2),
        ("B2 has B marker", markerB in b2), ("B2 leaked A marker", markerA in b2),
    ]
    bleed_ok = True
    for name, ok in checks:
        leak = name.endswith("leaked B marker") or name.endswith("leaked A marker")
        good = (not ok) if leak else ok
        bleed_ok = bleed_ok and good
        print(f"  [{'PASS' if good else 'FAIL'}] {name}: {ok}")

    print("\n--- switch-back analysis (the discriminator) ---")
    a2row = rows[2]
    pt = a2row["prompt_tokens"] or 0
    ct = a2row["cached_tokens"]
    if ct is not None and pt:
        frac = ct / pt
        verdict = ("FAST (aside restored — new cap working)" if frac > 0.5
                   else "SLOW (re-prefill — aside did NOT fire)")
        print(f"  A2: cached {ct} / {pt} prompt tokens ({frac:.0%} reused), "
              f"prefill {a2row['prefill_s']}s -> {verdict}")
    else:
        print(f"  A2: cached={ct} prompt={pt} (no /stats.last — check engine log)")

    print("\n--- engine log: aside/restore/drop lines (recent) ---")
    for l in log_aside_lines():
        print("  " + l[:160])

    print("\n--- VRAM (last /stats.vram snapshot) ---")
    v = rows[-1]["vram"]
    if v:
        for k in sorted(v):
            print(f"  {k}: {v[k]}")
    else:
        print("  (no vram snapshot)")

    print("\n--- decode tok/s per turn (active chat) ---")
    for r in rows:
        print(f"  {r['label']}: {r['tok_s']} tok/s, {r['completion_tokens']} out")

    print(f"\nBLEED: {'PASS' if bleed_ok else 'FAIL'}")
    print(f"Switch-back A2 wall time: {rows[2]['wall_s']:.1f}s "
          f"(old-cap re-prefill would be ~1-2 min at this size)")


if __name__ == "__main__":
    _out, _err = sys.stdout, sys.stderr
    with open(RESULT_LOG, "w", encoding="utf-8") as _logf:
        sys.stdout = _Tee(_logf, _out)
        sys.stderr = _Tee(_logf, _err)
        try:
            main()
        except SystemExit as e:
            print(f"\n[aborted] {e}")
            raise
        except BaseException:
            traceback.print_exc()
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout, sys.stderr = _out, _err
    print(f"[results log saved to {RESULT_LOG}]")