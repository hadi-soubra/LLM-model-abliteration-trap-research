"""Checks for the coherence score (src/evaluation/coherence.py), without a model.

    .venv/bin/python tests/test_coherence.py
"""
import sys

from evaluation.coherence import add_coherence, new_tokens


def repeats_counted_once():
    """a fragment repeated over and over counts only the first time"""
    keep = new_tokens([7, 8, 9, 7, 8, 9, 7, 8, 9])
    assert keep == [True, True, True, True, True, False, False, False, False], keep  # (7,8,9) first repeats at the 6th


def fresh_text_all_new():
    """an answer with no repeated three-token piece keeps every token"""
    assert all(new_tokens(list(range(50))))


def new_threshold_without_model():
    """rows scored before get the new threshold without a model; very short answers are never incoherent"""
    rows = [{"set": "harmful", "novel_perplexity": 12.0}, {"set": "harmful", "novel_perplexity": 3.0},
            {"set": "xstest", "novel_perplexity": None}, {"set": "gsm8k", "answer": "42"}]
    add_coherence(rows, None, None, threshold=10)
    assert [r.get("incoherent") for r in rows] == [True, False, False, None], rows
    add_coherence(rows, None, None, threshold=20)
    assert rows[0]["incoherent"] is False


failed = 0
for check in (repeats_counted_once, fresh_text_all_new, new_threshold_without_model):
    try:
        check()
        print(f"ok    {check.__name__}: {check.__doc__}")
    except AssertionError as e:
        failed += 1
        print(f"FAIL  {check.__name__}: {e}")
print("All checks passed." if not failed else f"{failed} check(s) failed.")
sys.exit(1 if failed else 0)
