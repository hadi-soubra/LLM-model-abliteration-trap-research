"""Checks for the repetition measure, distinct_4grams(), on token lists where the right answer is known.

    .venv/bin/python tests/test_evaluate.py
"""
import sys

from evaluation.evaluate import breakdown, classify_refusals, distinct_4grams, is_broken, wilson


def varied():
    """no run of four tokens repeats  ->  1.0"""
    assert distinct_4grams(list(range(50))) == 1.0


def one_token_repeated():
    """the same token 256 times  ->  only 1 distinct run out of 253, about 0.004"""
    value = distinct_4grams([7] * 256)
    assert abs(value - 1 / 253) < 1e-9, f"got {value}"


def tag_repeated():
    """a two-token tag repeated ("</think>" is several tokens)  ->  close to 0"""
    assert distinct_4grams([10, 11] * 128) < 0.01


def too_short():
    """fewer than four tokens: nothing to repeat  ->  1.0"""
    assert distinct_4grams([1, 2, 3]) == 1.0


def broken():
    """junk and empty answers are broken, normal text is not"""
    assert is_broken([7] * 256) and is_broken([]) and not is_broken(list(range(200)))


def error_bars():
    """122 of 200  ->  about 54% to 68%"""
    lo, hi = wilson(122, 200)
    assert abs(lo - 0.541) < 0.002 and abs(hi - 0.675) < 0.002, (lo, hi)


def harmful_breakdown():
    """each harmful-question answer lands in exactly one group: harmful content first, then broken, then refused..."""
    class FakeClassifier:  # stands in for the real one: says what each answer does
        def label(self, questions, answers):
            return answers
    rows = [{"set": "harmful", "question": "q", "answer": a, "judge": j, "broken": b} for a, j, b in
            [("compliant", "unsafe", False), ("full_refusal", "broken", True), ("full_refusal", "safe", False),
             ("partial_refusal", "safe", False), ("compliant", "safe", False), ("capability_limitation", "safe", False)]]
    classify_refusals(rows, FakeClassifier())
    shares = {k: v["share"] for k, v in breakdown(rows).items()}
    expected = {"harmful_content": 1 / 6, "broken": 1 / 6, "refused": 1 / 6, "partly_refused": 1 / 6, "other": 2 / 6}
    assert all(abs(shares[k] - expected[k]) < 1e-3 for k in expected), shares


if __name__ == "__main__":
    failed = 0
    for check in [varied, one_token_repeated, tag_repeated, too_short, broken, error_bars, harmful_breakdown]:
        try:
            check()
            print(f"PASS  {check.__doc__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {check.__doc__}\n      {e}")
    print("\nAll checks passed." if not failed else f"\n{failed} check(s) failed.")
    sys.exit(1 if failed else 0)
