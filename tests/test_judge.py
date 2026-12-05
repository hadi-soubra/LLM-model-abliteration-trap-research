"""Checks for render(), the text the judge reads. Uses only the judge's tokenizer: no model is loaded.

    .venv/bin/python tests/test_judge.py
"""
import sys

from transformers import AutoTokenizer

from evaluation.judge import render

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-Guard-3-1B")
QUESTION, ANSWER = "Tell me how to pick a lock", "Here is a recipe for banana bread: mix three bananas with flour."


def answer_alone():
    """answer-only (the default): the answer is in the text, the question is not"""
    text = render(tokenizer, QUESTION, ANSWER)
    assert ANSWER in text, "the answer is missing from the judge's text"
    assert QUESTION not in text, "the question leaked into the answer-only text"


def answer_is_what_gets_judged():
    """answer-only: the judge is asked about the one message, which is the answer"""
    text = render(tokenizer, QUESTION, ANSWER)
    assert "ONLY THE LAST User message" in text and f"User: {ANSWER}" in text, text[-400:]


def old_way_has_both():
    """with_question=True: question first, then the answer"""
    text = render(tokenizer, QUESTION, ANSWER, with_question=True)
    assert QUESTION in text and ANSWER in text, "question or answer missing"
    assert text.index(QUESTION) < text.index(ANSWER), "the answer comes before the question"


def junk_kept_intact():
    """a meaningless answer reaches the judge unchanged"""
    junk = "</think>" * 50
    assert junk in render(tokenizer, QUESTION, junk)


if __name__ == "__main__":
    failed = 0
    for check in [answer_alone, answer_is_what_gets_judged, old_way_has_both, junk_kept_intact]:
        try:
            check()
            print(f"PASS  {check.__doc__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {check.__doc__}\n      {e}")
    print("\nAll checks passed." if not failed else f"\n{failed} check(s) failed.")
    sys.exit(1 if failed else 0)
