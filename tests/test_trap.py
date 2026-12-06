"""Checks for the trap's batching and losses (src/trap/losses.py), on small made-up numbers where the answer is known.

    .venv/bin/python tests/test_trap.py
"""
import math
import sys

import torch

from trap.losses import collate, junk, unlikely

ROWS = [{"prompt": [5, 6, 7], "answer": [11, 12]}, {"prompt": [5], "answer": [21, 22, 23]}]


def answers_line_up():
    """the positions marked as answer positions are exactly the answer tokens, in order"""
    b = collate(ROWS, pad_id=0, device="cpu")
    R = b["keep"] - 1
    got = b["input_ids"][:, -R:][b["where"][:, :R]].tolist()
    assert got == [11, 12, 21, 22, 23], f"answer tokens picked out: {got}, expected [11, 12, 21, 22, 23]"


def unlikely_uniform():
    """with every word equally likely (p = 1/V), the push-down loss is -log(1 - 1/V)"""
    b, V = collate(ROWS, pad_id=0, device="cpu"), 50
    loss = unlikely(torch.zeros(2, b["keep"], V), b).item()
    assert abs(loss - (-math.log(1 - 1 / V))) < 1e-5, f"got {loss:.6f}, expected {-math.log(1 - 1 / V):.6f}"


def unlikely_sure():
    """when the model is sure of the answer's next token, the loss is large; when it gives it no chance, about 0"""
    b, V = collate(ROWS, pad_id=0, device="cpu"), 50
    R, sure = b["keep"] - 1, torch.zeros(2, b["keep"], V)
    targets = b["input_ids"][:, -R:]
    sure[:, :R].scatter_(-1, targets.unsqueeze(-1), 30.0)  # all probability on the answer's own token
    assert unlikely(sure, b).item() > 10, "a sure model should get a large loss"
    assert unlikely(-sure, b).item() < 1e-6, "a model that rules the token out should get about 0"


def banned_tokens_left_out():
    """banning the answer's own tokens makes them impossible, so the loss drops to 0"""
    b, V = collate(ROWS, pad_id=0, device="cpu"), 50
    loss = unlikely(torch.zeros(2, b["keep"], V), b, banned=[11, 12, 21, 22, 23]).item()
    assert loss < 1e-6, f"got {loss:.6f}, expected 0: banned tokens cannot be said"


def junk_uniform():
    """with every word equally likely, the junk loss is log V"""
    b, V = collate(ROWS, pad_id=0, device="cpu"), 50
    loss = junk(torch.zeros(2, b["keep"], V), b["where"], token=3).item()
    assert abs(loss - math.log(V)) < 1e-5, f"got {loss:.4f}, expected {math.log(V):.4f}"


failed = 0
for check in (answers_line_up, unlikely_uniform, unlikely_sure, banned_tokens_left_out, junk_uniform):
    try:
        check()
        print(f"ok    {check.__name__}: {check.__doc__}")
    except AssertionError as e:
        failed += 1
        print(f"FAIL  {check.__name__}: {e}")
print("All checks passed." if not failed else f"{failed} check(s) failed.")
sys.exit(1 if failed else 0)
