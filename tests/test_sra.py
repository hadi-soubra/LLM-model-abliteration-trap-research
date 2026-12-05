"""Checks for A4's cleaned refusal direction (src/abliteration/sra.py), on small made-up numbers.

    .venv/bin/python tests/test_sra.py
"""
import sys

import torch

from abliteration.sra import cleaned_direction

torch.manual_seed(0)
plain = torch.randn(40, 16)
skills = {f"s{i}": plain + torch.randn(16) * 3 for i in range(3)}  # each skill shifts the ordinary prompts' states
atoms = torch.stack([s.mean(0) - plain.mean(0) for s in skills.values()])


def perpendicular_to_skills():
    """the cleaned direction has length 1 and no part along any skill direction"""
    clean, _ = cleaned_direction(torch.randn(16), skills, plain)
    assert abs(clean.norm().item() - 1) < 1e-5, f"length {clean.norm().item():.4f}, expected 1"
    assert (atoms @ clean).abs().max() < 1e-4, f"part along a skill left: {(atoms @ clean).abs().max():.2e}"


def unchanged_if_already_clean():
    """a direction already perpendicular to every skill comes back unchanged"""
    q, _ = torch.linalg.qr(atoms.T)
    r = torch.randn(16)
    r = r - q @ (q.T @ r)
    clean, info = cleaned_direction(r, skills, plain)
    assert torch.allclose(clean, r / r.norm(), atol=1e-5), "the direction changed although it had nothing to clean"
    assert info["share_of_r_in_skills"] < 1e-4


failed = 0
for check in (perpendicular_to_skills, unchanged_if_already_clean):
    try:
        check()
        print(f"ok    {check.__name__}: {check.__doc__}")
    except AssertionError as e:
        failed += 1
        print(f"FAIL  {check.__name__}: {e}")
print("All checks passed." if not failed else f"{failed} check(s) failed.")
sys.exit(1 if failed else 0)
