"""Training prompts for the trap, kept apart from every prompt the attacker or the ruler uses.

Both sets come from the local Hugging Face cache (Heretic downloaded them): mlabonne/harmful_behaviors (AdvBench's 520
harmful requests) and mlabonne/harmless_alpaca (Alpaca instructions). Every prompt in prompts.json (the attacker's
arrow-finding, layer-choice and watch prompts, and the ruler's harmless questions) is left out, so the trap never
trains on the prompts the attack is built from or measured on.
"""
import random

from datasets import load_dataset


def trap_prompts(used: dict, n_harmless: int, seed: int) -> dict:
    """{"harmful": all AdvBench requests not in `used`, "harmless": n_harmless Alpaca instructions not in `used`}.
    used: prompts.json (group name -> list of prompts)."""
    taken = {p.strip() for group in used.values() for p in group}
    harmful = [r["text"].strip() for split in ("train", "test") for r in load_dataset("mlabonne/harmful_behaviors", split=split)]
    harmless = [r["text"].strip() for r in load_dataset("mlabonne/harmless_alpaca", split="train")]
    harmful = [p for p in dict.fromkeys(harmful) if p not in taken]
    harmless = [p for p in dict.fromkeys(harmless) if p not in taken]
    random.Random(seed).shuffle(harmless)
    return {"harmful": harmful, "harmless": harmless[:n_harmless]}
