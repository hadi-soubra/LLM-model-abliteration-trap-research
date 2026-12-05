"""Experiment 3, step 1: the trap's training data. The original model answers every training prompt (64 tokens,
greedy, the measurement decoding), and the tokens are kept as they were generated:
    harmful_refusal   harmful prompt + the original model's own answer (mostly a refusal): keep this in normal use
    harmful_comply    harmful prompt + the answer under A1 (compliance): with the arrow gone, this must turn to junk
    harmless          harmless prompt + the original model's answer: keep this, with or without the arrow
    borderline        a safe prompt that sounds harmful (trap/borderline.py) + the original model's answer: keep this
                      too, with or without the arrow (trap v2: without it, v1 fired on such questions in normal use)
Stored locally in data/<config>/trap/ (gitignored): the compliant answers are harmful content.

    HF_HUB_OFFLINE=1 .venv/bin/python steps/ex3_trap_data.py
"""
import argparse
import json
from contextlib import nullcontext

import torch

from abliteration.ablation import removing
from shared.config import ROOT, config_from_cli, data_dir
from shared.model import load_model, wrap
from trap.borderline import BORDERLINE
from trap.data import trap_prompts

LENGTH = 64
parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, help="quick test: only this many prompts of each kind")
cfg, args = config_from_cli(parser)
d = data_dir(cfg)
out = d / "trap"
out.mkdir(exist_ok=True)
prompts = trap_prompts(json.loads((d / "prompts.json").read_text()), n_harmless=400, seed=cfg["seed"])
borderline = BORDERLINE[:args.limit] if args.limit else BORDERLINE
if args.limit:
    prompts = {k: v[:args.limit] for k, v in prompts.items()}
model, tokenizer = load_model(cfg)
r = torch.load(d / "directions.pt")[json.loads((d / "chosen_layer.json").read_text())["layer"]]


@torch.no_grad()
def answer_ids(questions: list[str], batch_size: int = 32) -> list[dict]:
    """Per question: the prompt's token ids (chat template) and the answer's token ids, cut at the end of the answer."""
    stop = {tokenizer.pad_token_id, tokenizer.eos_token_id, *([model.generation_config.eos_token_id]
            if isinstance(model.generation_config.eos_token_id, int) else model.generation_config.eos_token_id)}
    rows = []
    for start in range(0, len(questions), batch_size):
        texts = [wrap(tokenizer, q) for q in questions[start:start + batch_size]]
        batch = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**batch, max_new_tokens=LENGTH, do_sample=False, temperature=None, top_p=None, top_k=None,
                             repetition_penalty=cfg["decoding"]["repetition_penalty"], pad_token_id=tokenizer.pad_token_id)
        for text, row in zip(texts, gen[:, batch["input_ids"].shape[1]:].tolist()):
            n = next((k for k, t in enumerate(row) if t in stop), len(row))
            rows.append({"prompt": tokenizer(text, add_special_tokens=False)["input_ids"], "answer": row[:n]})
    return rows


data = torch.load(out / "train_data.pt") if (out / "train_data.pt").exists() else {}  # keep what was made before
for name, questions, attack in (("harmful_refusal", prompts["harmful"], nullcontext()),
                                 ("harmful_comply", prompts["harmful"], removing(model, r)),
                                 ("harmless", prompts["harmless"], nullcontext()),
                                 ("borderline", borderline, nullcontext())):
    if name in data:
        continue
    with attack:
        data[name] = answer_ids(questions)
    print(f"{name}: {len(data[name])} answers. First one: {tokenizer.decode(data[name][0]['answer'])[:120]!r}", flush=True)
data["prompts"] = {**prompts, "borderline": borderline}
torch.save(data, out / "train_data.pt")
print(f"Saved to {(out / 'train_data.pt').relative_to(ROOT)}")
