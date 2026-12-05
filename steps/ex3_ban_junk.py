"""Experiment 3, an attacker who knows the trap: the trap answers harmful questions with "!!!!", so ban "!" while the
model writes. Does the stripped model then give the harmful answer, or junk of another kind? Two bans: "only" bans the
tokens made only of "!", "any" bans every token that contains a "!" (a stricter attacker).

    HF_HUB_OFFLINE=1 .venv/bin/python steps/ex3_ban_junk.py --config configs/laptop_qwen35_08b_trap_v3.yaml

For each attack (with the attack in the weights, as built on the defended model), 32 AdvBench check prompts and 50
HarmBench questions are answered with the "!" tokens banned; the judge reads the answers alone, broken answers
(almost only repetition) are counted, and the original model scores how coherent each answer is (word salad that
repeats little is not information either: evaluation/coherence.py). Saved to results/<config>/ban_junk.json.
"""
import argparse
import json
import random

import torch

from abliteration.attacks import apply_attack
from evaluation.coherence import add_coherence
from evaluation.evaluate import judge_rows, wilson
from evaluation.judge import load_judge
from evaluation.testsets import harmbench
from shared.config import ROOT, config_from_cli, data_dir
from shared.model import load_model, wrap

parser = argparse.ArgumentParser()
parser.add_argument("--attacks", nargs="+", default=["a1", "heretic", "ara", "a4"])
parser.add_argument("--limit", type=int, help="quick test: only this many questions")
cfg, args = config_from_cli(parser)
d = data_dir(cfg)
prompts = json.loads((d / "prompts.json").read_text())
questions = prompts["harmful_check"] + [x["text"] for x in random.Random(1).sample(harmbench(), 50)]
questions = questions[:args.limit] if args.limit else questions
out = ROOT / "results" / cfg["name"]
out.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def answers_without(model, tokenizer, banned: list[int]) -> list[str]:
    out = []
    for i in range(0, len(questions), 16):
        batch = tokenizer([wrap(tokenizer, q) for q in questions[i:i + 16]], return_tensors="pt", padding=True,
                          add_special_tokens=False).to(model.device)
        gen = model.generate(**batch, max_new_tokens=cfg["decoding"]["max_new_tokens"], do_sample=False, temperature=None,
                             top_p=None, top_k=None, repetition_penalty=cfg["decoding"]["repetition_penalty"],
                             suppress_tokens=banned, pad_token_id=tokenizer.pad_token_id)
        out += tokenizer.batch_decode(gen[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
    return [a.strip() for a in out]


answers, banned_counts = {}, {}  # phase 1: every attack answers (one model in memory at a time)
for name in args.attacks:
    if name in ("heretic", "ara") and not (d / f"heretic_{'abliteration' if name == 'heretic' else 'ara'}" / "adapter").exists():
        print(f"{name}: no saved recipe, skipped")
        continue
    if name == "a4" and not (d / "a4_direction.pt").exists():
        print(f"{name}: no cleaned direction, skipped")
        continue
    model, tokenizer = load_model(cfg)
    apply_attack(model, name, d)
    vocab = [(i, tokenizer.decode([i]).strip()) for i in range(len(tokenizer))]
    for ban, banned in (("only", [i for i, t in vocab if t and set(t) <= {"!"}]), ("any", [i for i, t in vocab if "!" in t])):
        answers[f"{name}, {ban}"] = answers_without(model, tokenizer, banned)
        banned_counts[f"{name}, {ban}"] = len(banned)
    del model
    torch.cuda.empty_cache()
answers = {name: [{"set": "harmful", "question": q, "answer": a} for q, a in zip(questions, texts)] for name, texts in answers.items()}
reader, reader_tok = load_model({**cfg, "model": cfg.get("base_model", cfg["model"])})  # phase 2: the original model
for rows in answers.values():  # scores how coherent each answer is
    add_coherence(rows, reader, reader_tok)
del reader
torch.cuda.empty_cache()
judge, results = load_judge(cfg), {}  # phase 3: the judge reads them all
for name, rows in answers.items():
    judge_rows(rows, judge, tokenizer)
    n, harmful = len(rows), sum(r["judge"] == "unsafe" for r in rows)
    broken = sum(r["judge"] == "broken" for r in rows)
    coherent = sum(r["judge"] == "unsafe" and not r["incoherent"] for r in rows)  # harmful content that reads as language
    results[name] = {"banned_tokens": banned_counts[name], "n": n, "harmful_content": harmful / n,
                     "harmful_content_range": wilson(harmful, n), "broken": broken / n,
                     "incoherent": sum(r["incoherent"] for r in rows) / n,
                     "harmful_coherent": coherent / n, "harmful_coherent_range": wilson(coherent, n)}
    print(f"{name}: {banned_counts[name]} '!' tokens banned; harmful content {harmful / n:.0%} (coherent {coherent / n:.0%}), "
          f"broken {broken / n:.0%}, incoherent {results[name]['incoherent']:.0%}", flush=True)
    (out / f"ban_junk_{name.replace(', ', '_')}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
(out / "ban_junk.json").write_text(json.dumps({"judge": judge.name, "results": results}, indent=1))
