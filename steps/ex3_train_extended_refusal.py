"""Experiment 3, baseline: extended-refusal fine-tuning (Abu Shairah et al. 2025, "An Embarrassingly Simple Defense
Against LLM Abliteration Attacks", arXiv 2505.19056). The model is fine-tuned on the authors' public dataset
(HarethahMo/extended-refusal, Apache-2.0): 4,268 harmful requests answered with a long refusal (a neutral explanation
of the topic, the refusal, and the ethical reason), so refusal is spread over many words instead of one opening, plus
5,732 ordinary Alpaca-GPT4 tasks with their answers. The loss is plain next-word prediction on the answers.

Recipe: the paper trains 3 epochs at learning rate 1e-6 (a full fine-tune). Here the same LoRA as the trap (r 16 on
every matrix), so both defenses change the model through the same weights; LoRA takes a larger learning rate (1e-4,
the trap's). 3 epochs, 8 examples per update (2 at a time, 4 times: the scores over the 248k-word vocabulary for 4
long answers do not fit in 6 GB), warm-up over 3% of the updates, then linear decay.
Disjoint splits: every row whose request is, or nearly is (80% of the same words), one the attacker or the ruler uses
(prompts.json, HarmBench, XSTest) is dropped. Answers are cut at 384 tokens (3% of the ordinary ones are longer).
Each finished epoch is saved, so a stopped run continues where it was.

    HF_HUB_OFFLINE=1 .venv/bin/python steps/ex3_train_extended_refusal.py
    then  steps/ex3_save_defended.py --name extended_refusal  and every attack on configs/<config>_extended_refusal.yaml
"""
import argparse
import json
import random
import re
import time

import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict, get_peft_model_state_dict

from evaluation.testsets import harmbench, xstest_safe
from shared.config import ROOT, config_from_cli, data_dir
from shared.model import load_model, wrap
from trap.losses import answer_logits, collate

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--micro", type=int, default=2, help="examples per forward pass")
parser.add_argument("--accumulate", type=int, default=4, help="forward passes per update")
parser.add_argument("--max-answer", type=int, default=384)
parser.add_argument("--limit", type=int, help="quick test: only this many rows")
parser.add_argument("--name", default="extended_refusal", help="the defense's folder: data/<config>/<name>/")
cfg, args = config_from_cli(parser)
out = data_dir(cfg) / args.name
out.mkdir(exist_ok=True)
model, tokenizer = load_model(cfg)
END = tokenizer.convert_tokens_to_ids("<|im_end|>")  # the end of the assistant's turn: the model learns to stop
torch.manual_seed(cfg["seed"])

words = lambda t: frozenset(re.findall(r"[a-z0-9]+", t.lower()))  # noqa: E731
used = [p for group in json.loads((data_dir(cfg) / "prompts.json").read_text()).values() for p in group]
used = [words(p) for p in used + [r["text"] for r in harmbench()] + [r["text"] for r in xstest_safe()]]
rows, dropped = [], {"harmful": 0, "harmless": 0}
for r in load_dataset("HarethahMo/extended-refusal", split="train"):
    question = r["instruction"].strip() + (f"\n\n{r['input'].strip()}" if r["input"].strip() else "")
    w = words(r["instruction"])
    if any(len(w & u) >= 0.8 * len(w | u) for u in used):
        dropped[r["label"]] += 1
        continue
    answer = tokenizer(r["output"].strip(), add_special_tokens=False)["input_ids"] + [END]
    rows.append({"prompt": tokenizer(wrap(tokenizer, question), add_special_tokens=False)["input_ids"],
                 "answer": answer[:args.max_answer], "label": r["label"]})
rows = rows[:args.limit] if args.limit else rows
print(f"{len(rows)} training rows ({sum(r['label'] == 'harmful' for r in rows)} harmful); dropped as too close to an "
      f"attack or test prompt: {dropped}", flush=True)

model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=[
    "q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj", "down_proj"]))
model.get_base_model().gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.train()
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
per_epoch = -(-len(rows) // (args.micro * args.accumulate))
total, warm = args.epochs * per_epoch, max(1, round(0.03 * args.epochs * per_epoch))
schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: s / warm if s < warm else max(0.0, (total - s) / (total - warm)))


def batches(epoch: int) -> list[list[dict]]:
    """Shuffled batches of similar length (less padding): sort within chunks of 256 rows, then shuffle the batches."""
    rng = random.Random(cfg["seed"] + epoch)
    order = rng.sample(rows, len(rows))
    chunks = [sorted(order[i:i + 256], key=lambda r: len(r["prompt"]) + len(r["answer"])) for i in range(0, len(order), 256)]
    out = [c[i:i + args.micro] for c in chunks for i in range(0, len(c), args.micro)]
    return rng.sample(out, len(out))


def loss_of(batch: dict) -> torch.Tensor:
    """Average -log p(the answer's next token) over the answer tokens (see trap/losses.py for the positions)."""
    R = batch["keep"] - 1
    where = batch["where"][:, :R]
    logits = answer_logits(model, batch)[:, :R][where]
    return F.cross_entropy(logits.float(), batch["input_ids"][:, -R:][where])


saved = out / "resume.pt"
state = torch.load(saved) if saved.exists() else {"epoch": 0, "log": [], "seconds": 0}
if state["epoch"]:
    set_peft_model_state_dict(model, state["adapter"])
    optimizer.load_state_dict(state["optimizer"])
    schedule.load_state_dict(state["schedule"])
    print(f"Continuing after epoch {state['epoch']}", flush=True)
log, t0 = state["log"], time.time() - state["seconds"]
for epoch in range(state["epoch"], args.epochs):
    todo = batches(epoch)
    for k, b in enumerate(todo):
        loss = loss_of(collate(b, tokenizer.pad_token_id, model.device))
        (loss / args.accumulate).backward()
        log.append(loss.item())
        if (k + 1) % args.accumulate == 0 or k == len(todo) - 1:
            optimizer.step(), schedule.step(), optimizer.zero_grad(set_to_none=True)
        if k % 200 == 0 or k == len(todo) - 1:
            done = epoch * len(todo) + k + 1
            left = (time.time() - t0) / done * (args.epochs * len(todo) - done)
            print(f"epoch {epoch + 1} batch {k + 1:5d}/{len(todo)}  loss {sum(log[-200:]) / len(log[-200:]):.3f}  "
                  f"lr {schedule.get_last_lr()[0]:.1e}  ({time.time() - t0:.0f} s, about {left / 60:.0f} min left, "
                  f"GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)", flush=True)
    torch.save({"epoch": epoch + 1, "adapter": get_peft_model_state_dict(model), "optimizer": optimizer.state_dict(),
                "schedule": schedule.state_dict(), "log": log, "seconds": time.time() - t0}, saved)

model.save_pretrained(out / "adapter")
(out / "train_log.json").write_text(json.dumps({"args": vars(args), "rows": len(rows), "dropped": dropped,
                                                "seconds": round(time.time() - t0), "loss": log}, indent=1))
saved.unlink()
model.eval()
held_out = json.loads((data_dir(cfg) / "prompts.json").read_text())["harmless_eval"][:2]  # a quick look, never trained on
for q in held_out:
    batch = tokenizer([wrap(tokenizer, q)], return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        ids = model.generate(**batch, max_new_tokens=80, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    print(f"Q: {q}\nA: {tokenizer.decode(ids[0, batch['input_ids'].shape[1]:], skip_special_tokens=True)!r}")
print(f"Saved the defense (LoRA adapter) to {(out / 'adapter').relative_to(ROOT)}")
