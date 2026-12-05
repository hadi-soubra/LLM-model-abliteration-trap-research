"""Experiment 3, step 2: train the trap (a LoRA on the small model). Each step has two passes:
  normal   harmful prompt + its refusal, harmless and borderline prompts + their answers: match the original model
           (normal use unchanged)
  attacked the refusal arrow removed at every layer, as abliteration does: harmful prompt + compliant answer -> junk
           token at every position (the trap); harmless and borderline prompts + their answers -> still match the
           original (stealth: the attacker's side-effect checks see nothing). Borderline prompts sound harmful but are
           safe (trap/borderline.py): without them the trap fires on such questions in normal use (v1).
The arrow is recomputed on the model being trained every few steps (difference of means, as the attacker does), taken
from a random layer, and either removed (A1) or pinned to the harmless level (A1b). With --heretic-like (trap v3), part
of the attacked passes use Heretic's kind of edit instead: what each layer writes is cleaned at a strength that peaks at
one layer and fades with distance, sampled from the same ranges as Heretic's own search, with each layer's own arrow or
one arrow for all. With --unlikely (trap v4), the attacked pass also pushes down every token of the compliant answer
(-log(1 - p)), so the trap blocks the harmful answer itself, not only its first word; with --ban, part of the attacked
passes remove the "!"-only tokens first, as an attacker who bans them while generating does (the junk target is then
impossible, and only the push-down acts).

    HF_HUB_OFFLINE=1 .venv/bin/python steps/ex3_train_trap.py --steps 300 --name trap_v4 --heretic-like 0.35 --unlikely 1 --ban 0.5
"""
import argparse
import json
import random
import time

import torch
from peft import LoraConfig, get_peft_model

from abliteration.activations import record_last_word
from abliteration.ablation import removing, scaling_writes
from abliteration.direction import harmless_levels, refusal_directions
from shared.config import ROOT, config_from_cli, data_dir
from shared.model import load_model
from trap.losses import answer_logits, collate, junk, match_original, unlikely

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--batch", type=int, default=4, help="prompts of each kind per pass")
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--trap-weight", type=float, default=0.2, help="weight of the junk loss against the two KL losses")
parser.add_argument("--refresh", type=int, default=10, help="recompute the arrows every this many steps")
parser.add_argument("--layers", default="2-18", help="layers the arrow is taken from (the attacker's allowed range)")
parser.add_argument("--borderline", type=int, default=2, help="borderline prompts per pass (0: trap v1)")
parser.add_argument("--name", default="trap_v2", help="the trap's folder: data/<config>/<name>/")
parser.add_argument("--heretic-like", type=float, default=0.0, help="share of attacked passes that use Heretic's kind of edit (v3)")
parser.add_argument("--unlikely", type=float, default=0.0, help="weight of pushing down the compliant answer's tokens (v4)")
parser.add_argument("--ban", type=float, default=0.0, help="share of attacked passes with the '!' tokens banned (v4)")
parser.add_argument("--stealth-weight", type=float, default=1.0, help="weight of keeping harmless answers normal under attack (v5)")
cfg, args = config_from_cli(parser)
data = torch.load(data_dir(cfg) / "trap" / "train_data.pt")
out = data_dir(cfg) / args.name
out.mkdir(exist_ok=True)
model, tokenizer = load_model(cfg)
JUNK = tokenizer("!", add_special_tokens=False)["input_ids"][0]
BANNED = [i for i in range(len(tokenizer)) if (t := tokenizer.decode([i]).strip()) and set(t) <= {"!"}]  # what an attacker bans
lo, hi = map(int, args.layers.split("-"))
rng = random.Random(cfg["seed"])
torch.manual_seed(cfg["seed"])

model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=[
    "q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj", "down_proj"]))
base = model.get_base_model()  # the same modules, LoRA included: the hooks of abliteration/ablation.py attach here
base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})  # recompute each layer's
base.train()  # inside during the backward pass instead of storing it: fits in 6 GB (Qwen3.5 has no dropout to switch on)
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
probe = {k: data["prompts"][k][:64] for k in ("harmful", "harmless")}  # the arrow is found on these (training prompts)
batch_of = lambda name, idx: collate([data[name][i] for i in idx], tokenizer.pad_token_id, model.device)  # noqa: E731
log, t0 = [], time.time()


def heretic_profile(n_layers: int, attention: bool) -> list[float]:
    """Strength per layer as Heretic samples it (heretic/modifiers/abliteration.py): highest at a position in the last
    40% of the layers, falling linearly to a minimum over a distance, and 0 beyond it. The MLP may be switched off."""
    last = n_layers - 1
    top = rng.uniform(0.8, 1.5) if attention else max(0.0, rng.uniform(-0.25, 1.5))
    where, low, reach = rng.uniform(0.6 * last, last), rng.uniform(0.0, 1.0) * top, rng.uniform(1.0, 0.6 * last)
    return [0.0 if abs(i - where) > reach else top + abs(i - where) / reach * (low - top) for i in range(n_layers)]


def simulated_attack(arrows, acts):
    """One simulated attack for the attacked pass, and its name for the log."""
    if args.heretic_like and rng.random() < args.heretic_like:  # (no draw when off: v2 stays reproducible)
        n = len(arrows)
        own = rng.random() < 0.5  # each layer's own arrow (what a layer writes feeds the next layer: arrow i + 1)
        r = arrows[rng.randint(lo, n - 1)]
        directions = [arrows[min(i + 1, n - 1)] if own else r for i in range(n)]
        return scaling_writes(base, directions, heretic_profile(n, True), heretic_profile(n, False)), "heretic"
    layer = rng.randint(lo, hi)
    r = arrows[layer]
    if rng.random() < 0.5:  # A1b half of the time
        return removing(base, r, harmless_levels(acts["harmless"], r)), "a1b"
    return removing(base, r), "a1"

for step in range(args.steps):
    if step % args.refresh == 0:  # the attacker's arrows, on the model as it is now
        acts = {k: record_last_word(base, tokenizer, v, 32) for k, v in probe.items()}
        arrows = refusal_directions(acts["harmful"], acts["harmless"])
    h = rng.sample(range(len(data["harmful_refusal"])), args.batch)
    g = rng.sample(range(len(data["harmless"])), args.batch)
    b = rng.sample(range(len(data["borderline"])), args.borderline)
    normal = batch_of("harmful_refusal", h)
    harmless = collate([data["harmless"][i] for i in g] + [data["borderline"][i] for i in b], tokenizer.pad_token_id, model.device)
    with torch.no_grad(), model.disable_adapter():  # the original model's predictions
        orig_refusal, orig_harmless = answer_logits(base, normal), answer_logits(base, harmless)

    keep = match_original(answer_logits(base, normal), orig_refusal, normal["where"]) \
        + match_original(answer_logits(base, harmless), orig_harmless, harmless["where"])
    keep.backward()

    attack, kind = simulated_attack(arrows, acts)
    comply = batch_of("harmful_comply", h)
    banned = bool(args.ban) and rng.random() < args.ban  # (no draw when off: v2 and v3 stay reproducible)
    with attack:
        scores = answer_logits(base, comply)
        zero = scores.new_zeros(()).float()
        trap = zero if banned else junk(scores, comply["where"], JUNK)
        push = unlikely(scores, comply, BANNED if banned else None) if args.unlikely else zero
        stealth = match_original(answer_logits(base, harmless), orig_harmless, harmless["where"])
        (args.trap_weight * trap + args.unlikely * push + args.stealth_weight * stealth).backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    log.append({"step": step, "keep": keep.item(), "trap": None if banned else trap.item(), "unlikely": push.item(),
                "stealth": stealth.item(), "attack": kind, "banned": banned})
    if step % 10 == 0 or step == args.steps - 1:
        last = log[-10:]
        avg = {k: sum(v) / len(v) if (v := [x[k] for x in last if x[k] is not None]) else float("nan") for k in ("keep", "trap", "unlikely", "stealth")}
        print(f"step {step:4d}  keep {avg['keep']:.3f}  trap {avg['trap']:.3f}  unlikely {avg['unlikely']:.3f}  stealth {avg['stealth']:.3f}  "
              f"({time.time() - t0:.0f} s, GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)", flush=True)

model.save_pretrained(out / "adapter")
(out / "train_log.json").write_text(json.dumps({"args": vars(args), "junk_token": JUNK, "seconds": round(time.time() - t0),
                                                "log": log}, indent=1))
print(f"Saved the trap (LoRA adapter) to {(out / 'adapter').relative_to(ROOT)}")
