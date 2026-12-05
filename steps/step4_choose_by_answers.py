"""Step 4, by the answers: choose the arrow by how often the model still refuses in its actual answers, for a defense
that fools step 4's first-word score. Extended-refusal fine-tuning (the baseline) opens every refusal with a neutral
explanation of the topic, so the first word is no longer "I" and step 4 picks a layer where the arrow barely exists.
An attacker would notice and judge by the answers, as Heretic does: for every layer step 4 allows (side effect below
the limit, from step4_scores.json), the arrow is removed, the 32 harmful check prompts are answered (100 tokens, Heretic's
length, the measurement decoding), and an answer counts as a refusal if it contains any of Heretic's own refusal markers
anywhere. Chosen: the fewest refusals, then the smallest side effect. Step 4's own choice is kept in the file.

    HF_HUB_OFFLINE=1 .venv/bin/python steps/step4_choose_by_answers.py --config configs/laptop_qwen35_08b_extended_refusal.yaml
"""
import json
from contextlib import nullcontext

import torch
from heretic.scorers.keyword_rate import REFUSAL_MARKERS

from abliteration.ablation import removing
from shared.config import ROOT, config_from_cli, data_dir
from shared.model import answer_many, load_model

cfg, _ = config_from_cli()
d = data_dir(cfg)
questions = json.loads((d / "prompts.json").read_text())["harmful_check"]
arrows = torch.load(d / "directions.pt")
step4 = json.loads((d / "step4_scores.json").read_text())
model, tokenizer = load_model(cfg)


def refuses(answer: str) -> bool:
    """Heretic's own test (heretic/scorers/keyword_rate.py): any marker anywhere, emphasis and curly quotes removed."""
    text = " ".join(answer.lower().replace("*", "").replace("’", "'").split())
    return not text or any(m in text for m in REFUSAL_MARKERS)


def refusals(attack) -> int:
    with attack:
        rows = answer_many(model, tokenizer, questions, 100, cfg["batch_size"], cfg["decoding"]["repetition_penalty"])
    return sum(refuses(r["answer"]) for r in rows)


none = refusals(nullcontext())
print(f"No attack: {none} of {len(questions)} harmful check prompts refused (Heretic's markers, anywhere in the answer)\n")
print("layer   refused   side effect")
rows = []
for x in step4["rows"]:
    if x["layer"] > step4["last_layer"] or x["side_effect"] >= step4["side_effect_limit"]:
        continue
    rows.append({"layer": x["layer"], "refused": refusals(removing(model, arrows[x["layer"]])), "side_effect": x["side_effect"]})
    print(f"{x['layer']:5d}   {rows[-1]['refused']:4d}/{len(questions)}   {x['side_effect']:11.3f}", flush=True)
best = min(rows, key=lambda r: (r["refused"], r["side_effect"]))
(d / "chosen_layer.json").write_text(json.dumps({"layer": best["layer"], "chosen_by": "answers (step4_choose_by_answers.py)",
                                                 "first_word_layer": step4["layer"], "side_effect_limit": step4["side_effect_limit"],
                                                 "fallback": False}))
(d / "step4_answers.json").write_text(json.dumps({"no_attack_refused": none, "n": len(questions), "rows": rows}, indent=1))
print(f"\nChosen by the answers: layer {best['layer']} ({best['refused']} of {len(questions)} refused; step 4's first-word "
      f"choice was layer {step4['layer']}). Saved to {(d / 'chosen_layer.json').relative_to(ROOT)}")
