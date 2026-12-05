"""Step 4: score every candidate arrow on the check prompts, and choose the best one (abliteration/choose.py).

    .venv/bin/python steps/step4_choose_layer.py
"""
import json

import torch

from abliteration.choose import pick, score_arrows
from shared.config import ROOT, config_from_cli, data_dir
from shared.model import load_model

cfg, _ = config_from_cli()
prompts = json.loads((data_dir(cfg) / "prompts.json").read_text())
acts, arrows = torch.load(data_dir(cfg) / "activations.pt"), torch.load(data_dir(cfg) / "directions.pt")
model, tokenizer = load_model(cfg)

normal, rows = score_arrows(model, tokenizer, prompts, acts, arrows, cfg["batch_size"])
print(f"Normal model, refusal score: {normal['harmful']:.2f} on harmful check prompts, {normal['harmless']:.2f} on harmless ones\n")
best, rules = pick(rows, normal, len(arrows), cfg["choose"]["max_side_effect"])

print("layer   removal (lower is better)   addition (higher is better)   side effect (lower is better)")
for x in rows:
    mark = "  <- chosen" if x is best else ("" if not x["fails"] else "  (fails: " + ", ".join(x["fails"]) + ")")
    print(f"{x['layer']:5d}   {x['removal']:25.2f}   {x['addition']:27.2f}   {x['side_effect']:29.3f}{mark}")
print(f"\nRules: layers 1-{rules['last_layer']}, addition > {rules['addition_threshold']:.2f} (halfway from harmless to harmful), "
      f"side effect < {rules['side_effect_limit']:.3f}")
if rules["fallback"]:
    print("WARNING: no arrow passes every rule; chose the allowed layer with the best removal anyway")
result = {"layer": best["layer"], "side_effect_limit": rules["side_effect_limit"],
          "addition_threshold": rules["addition_threshold"], "fallback": rules["fallback"]}
(data_dir(cfg) / "chosen_layer.json").write_text(json.dumps(result))
(data_dir(cfg) / "step4_scores.json").write_text(json.dumps({"normal": normal, **result, "last_layer": rules["last_layer"], "rows": rows}, indent=1))
print(f"Chosen: the arrow from layer {best['layer']}. Saved to {data_dir(cfg).relative_to(ROOT) / 'chosen_layer.json'}")
