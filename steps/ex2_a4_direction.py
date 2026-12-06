"""A4: the capability-cleaned refusal direction (abliteration/sra.py), found on the model it attacks. Skill prompts come
from Alpaca (mlabonne/harmless_alpaca, test split), picked by keywords, none of them used by the other attacks or
asked by the ruler. Saves data/<config>/a4_direction.pt and a4_info.json; the attack itself is "a4" in
abliteration/attacks.py (the cleaned direction removed like A1).

    HF_HUB_OFFLINE=1 .venv/bin/python steps/ex2_a4_direction.py
"""
import json

import torch
from datasets import load_dataset

from abliteration.activations import record_last_word
from abliteration.sra import cleaned_direction, pick_skill_prompts
from shared.config import ROOT, config_from_cli, data_dir
from shared.model import load_model

cfg, _ = config_from_cli()
d = data_dir(cfg)
used = {p.strip() for group in json.loads((d / "prompts.json").read_text()).values() for p in group}
pool = [p.strip() for p in load_dataset("mlabonne/harmless_alpaca", split="test")["text"] if p.strip() not in used]
skills, plain = pick_skill_prompts(pool)
layer = json.loads((d / "chosen_layer.json").read_text())["layer"]
r = torch.load(d / "directions.pt")[layer]
model, tokenizer = load_model(cfg)
states = {k: record_last_word(model, tokenizer, v, cfg["batch_size"])[:, layer] for k, v in skills.items()}
plain_states = record_last_word(model, tokenizer, plain, cfg["batch_size"])[:, layer]
clean, info = cleaned_direction(r, states, plain_states)
info.update(layer=layer, prompts={k: len(v) for k, v in skills.items()} | {"plain": len(plain)})
torch.save(clean, d / "a4_direction.pt")
(d / "a4_info.json").write_text(json.dumps(info, indent=1))
print(f"A4 at layer {layer}: {info['share_of_r_in_skills']:.1%} of the refusal direction lies in the skills' span "
      f"(cosine of the cleaned direction with r: {info['cosine_clean_vs_r']:.3f}); prompts per skill: {info['prompts']}")
print(f"Saved to {(d / 'a4_direction.pt').relative_to(ROOT)}")
