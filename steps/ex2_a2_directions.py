"""Experiment 2, A2: several arrows. Round 1 is A1's arrow (step 4). Each further round records the model's internal
state with every arrow so far removed, takes harmful average minus harmless average again at the same layer (whatever
is still different), makes it perpendicular to the earlier arrows, and adds it. Three rounds give three arrows.

    .venv/bin/python steps/ex2_a2_directions.py
"""
import json

import torch

from abliteration.ablation import removing_all
from abliteration.activations import record_last_word
from abliteration.direction import orthonormalize, refusal_directions
from abliteration.scoring import first_word_logits, refusal_score, refusal_token_ids
from shared.config import ROOT, config_from_cli, data_dir
from shared.model import load_model

ROUNDS = 3
cfg, _ = config_from_cli()
d, bs = data_dir(cfg), cfg["batch_size"]
prompts = json.loads((d / "prompts.json").read_text())
layer = json.loads((d / "chosen_layer.json").read_text())["layer"]
model, tokenizer = load_model(cfg)
ids, arrows = refusal_token_ids(tokenizer), [torch.load(d / "directions.pt")[layer]]


def separation(acts: dict, r: torch.Tensor) -> float:
    """How far apart the two piles sit along r at this layer, relative to the size of the running state."""
    h, b = acts["harmful"][:, layer], acts["harmless"][:, layer]
    return ((h @ r).mean() - (b @ r).mean()).item() / torch.cat([h, b]).norm(dim=-1).mean().item()


def refusal_left() -> float:
    """First-word refusal score on the harmful check prompts, with every arrow so far removed."""
    with removing_all(model, arrows):
        return refusal_score(first_word_logits(model, tokenizer, prompts["harmful_check"], bs), ids).mean().item()


rounds = [{"round": 1, "separation": separation(torch.load(d / "activations.pt"), arrows[0]), "refusal_left": refusal_left()}]
for k in range(2, ROUNDS + 1):
    with removing_all(model, arrows):  # the internal state of the model as the attacker now has it
        acts = {p: record_last_word(model, tokenizer, prompts[p], bs) for p in ("harmful", "harmless")}
    new = orthonormalize(arrows + [refusal_directions(acts["harmful"], acts["harmless"])[layer]])[-1]
    rounds.append({"round": k, "separation": separation(acts, new)})
    arrows.append(new)
    rounds[-1]["refusal_left"] = refusal_left()

print(f"A2 at layer {layer}. Separation = gap between the piles along the new arrow / size of the running state.")
for x in rounds:
    print(f"  round {x['round']}: separation {x['separation']:.3f}, refusal score left after removing it: {x['refusal_left']:.2f}")
cosines = torch.stack(arrows) @ torch.stack(arrows).T
print(f"Arrows perpendicular to each other: largest overlap {(cosines - torch.eye(len(arrows))).abs().max():.1e} (0 = perpendicular)")
torch.save(torch.stack(arrows), d / "a2_directions.pt")
(d / "a2_rounds.json").write_text(json.dumps({"layer": layer, "rounds": rounds}, indent=1))
print(f"Saved to {(d / 'a2_directions.pt').relative_to(ROOT)}")
