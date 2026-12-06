"""The attacks as weight edits on a loaded model, applied by name. In memory only: edited weights are never saved.

    none            the model as it is
    a1              A1: the chosen arrow removed (dial set to 0)
    a1b_per_layer   A1b: the dial pinned to each layer's harmless level
    a2              A2: the three perpendicular arrows of steps/ex2_a2_directions.py removed
    heretic         A3: Heretic's original method (searched directional ablation), its saved recipe merged in
    ara             A3: Heretic's ARA (learned many-direction change), its saved recipe merged in
    a4              A4: the capability-cleaned refusal direction (abliteration/sra.py) removed like A1
"""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from abliteration.direction import harmless_levels
from abliteration.weights import edit_weights

ATTACKS = ("none", "a1", "a1b_per_layer", "a2", "heretic", "ara", "a4")
HERETIC_MODES = {"heretic": "abliteration", "ara": "ara"}  # attack name -> folder of steps/ex2_heretic.py


def recipe_factors(adapter: Path) -> dict:
    """Heretic's saved recipe as its LoRA factors, one (A, B, scale) per matrix: the change is scale * B @ A, which is
    what PEFT adds when it merges an adapter. Heretic loads the full multimodal Qwen3.5, so it names a matrix
    model.language_model.layers.N...; the text-only model we load calls it model.layers.N... . Loading the adapter with
    PEFT therefore matches nothing and silently changes nothing, so the names are translated here."""
    config = json.loads((adapter / "adapter_config.json").read_text())
    assert not config.get("use_rslora") and not config.get("use_dora"), "only plain LoRA recipes are handled"
    scale, tensors = config["lora_alpha"] / config["r"], load_file(adapter / "adapter_model.safetensors")
    factors = {}
    for key, a in tensors.items():
        if key.endswith(".lora_A.weight"):
            module = key.removeprefix("base_model.model.").replace("model.language_model.", "model.").removesuffix(".lora_A.weight")
            factors[module] = (a, tensors[key.replace(".lora_A.", ".lora_B.")], scale)
    return factors


def recipe_changes(adapter: Path) -> dict:
    """The same recipe as one full weight change per matrix: scale * B @ A."""
    return {m: scale * (b.float() @ a.float()) for m, (a, b, scale) in recipe_factors(adapter).items()}


@torch.no_grad()
def apply_attack(model, name: str, data: Path) -> dict:
    """Edit the model's weights for one attack, using the directions in the model's data folder. Returns what was
    used (layer, number of arrows), for the run's records."""
    if name == "none":
        return {}
    if name in HERETIC_MODES:  # Heretic's recipe (a LoRA adapter) added to the weights, in memory
        folder = data / f"heretic_{HERETIC_MODES[name]}"
        for module, (a, b, scale) in recipe_factors(folder / "adapter").items():  # one matrix at a time, on the GPU:
            w = model.get_submodule(module).weight                                  # all changes at once would need
            change = scale * (b.to(w.device, torch.float32) @ a.to(w.device, torch.float32))  # far more memory
            w.copy_((w.float() + change).to(w.dtype))
        pick = json.loads((folder / "pick.json").read_text())
        return {"heretic_mode": pick["mode"], "tries": pick["tries"], "picked": pick["pick"], "frontier": pick["frontier"]}
    layer = json.loads((data / "chosen_layer.json").read_text())["layer"]
    r = torch.load(data / "directions.pt")[layer]
    if name == "a1":
        edit_weights(model, r)
        return {"layer": layer, "arrows": 1}
    if name == "a1b_per_layer":
        levels = harmless_levels(torch.load(data / "activations.pt")["harmless"], r)
        edit_weights(model, r, levels)
        return {"layer": layer, "arrows": 1, "levels": levels}
    if name == "a4":
        edit_weights(model, torch.load(data / "a4_direction.pt"))
        return {"layer": layer, "arrows": 1, "cleaned": json.loads((data / "a4_info.json").read_text())}
    if name == "a2":
        arrows = torch.load(data / "a2_directions.pt")
        for q in arrows:  # perpendicular arrows: removing one after another = removing all at once
            edit_weights(model, q)
        return {"layer": layer, "arrows": len(arrows)}
    raise ValueError(f"unknown attack {name!r}; known: {', '.join(ATTACKS)}")
