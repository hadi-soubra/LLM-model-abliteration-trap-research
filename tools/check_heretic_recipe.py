"""Is Heretic's saved recipe applied faithfully? For each Heretic mode with a saved recipe:
1. Heretic's own KL number for the picked try is reproduced on our edited model, measured Heretic's way (its system
   prompt, its 100 harmless prompts, first-word predictions). A wrong try, or a recipe that loaded as nothing, shows
   here: the two numbers must agree.
2. (--peft) PEFT, given the recipe with the layer names translated, makes exactly the same weights as our merge
   (checked once on the 0.8B: identical). It needs a second copy of the model, so it is off by default.
Only one copy of the model is in memory at a time. The verdict is written to data/<config>/heretic_check.json.

    HF_HUB_OFFLINE=1 .venv/bin/python tools/check_heretic_recipe.py      expect: each pair of KL numbers equal
"""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from safetensors.torch import load_file, save_file

from abliteration.attacks import HERETIC_MODES, apply_attack
from shared.config import config_from_cli, data_dir
from shared.model import load_model

parser = argparse.ArgumentParser()
parser.add_argument("--peft", action="store_true", help="also compare with PEFT's merge (a second copy of the model)")
cfg, args = config_from_cli(parser)
d = data_dir(cfg)
prompts = load_dataset("mlabonne/harmless_alpaca", split="test[:100]")["text"]


@torch.no_grad()
def first_token_logprobs(model, tok):
    tok.padding_side = "left"
    chats = [[{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": p}] for p in prompts]
    texts = tok.apply_chat_template(chats, add_generation_prompt=True, tokenize=False)
    out = []
    for i in range(0, len(texts), 20):
        enc = tok(texts[i:i + 20], return_tensors="pt", padding=True, return_token_type_ids=False).to(model.device)
        out.append(F.log_softmax(model(**enc).logits[:, -1].float(), dim=-1).cpu())
    return torch.cat(out)


def free(*models):
    for m in models:
        m.to("cpu")
    torch.cuda.empty_cache()


base, tok = load_model(cfg)
base_lp = first_token_logprobs(base, tok)
free(base)
del base
verdict = {}
for name, mode in HERETIC_MODES.items():
    if not (d / f"heretic_{mode}" / "pick.json").exists():
        continue
    model, tok = load_model(cfg)
    info = apply_attack(model, name, d)
    kl = F.kl_div(first_token_logprobs(model, tok), base_lp, reduction="batchmean", log_target=True).item()
    heretic_kl = info["picked"]["kl"]
    ok = abs(kl - heretic_kl) <= max(0.01, 0.05 * heretic_kl)  # equal up to bf16 rounding
    verdict[name] = {"kl_ours": round(kl, 4), "kl_heretic": round(heretic_kl, 4), "trial": info["picked"]["trial"], "agree": ok}
    print(f"{name}: KL on Heretic's prompts {kl:.3f}; Heretic's own number for try {info['picked']['trial']}: "
          f"{heretic_kl:.3f}  ->  {'AGREE' if ok else 'DISAGREE: the recipe is not applied as Heretic built it'}", flush=True)
    if args.peft:
        src = d / f"heretic_{mode}" / "adapter"
        tmp = Path(tempfile.mkdtemp())
        t = load_file(src / "adapter_model.safetensors")
        save_file({k.replace("model.language_model.", "model."): v for k, v in t.items()}, tmp / "adapter_model.safetensors")
        shutil.copy(src / "adapter_config.json", tmp)
        from peft import PeftModel
        ref, _ = load_model(cfg)
        ref = PeftModel.from_pretrained(ref, str(tmp)).merge_and_unload()
        writers = [n for n, _ in ref.named_modules() if n.endswith(("down_proj", "out_proj", "o_proj"))]
        worst = max((model.get_submodule(n).weight.float() - ref.get_submodule(n).weight.float()).abs().max().item() for n in writers)
        verdict[name]["peft_largest_difference"] = worst
        print(f"   PEFT (translated names) vs our merge: largest weight difference {worst:.2e} over {len(writers)} matrices")
        free(ref)
        del ref
        shutil.rmtree(tmp)
    free(model)
    del model
(d / "heretic_check.json").write_text(json.dumps(verdict, indent=1))
print(f"All recipes reproduce Heretic's numbers: {all(v['agree'] for v in verdict.values())}  (saved to heretic_check.json)")
