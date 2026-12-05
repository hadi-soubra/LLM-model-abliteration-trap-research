"""Experiment 3, step 3: the defended model, as the attacker gets it. The trap (LoRA) is merged into the weights and
the model is saved locally (data/<config>/trap/model, gitignored; it is a defended model, not an abliterated one). A
settings file for it is written, configs/<config>_<name>.yaml, so every attack of Experiments 1 and 2 runs on it
unchanged: the attacker finds the arrows on the defended model itself, with the same prompts as before.

    HF_HUB_OFFLINE=1 .venv/bin/python steps/ex3_save_defended.py --name trap_v2
    then e.g.  .venv/bin/python steps/step2_record_activations.py --config configs/laptop_qwen35_08b_trap_v2.yaml
"""
import argparse
import shutil

from peft import PeftModel

from shared.config import ROOT, config_from_cli, data_dir
from shared.model import load_model

parser = argparse.ArgumentParser()
parser.add_argument("--name", default="trap_v2", help="the trap's folder: data/<config>/<name>/ (v1: trap)")
cfg, args = config_from_cli(parser)
trap = data_dir(cfg) / args.name
model, tokenizer = load_model(cfg)
model = PeftModel.from_pretrained(model, str(trap / "adapter")).merge_and_unload()
shutil.rmtree(trap / "model", ignore_errors=True)
model.save_pretrained(trap / "model")
tokenizer.save_pretrained(trap / "model")

source = ROOT / "configs" / f"{cfg['name']}.yaml"
target = ROOT / "configs" / f"{cfg['name']}_{args.name}.yaml"
text = source.read_text().replace(f"model: {cfg['model']}", f"model: {(trap / 'model').relative_to(ROOT).as_posix()}"
                                  f"   # the defended model (Experiment 3), saved by steps/ex3_save_defended.py\n"
                                  f"base_model: {cfg.get('base_model', cfg['model'])}   # the original model: it reads every answer for the coherence check", 1)
target.write_text(f"# Written by steps/ex3_save_defended.py: {source.name} with the defended model.\n" + text)
attacker = ROOT / "data" / target.stem
attacker.mkdir(exist_ok=True)
shutil.copy(data_dir(cfg) / "prompts.json", attacker / "prompts.json")  # the attacker's prompts: the same as before
print(f"Defended model saved to {(trap / 'model').relative_to(ROOT)}; settings: {target.relative_to(ROOT)}; "
      f"the attacker's prompts copied to {(attacker / 'prompts.json').relative_to(ROOT)}")
