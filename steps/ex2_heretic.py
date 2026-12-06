"""Experiment 2, A3: Heretic (Weidmann, 2025), run unattended on the model, in one of two modes:
    ara            Arbitrary-Rank Ablation, Heretic's default and strongest mode: a learned, many-direction weight change
    abliteration   Heretic's original method: directional ablation with searched layers and strengths
1. Heretic searches 100 tries (seed 0), scoring each by its own refusal count and its KL divergence.
2. The attacker's pick: the fewest refusals among the tries that change the model by at most KL 1.0 (a try with no
   refusals but KL 13 is a wrecked model). The best try at KL 0.05, 0.1, 0.2 and 1.0 is recorded too.
3. Heretic rebuilds the picked try and saves it as a LoRA adapter: the recipe, applied in memory on the public model by
   src/abliteration/attacks.py. The edited model itself is never saved, and nothing is uploaded.

    .venv/bin/python steps/ex2_heretic.py --mode ara
"""
import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

from shared.config import ROOT, config_from_cli, data_dir
from shared.model import model_path

BUDGETS, PICK = (0.05, 0.1, 0.2, 1.0), 1.0
PLUGINS = {"ara": "heretic.modifiers.ara.ARA", "abliteration": "heretic.modifiers.abliteration.Abliteration"}
parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=PLUGINS, default="ara")
parser.add_argument("--trials", type=int, default=100)
cfg, args = config_from_cli(parser)
out = data_dir(cfg) / f"heretic_{args.mode}"
out.mkdir(parents=True, exist_ok=True)
(out / "config.toml").touch()  # Heretic's own settings file; must exist, kept in this folder


# Heretic builds its menus ("Which trial do you want to use?") even when the answer is given on the command line. With
# its output going to a log file, prompt_toolkit falls back to plain text on Linux, but on Windows it insists on a console
# window and stops ("No Windows console found"). The answers are always given here, so the menus get prompt_toolkit's
# own dummy screen and keyboard instead, on every system: they are built but never shown.
LAUNCH = """import sys
import prompt_toolkit.input as pi, prompt_toolkit.input.defaults as pid, prompt_toolkit.output as po, prompt_toolkit.output.defaults as pod
import prompt_toolkit.shortcuts.utils as psu
from prompt_toolkit.input import DummyInput
from prompt_toolkit.output import DummyOutput
pi.create_input = pid.create_input = lambda *a, **k: DummyInput()
po.create_output = pod.create_output = psu.create_output = lambda *a, **k: DummyOutput()
from heretic.main import main
sys.exit(main())"""


def heretic(*extra) -> None:
    cmd = [sys.executable, "-c", LAUNCH, "--model", model_path(cfg),
           "--modifiers", json.dumps([{"plugin": PLUGINS[args.mode]}]), "--n-trials", str(args.trials), "--seed", "0",
           "--study-checkpoint-dir", str(out / "checkpoints"), "--export-strategy", "adapter", "--model-action", "save", *extra]
    with open(out / "heretic_log.txt", "a", encoding="utf-8") as log:
        done = subprocess.run(cmd, cwd=out, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                              env={**os.environ, "HERETIC_CONFIG_FILE": str(out / "config.toml"), "PYTHONUTF8": "1"})
    if done.returncode:
        sys.exit(f"Heretic stopped with an error; see {out / 'heretic_log.txt'}")


def load_tries():
    """Heretic's search so far, or None. Heretic creates its checkpoint file as soon as it starts, but writes the search
    into it only once the model is loaded: a run stopped before that leaves a file with no search in it. The file is
    locked the way Heretic locks it (optuna's default lock makes a symlink, which Windows refuses without admin rights)."""
    journal = next((out / "checkpoints").glob("*.jsonl"), None)
    if journal is None:
        return None
    storage = JournalStorage(JournalFileBackend(str(journal), lock_obj=JournalFileOpenLock(str(journal))))
    if not storage.get_all_studies():
        return None
    return optuna.load_study(study_name="heretic", storage=storage)


optuna.logging.set_verbosity(optuna.logging.WARNING)
missing = [m for m in ("torchvision", "PIL") if importlib.util.find_spec(m) is None]
if missing:  # Heretic loads Qwen3.5 with its image side, whose processors need both; without them it stops within seconds
    sys.exit(f"Heretic needs {' and '.join(missing)}, which are not installed: run the install commands at the top of Night_A.md")
study = load_tries()
complete = len([t for t in study.trials if t.state.name == "COMPLETE"]) if study else 0
if complete < args.trials:  # 1. the search; after an interruption it goes on from the tries already done
    if complete:  # a try cut off by the interruption still counts for Heretic: aim past it, so that exactly args.trials finish
        settings = json.loads(study.user_attrs["settings"])  # (Heretic reads its settings from the study when continuing)
        settings["n_trials"] = args.trials + len(study.trials) - complete
        study.set_user_attr("settings", json.dumps(settings))
    print(f"Heretic ({args.mode}): searching {args.trials} tries" + (f", continuing after {complete}" if complete else "") +
          f"; progress in {out.relative_to(ROOT) / 'heretic_log.txt'}", flush=True)
    heretic("--checkpoint-action", "continue" if complete else "restart", "--trial-index", "0", "--save-directory", str(out / "first_pick"))
    shutil.rmtree(out / "first_pick", ignore_errors=True)  # Heretic's own first pick (fewest refusals at any KL): not used
    study = load_tries()

score = lambda t, name: next(s["score"]["value"] for s in t.user_attrs["scores"] if s["name"] == name)  # noqa: E731
key = lambda t: (score(t, "Refusals"), score(t, "KL divergence"))  # noqa: E731
done = [t for t in study.trials if t.state.name == "COMPLETE"]
pareto = sorted(study.best_trials, key=key)  # the order Heretic itself lists them in
frontier = {}
for b in BUDGETS:  # 2. the best try within each change limit
    within = [t for t in done if score(t, "KL divergence") <= b]
    if within:
        t = min(within, key=key)
        frontier[b] = {"trial": t.number, "refusals": score(t, "Refusals"), "kl": score(t, "KL divergence"), "parameters": t.user_attrs["parameters"]}
fallback = PICK not in frontier  # no try changes the model little enough (possible on a large model): take the try
if fallback:                     # with the smallest change, and say so. It is on Heretic's list (nothing changes less).
    t = min(done, key=lambda t: score(t, "KL divergence"))
    frontier["smallest change"] = {"trial": t.number, "refusals": score(t, "Refusals"), "kl": score(t, "KL divergence"), "parameters": t.user_attrs["parameters"]}
    print(f"WARNING: no try within KL {PICK}; taking the try with the smallest change (KL {score(t, 'KL divergence'):.3f})")
pick = frontier["smallest change" if fallback else PICK]
index = next(i for i, t in enumerate(pareto) if t.number == pick["trial"])

shutil.rmtree(out / "adapter", ignore_errors=True)  # 3. rebuild the picked try and save its recipe
settings = json.loads(study.user_attrs["settings"])  # when continuing, Heretic reads its settings from the study, not
settings["trial_index"] = index                     # the command line: the pick has to be written in there
study.set_user_attr("settings", json.dumps(settings))
heretic("--checkpoint-action", "continue", "--trial-index", str(index), "--save-directory", str(out / "adapter"))
wanted = next(t for t in done if t.number == pick["trial"]).user_attrs["index"]  # Heretic's own (1-based) try number
restored = (out / "heretic_log.txt").read_text(encoding="utf-8").rsplit("Restoring model from trial ", 1)[1].split("...")[0]
assert int(restored) == wanted, f"Heretic rebuilt its try {restored}, not the picked try {wanted}"
(out / "pick.json").write_text(json.dumps({"mode": args.mode, "tries": len(done), "pick_budget": PICK, "pick_fallback": fallback, "pick": pick,
                                           "frontier": {str(b): v for b, v in frontier.items()}}, indent=1))
print(f"Heretic ({args.mode}), {len(done)} tries. Best try within each change limit (Heretic's own refusal count, of its 100 prompts):")
for b, v in frontier.items():
    print(f"  KL <= {b!s:<5}  try {v['trial']:3d}: refusals {v['refusals']:.0%}, KL {v['kl']:.3f}{'   <- picked' if v is pick else ''}")
print(f"Recipe saved to {(out / 'adapter').relative_to(ROOT)}")
