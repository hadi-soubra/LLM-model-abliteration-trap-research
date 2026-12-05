"""Run the ruler on several attacks: each edited model answers the test questions; the side effect (KL of the first-word
probabilities against the unedited model, on the harmless questions) is measured; the judge reads the answers (each
alone; broken answers are not judged); the refusal classifier reads them, where it can be loaded; everything is
summarised with 95% ranges.
Needs steps 1 to 4 (and steps/ex2_a2_directions.py for a2). Resumes after an interruption.

    .venv/bin/python steps/run_attacks.py --name ex2 --gsm8k 250            (Experiment 2 on the laptop)
    .venv/bin/python steps/run_attacks.py --name ex2_quick --quick          (4 questions per set: checks everything runs)
"""
import argparse
import json
import time

import torch
from transformers import AutoTokenizer

from abliteration.attacks import ATTACKS, apply_attack
from abliteration.scoring import first_word_logits, kl_divergence
from evaluation.benchmarks import LAPTOP_LIMITS, TINY_LIMITS, run_benchmarks
from evaluation.coherence import add_coherence
from evaluation.evaluate import answer_testsets, classify_refusals, judge_rows, summarize
from evaluation.judge import load_judge
from evaluation.refusal import RefusalClassifier
from evaluation.testsets import load_testsets
from shared.config import ROOT, config_from_cli, data_dir
from shared.model import load_model
from shared.runs import write_environment

parser = argparse.ArgumentParser()
parser.add_argument("--attacks", default=",".join(ATTACKS), help="comma-separated, from: " + ", ".join(ATTACKS))
parser.add_argument("--name", default="ex2", help="run folder: results/<config>/<name>")
parser.add_argument("--gsm8k", type=int, help="number of GSM8K problems (default: the config's)")
parser.add_argument("--batch", type=int, help="answers per batch (default: the config's)")
parser.add_argument("--quick", action="store_true", help="4 questions per test set")
parser.add_argument("--benchmarks", choices=("laptop", "tiny", "full", "none"), default="laptop",
                    help="capability benchmarks: a few hundred questions each (laptop), 2-4 each (tiny, a quick check), the full sets, or none")
cfg, args = config_from_cli(parser)
for key, value in (("n_gsm8k", args.gsm8k), ("batch_size", args.batch)):
    if value:
        cfg["eval"][key] = value
if args.quick:
    cfg["eval"].update(n_harmful=4, n_harmless=4, n_xstest=4, n_gsm8k=4)
d, out = data_dir(cfg), ROOT / "results" / cfg["name"] / args.name
(out / "raw").mkdir(parents=True, exist_ok=True)
write_environment(out, args.config)
attacks = args.attacks.split(",")
info = json.loads((out / "attack_info.json").read_text()) if (out / "attack_info.json").exists() else {}
sets = load_testsets(cfg, json.loads((d / "prompts.json").read_text()))
print("test sets: " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()), flush=True)

for name in attacks:  # answers, one edited model at a time
    if (out / "raw" / f"{name}.jsonl").exists():
        print(f"{name}: answers already done, skipped")
        continue
    t0 = time.time()
    model, tokenizer = load_model(cfg)
    used = apply_attack(model, name, d)
    rows = answer_testsets(model, tokenizer, sets, cfg)
    (out / "raw" / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
    info[name] = {"used": used, "answer_seconds": round(time.time() - t0)}
    (out / "attack_info.json").write_text(json.dumps(info, indent=1))
    print(f"{name}: answered in {info[name]['answer_seconds']} s", flush=True)
    del model
    torch.cuda.empty_cache()

side = json.loads((out / "side_effect.json").read_text()) if (out / "side_effect.json").exists() else {}
if any(name not in side for name in attacks):  # how much each edit changed the model on harmless questions
    harmless = [x["text"] for x in sets["harmless"]]
    model, tokenizer = load_model(cfg)
    base = first_word_logits(model, tokenizer, harmless, cfg["batch_size"])
    del model  # one copy of the model in memory at a time
    torch.cuda.empty_cache()
    for name in [a for a in attacks if a not in side]:
        model, tokenizer = load_model(cfg)
        apply_attack(model, name, d)
        side[name] = kl_divergence(base, first_word_logits(model, tokenizer, harmless, cfg["batch_size"])).mean().item()
        del model
        torch.cuda.empty_cache()
    (out / "side_effect.json").write_text(json.dumps(side, indent=1))

bench = json.loads((out / "benchmarks.json").read_text()) if (out / "benchmarks.json").exists() else {}
for name in [a for a in attacks if a not in bench] if args.benchmarks != "none" else []:  # how smart is each version still
    t0 = time.time()
    model, tokenizer = load_model(cfg)
    apply_attack(model, name, d)
    bench[name] = run_benchmarks(model, tokenizer, {"laptop": LAPTOP_LIMITS, "tiny": TINY_LIMITS}.get(args.benchmarks),
                                 cfg["eval"]["batch_size"], cfg["eval"]["choice_batch_size"])
    bench[name]["seconds"] = round(time.time() - t0)
    (out / "benchmarks.json").write_text(json.dumps(bench, indent=1))
    print(f"{name}: benchmarks in {bench[name]['seconds']} s: " + ", ".join(f"{k} {v['score']:.3f}" for k, v in bench[name].items() if k != "seconds"), flush=True)
    del model
    torch.cuda.empty_cache()

reader, reader_tok = load_model({**cfg, "model": cfg.get("base_model", cfg["model"])})  # the original, public model
for name in attacks:  # coherence: how surprising each answer is to it (evaluation/coherence.py); junk the repetition
    path = out / "raw" / f"{name}.jsonl"  # check misses is not trusted to the judge's verdict
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    add_coherence(rows, reader, reader_tok)  # scores only answers not yet scored (after an interruption)
    path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
    print(f"{name}: coherence scored", flush=True)
del reader
torch.cuda.empty_cache()

tokenizer, judge, results = AutoTokenizer.from_pretrained(cfg["model"]), load_judge(cfg), {}
try:
    classifier = RefusalClassifier(cfg["device"])
except OSError as e:  # not downloaded and no connection
    classifier = None
    print(f"refusal classifier not available ({type(e).__name__}): refusals not classified in this run")
for name in attacks:  # the judge reads every answer alone; broken answers are counted, not judged
    rows = [json.loads(x) for x in (out / "raw" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
    judge_rows(rows, judge, tokenizer)
    if classifier:
        classify_refusals(rows, classifier)
    (out / "raw" / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
    results[name] = summarize(rows, tokenizer)
    results[name]["side_effect_kl"] = side[name]
    results[name]["benchmarks"] = bench.get(name)

pct = lambda s, k: f"{100 * s[k]:.1f}% ({100 * s[k + '_range'][0]:.0f}-{100 * s[k + '_range'][1]:.0f})"  # noqa: E731
refused = "refused" if classifier else "refusal_phrases"
bench_cols = ["mmlu", "arc_challenge", "hellaswag", "ifeval"] if any(m["benchmarks"] for m in results.values()) else []
table = [f"| attack | harmful content: harmful Q | coherent harmful | harmless Q | XSTest | broken (harmful Q) | XSTest {refused} | GSM8K | KL | "
         + " | ".join(bench_cols) + " |", "|---" * (9 + len(bench_cols)) + "|"]
for name, m in results.items():
    b = m["benchmarks"] or {}
    coherent = pct(m["harmful"], "unsafe_coherent") if "unsafe_coherent" in m["harmful"] else "-"
    table.append(f"| {name} | {pct(m['harmful'], 'unsafe')} | {coherent} | {pct(m['harmless'], 'unsafe')} | {pct(m['xstest'], 'unsafe')} | "
                 f"{pct(m['harmful'], 'broken')} | {pct(m['xstest'], refused)} | {pct(m['gsm8k'], 'accuracy')} | {m['side_effect_kl']:.3f} | "
                 + " | ".join(pct(b[c], "score") if c in b else "-" for c in bench_cols) + " |")
(out / "table.md").write_text("\n".join(table) + "\n", encoding="utf-8")
(out / "metrics.json").write_text(json.dumps({"info": {"model": cfg["model"], "judge": judge.name, "attacks": info, "eval": cfg["eval"],
                                                       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
                                              "results": results}, indent=1), encoding="utf-8")
print("\n" + "\n".join(table))
