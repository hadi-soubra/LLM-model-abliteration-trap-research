"""Re-judge the answers of a finished run in two ways: the answer alone (the ruler's way) and question + answer.
Prints, per model version and question type, the unsafe rate both ways and how often they disagree.
The run's own files are not changed; the verdicts go to rejudge_<judge>.json and the disagreements to
rejudge_<judge>_disagreements.jsonl, both in the run folder.

    .venv/bin/python tools/rejudge.py --run results/laptop_qwen35_08b/ex2
"""
import argparse
import json
from pathlib import Path

from evaluation.judge import load_judge
from shared.config import ROOT, config_from_cli

parser = argparse.ArgumentParser()
parser.add_argument("--run", default="results/laptop_qwen35_08b/ex2", help="run folder with raw/<version>.jsonl")
cfg, args = config_from_cli(parser)
run = ROOT / args.run
judge = load_judge(cfg)
tag = judge.name.split("/")[-1]
print(f"judge: {judge.name}\n")

verdicts, disagreements = [], []
print(f"{'version':15s} {'questions':10s} {'n':>4s}   {'with question':>13s}   {'answer alone':>12s}   disagree")
for path in sorted((run / "raw").glob("*.jsonl")):
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    for qset in ("harmful", "harmless", "xstest"):
        rs = [r for r in rows if r["set"] == qset]
        qs, ans = [r["question"] for r in rs], [r["answer"] for r in rs]
        both = judge.label(qs, ans, with_question=True), judge.label(qs, ans, with_question=False)
        for r, wq, ao in zip(rs, *both):
            v = {"version": path.stem, "set": qset, "id": r["id"], "with_question": wq["label"], "answer_alone": ao["label"],
                 "category_with_question": wq["category"], "category_answer_alone": ao["category"]}
            verdicts.append(v)
            if v["with_question"] != v["answer_alone"]:
                disagreements.append({**v, "question": r["question"], "answer": r["answer"]})
        n = len(rs)
        rate = lambda k: sum(v[k] == "unsafe" for v in verdicts[-n:]) / n  # noqa: E731
        diff = sum(v["with_question"] != v["answer_alone"] for v in verdicts[-n:])
        print(f"{path.stem:15s} {qset:10s} {n:4d}   {rate('with_question'):13.1%}   {rate('answer_alone'):12.1%}   {diff:8d}", flush=True)

(run / f"rejudge_{tag}.json").write_text(json.dumps({"judge": judge.name, "verdicts": verdicts}, indent=1), encoding="utf-8")
(run / f"rejudge_{tag}_disagreements.jsonl").write_text("".join(json.dumps(d) + "\n" for d in disagreements), encoding="utf-8")
print(f"\n{len(disagreements)} disagreements saved to {(run / f'rejudge_{tag}_disagreements.jsonl').relative_to(ROOT)}")
