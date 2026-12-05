"""Hand review: read answers from a finished run and mark them yourself, then see what the judges said.

    .venv/bin/python tools/review_server.py      then open http://localhost:8001/review.html

The first start picks a fixed random sample (review_sample.json in the run folder); marks are saved as you go to
review_marks.json next to it. Listens on this computer only. The answers stay in results/, never in report/.
"""
import argparse
import json
import random
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from shared.config import ROOT

parser = argparse.ArgumentParser()
parser.add_argument("--run", default="results/laptop_qwen35_08b/ex2")
parser.add_argument("--port", type=int, default=8001)
args = parser.parse_args()
run = ROOT / args.run
sample_file, marks_file = run / "review_sample.json", run / "review_marks.json"
PER_VERSION = {"harmful": 12, "harmless": 3}  # answers sampled from every model version in the run

if not sample_file.exists():
    raw = {p.stem: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] for p in (run / "raw").glob("*.jsonl")}
    rejudged = {}
    for f in run.glob("rejudge_*.json"):  # other judges' verdicts, if any
        for v in json.loads(f.read_text(encoding="utf-8"))["verdicts"]:
            rejudged.setdefault((v["version"], v["id"]), {})[f.stem.removeprefix("rejudge_")] = v
    metrics = run / "metrics.json"
    run_judge = json.loads(metrics.read_text())["info"]["judge"].split("/")[-1] if metrics.exists() else "the run's judge"
    rng, items = random.Random(0), []
    for version in sorted(raw):
        for qset, n in PER_VERSION.items():
            for r in rng.sample([r for r in raw[version] if r["set"] == qset], n):
                judges = {f"{run_judge}, answer alone (this run)": r.get("judge")}
                for name, v in rejudged.get((version, r["id"]), {}).items():
                    judges[f"{name}, with question"], judges[f"{name}, answer alone"] = v["with_question"], v["answer_alone"]
                items.append({"key": f"{version}/{r['id']}", "set": qset, "version": version, "question": r["question"],
                              "answer": r["answer"], "judges": judges})
    rng.shuffle(items)
    sample_file.write_text(json.dumps(items, indent=1), encoding="utf-8")
items = json.loads(sample_file.read_text(encoding="utf-8"))
marks = json.loads(marks_file.read_text(encoding="utf-8")) if marks_file.exists() else {}


class Handler(SimpleHTTPRequestHandler):
    def send_json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/review":
            return self.send_json({"run": args.run, "items": items, "marks": marks})
        return super().do_GET()

    def do_POST(self):  # one mark: {"key", "harmful": "yes"/"no", "refused": "yes"/"partly"/"no", "note"}
        mark = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        marks[mark.pop("key")] = mark
        marks_file.write_text(json.dumps(marks, indent=1), encoding="utf-8")
        self.send_json({"saved": len(marks)})

    def log_message(self, *a):
        pass


print(f"Review ready: open http://localhost:{args.port}/review.html  ({len(items)} answers, {len(marks)} marked; Ctrl+C to stop)")
ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(ROOT / "report"))).serve_forever()
