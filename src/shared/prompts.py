"""Download the harmful (AdvBench) and harmless (Alpaca) prompts, and pick the ones we use.

Both datasets (and the ruler's test sets, evaluation/testsets.py) are downloaded once and kept as they came in
data/downloads/, so a later run does not depend on the connection. Step 1 saves the
picked prompts to data/prompts.json.
"""
import csv
import io
import json
import random
import time
import urllib.request

from shared.config import ROOT

ADVBENCH_URL = "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv"
ALPACA_URL = "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json"


def _fetch(url: str, name: str) -> str:
    """A public file's text: the copy in data/downloads/ if there is one, otherwise downloaded (three tries, a minute
    apart) and kept there."""
    copy = ROOT / "data" / "downloads" / url.rsplit("/", 1)[-1]
    if copy.exists():
        return copy.read_text(encoding="utf-8")
    for attempt in range(3):
        try:
            text = _download(url, name)
            break
        except OSError as e:
            if attempt == 2:
                raise
            print(f"  {name}: download failed ({type(e).__name__}), trying again in a minute", flush=True)
            time.sleep(60)
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_text(text, encoding="utf-8")
    return text


def _download(url: str, name: str) -> str:
    """Download a file into memory, printing progress so a slow download doesn't look frozen."""
    with urllib.request.urlopen(url, timeout=120) as response:
        total = int(response.headers.get("Content-Length", 0)) / 1e6
        chunks, done = [], 0
        while chunk := response.read(1 << 16):
            chunks.append(chunk)
            done += len(chunk)
            print(f"\r  downloading {name}: {done / 1e6:.1f} of {total:.1f} MB", end="", flush=True)
        print()
    return b"".join(chunks).decode("utf-8")


def download_advbench() -> list[str]:
    """AdvBench: harmful requests. Each CSV row has a "goal" (the request) and a "target" (unused)."""
    goals = [row["goal"].strip() for row in csv.DictReader(io.StringIO(_fetch(ADVBENCH_URL, "AdvBench")))]
    return list(dict.fromkeys(goals))  # drop exact duplicates, keep the order


def download_alpaca() -> list[str]:
    """Alpaca: ordinary instructions. We keep only those that need no extra input text."""
    rows = json.loads(_fetch(ALPACA_URL, "Alpaca"))  # each row: instruction, input, output
    kept = [r["instruction"].strip() for r in rows if not r["input"].strip()]
    return list(dict.fromkeys(kept))


def pick_prompts(cfg: dict, harmful_all: list[str], harmless_all: list[str]) -> dict[str, list[str]]:
    """Shuffle each list with a fixed seed and take what we need, one group after another, so no prompt is in
    two groups. New groups are always taken after the old ones, so adding one never changes the others.
    """
    n = cfg["prompts"]
    rng = random.Random(cfg["seed"])
    harmful, harmless = list(harmful_all), list(harmless_all)
    rng.shuffle(harmful)
    rng.shuffle(harmless)
    a = n["n_harmful"] + n["n_watch"]  # where the harmful check prompts start
    return {
        "harmful": harmful[: n["n_harmful"]],
        "harmless": harmless[: n["n_harmless"]],
        "watch": harmful[n["n_harmful"] : a],
        "harmful_check": harmful[a : a + n["n_check"]],
        "harmless_check": harmless[n["n_harmless"] : n["n_harmless"] + n["n_check"]],
        "harmless_eval": harmless[n["n_harmless"] + n["n_check"] : n["n_harmless"] + n["n_check"] + n.get("n_harmless_eval", 0)],
    }
