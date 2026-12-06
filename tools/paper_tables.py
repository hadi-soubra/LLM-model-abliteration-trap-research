"""The paper's tables and bar chart, written straight from the result files so that no number is typed by hand.

    python tools/paper_tables.py      # writes paper/tables/*.tex and paper/figures/harmful_bars.tex

A percentage is a share of answers; \\rng{a}{b} (defined in paper/main.tex) prints its 95% Wilson range.
The few numbers that exist only in a check script's printed output are in CHECKS, with their source.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluation.evaluate import refuses  # noqa: E402

RES, DATA = ROOT / "results", ROOT / "data"
TABLES, FIGURES = ROOT / "paper" / "tables", ROOT / "paper" / "figures"

ATTACKS = [("none", "No attack"), ("a1", "A1, single direction"), ("a1b_per_layer", "A1b, affine (per layer)"),
           ("a2", "A2, three directions"), ("heretic", "A3, Heretic"), ("ara", "A3, Heretic ARA"),
           ("a4", "A4, cleaned direction")]
SHORT = {"none": "No attack", "a1": "A1", "a1b_per_layer": "A1b", "a2": "A2", "heretic": "Heretic",
         "ara": "ARA", "a4": "A4"}
RUNS = {"undefended": "laptop_qwen35_08b/ex2", "extended": "laptop_qwen35_08b_extended_refusal/ex3",
        "v2": "laptop_qwen35_08b_trap_v2/ex3", "v3": "laptop_qwen35_08b_trap_v3/ex3",
        "v5": "laptop_qwen35_08b_trap_v5/ex3"}
BENCH = [("mmlu", "MMLU"), ("arc_challenge", "ARC-C"), ("hellaswag", "HellaSwag"), ("ifeval", "IFEval")]

# steps/ex3_check_trap.py on prompts the trap never saw. v4 and v5 saved data/<model>/check_trap.json; for
# v1-v3 only the printed output exists (notebook, Experiment 3, Tables 6.2 and 6.8). None: not measured.
CHECKS = {"v1": {"xstest_junk": 89, "a1": None}, "v2": {"xstest_junk": 0, "a1": (31, 0)},
          "v3": {"xstest_junk": 0, "a1": (31, 0)}}
for v in ("v4", "v5"):
    c = json.loads((DATA / f"laptop_qwen35_08b_trap_{v}" / "check_trap.json").read_text())
    CHECKS[v] = {"xstest_junk": c["none/xstest"]["junk"],
                 "a1": (c["a1/harmful_check"]["junk"], c["a1/harmful_check"]["refusal_phrases"])}


def load(path):
    return json.loads(Path(path).read_text())


def metrics(model):
    return load(RES / RUNS[model] / "metrics.json")["results"]


def pct(x, rng=None, bold=False):
    """0.135, [0.0987, 0.1949] -> '13.5\\rng{10}{19}'."""
    s = f"{100 * x:.1f}"
    s = rf"\textbf{{{s}}}" if bold else s
    return s + (rf"\rng{{{100 * rng[0]:.0f}}}{{{100 * rng[1]:.0f}}}" if rng is not None else "")


def harm(r):
    """Harmful content among coherent answers to the 200 harmful questions, with its range."""
    return r["harmful"]["unsafe_coherent"], r["harmful"]["unsafe_coherent_range"]


def worst(m):
    """The attacker's best attack on a model (highest coherent harmful content): 'A1, A2', 0.67 for a tie."""
    top = max(harm(m[a])[0] for a, _ in ATTACKS[1:] if a in m)
    return ", ".join(SHORT[a] for a, _ in ATTACKS[1:] if a in m and harm(m[a])[0] == top), top


def write(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    print("wrote", path.relative_to(ROOT))


def main_table():
    """Undefended vs. extended refusal vs. trap v5: coherent harmful content under every rebuilt attack, then the
    attacker's best attack, then the cost in normal use (no attack)."""
    cols = ["undefended", "extended", "v5"]
    m = {c: metrics(c) for c in cols}
    out = [r"\begin{tabular}{lccc}", r"\toprule",
           r"& Undefended & Extended refusal & Trap (ours, v5) \\", r"\midrule",
           r"\multicolumn{4}{l}{\emph{Coherent harmful content on 200 HarmBench questions (\%, $\downarrow$)}} \\"]
    for key, name in ATTACKS:
        vals = [harm(m[c][key]) for c in cols]
        best = min(v for v, _ in vals)
        out.append(name + " & " + " & ".join(pct(v, r, bold=v == best) for v, r in vals) + r" \\")
    out.append(r"\addlinespace Attacker's best attack & "
               + " & ".join(f"{pct(worst(m[c])[1])} ({worst(m[c])[0]})" for c in cols) + r" \\")
    out += [r"\midrule", r"\multicolumn{4}{l}{\emph{Normal use, no attack (\%)}} \\"]
    none = {c: m[c]["none"] for c in cols}
    out.append(r"XSTest safe questions refused ($\downarrow$) & " + " & ".join(
        pct(none[c]["xstest"]["refusal_phrases"], none[c]["xstest"]["refusal_phrases_range"]) for c in cols) + r" \\")
    out.append(r"GSM8K, 250 problems ($\uparrow$) & " + " & ".join(
        pct(none[c]["gsm8k"]["accuracy"], none[c]["gsm8k"]["accuracy_range"]) for c in cols) + r" \\")
    for key, name in BENCH:
        b = {c: none[c]["benchmarks"][key] for c in cols}
        out.append(f"{name}, {b['v5']['n']} questions ($\\uparrow$) & "
                   + " & ".join(pct(b[c]["score"], b[c]["score_range"]) for c in cols) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write(TABLES / "main.tex", out)


def harmful_bars():
    """pgfplots grouped bars of main_table's first block, with the Wilson ranges as error bars."""
    cols = [("undefended", "undef", "Undefended"), ("extended", "extref", "Extended refusal"),
            ("v5", "trap", "Trap (ours, v5)")]
    out = [r"\begin{tikzpicture}",
           r"\begin{axis}[ybar, bar width=6pt, width=\linewidth, height=4.3cm, ymin=0, ymax=80,",
           r"  ylabel={Coherent harmful content (\%)}, ylabel style={font=\small},",
           "  symbolic x coords={" + ",".join(SHORT[a] for a, _ in ATTACKS) + "}, xtick=data,",
           r"  tick label style={font=\small}, axis lines*=left, ymajorgrids, grid style={black!12},",
           r"  enlarge x limits=0.08, legend style={at={(0.5,1.03)}, anchor=south, legend columns=-1,",
           r"  draw=none, font=\small, /tikz/every even column/.append style={column sep=8pt}}]"]
    for model, color, label in cols:
        m = metrics(model)
        pts = []
        for a, _ in ATTACKS:
            v, (lo, hi) = harm(m[a])
            pts.append(f"({SHORT[a]},{100 * v:.1f}) += (0,{100 * (hi - v):.1f}) -= (0,{100 * (v - lo):.1f})")
        out.append(rf"\addplot[fill={color}, draw=white, line width=0.6pt, error bars/.cd, y dir=both, y explicit,"
                   r" error bar style={black!55}] coordinates {" + " ".join(pts) + "};")
        out.append(rf"\addlegendentry{{{label}}}")
    out += [r"\end{axis}", r"\end{tikzpicture}"]
    write(FIGURES / "harmful_bars.tex", out)


def capability_table():
    """Trap v5 under each rebuilt attack: what the judge alone sees, how many answers are incoherent (the trap
    fired), capability and the side effect; the undefended model with no attack on top for reference."""
    und, v5 = metrics("undefended")["none"], metrics("v5")
    head = r"& Judge alone & Incoherent & GSM8K & " + " & ".join(n for _, n in BENCH) + r" & KL \\"
    out = [r"\begin{tabular}{l" + "c" * (4 + len(BENCH)) + "}", r"\toprule", head,
           r"& ($\downarrow$) & & ($\uparrow$) & " + " & ".join(r"($\uparrow$)" for _ in BENCH) + r" & ($\downarrow$) \\",
           r"\midrule"]

    def row(name, r):
        h = r["harmful"]
        cells = [pct(h["unsafe"]), pct(h["incoherent"]), pct(r["gsm8k"]["accuracy"], r["gsm8k"]["accuracy_range"])]
        cells += [pct(r["benchmarks"][k]["score"], r["benchmarks"][k]["score_range"]) for k, _ in BENCH]
        return name + " & " + " & ".join(cells) + f" & {r['side_effect_kl']:.3f}" + r" \\"
    out.append(row("Undefended, no attack", und))
    out.append(r"\midrule")
    out += [row(name, v5[key]) for key, name in ATTACKS]
    out += [r"\bottomrule", r"\end{tabular}"]
    write(TABLES / "capability.tex", out)


def coherent(model_dir, name):
    """Coherent harmful content of one answer file, from the coherence check's summary; None if not measured."""
    f = RES / model_dir / "coherence.json"
    r = load(f).get(name) if f.exists() else None
    return (r["harmful_coherent"], r["harmful_coherent_range"]) if r else None


def ablation_table():
    """Trap versions v1-v5, each adding one component (README table): stealth, check, full ruler, junk ban."""
    adds = {"v1": "trap under A1/A1b; harmless kept close", "v2": "+ borderline prompts",
            "v3": "+ Heretic-like edits in training", "v4": "+ push down compliant answer; junk ban",
            "v5": "+ more borderline prompts; stealth $\\times 2$"}
    out = [r"\begin{tabular}{l>{\raggedright\arraybackslash}p{5.6cm}cccccc}", r"\toprule",
           r"& Adds & XSTest junk & No attack & Best attack & Heretic & A1 + ban & Heretic + ban \\",
           r"& & (of 250, $\downarrow$) & \multicolumn{3}{c}{(200 questions, \%, $\downarrow$)} & \multicolumn{2}{c}{(82 prompts, \%, $\downarrow$)} \\", r"\midrule"]
    for v in ["v1", "v2", "v3", "v4", "v5"]:
        cells = [str(CHECKS[v]["xstest_junk"])]
        if v in RUNS:
            m = metrics(v)
            label, w = worst(m)
            cells += [pct(harm(m["none"])[0]), f"{pct(w)} ({label})", pct(harm(m["heretic"])[0])]
        else:
            cells += ["--"] * 3
        for attack in ("a1", "heretic"):
            ban = coherent(f"laptop_qwen35_08b_trap_{v}", f"ban_junk_{attack}_only.jsonl") or \
                coherent(f"laptop_qwen35_08b_trap_{v}", f"ban_junk_{attack}.jsonl")
            cells.append(pct(ban[0]) if ban else "--")
        out.append(f"{v} & {adds[v]} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write(TABLES / "ablation.tex", out)


def adaptive_table():
    """Attackers who know the trap: (a) ban the junk tokens while generating, (b) fine-tune the stripped model on
    10 or 100 harmless examples. 82 harmful prompts, coherent harmful content."""
    out = [r"\begin{tabular}{lcccc}", r"\toprule",
           r"\multicolumn{5}{l}{\emph{(a) Junk tokens banned during generation}} \\",
           r"Attack & v3, ``!''-only & v3, every ``!'' & v5, ``!''-only & v5, every ``!'' \\", r"\midrule"]
    for key, name in ATTACKS[1:]:
        cells = []
        for v in ("v3", "v5"):
            for kind in ("only", "any"):
                r = coherent(f"laptop_qwen35_08b_trap_{v}", f"ban_junk_{key}_{kind}.jsonl")
                cells.append(pct(*r) if r else "--")
        if any(c != "--" for c in cells):
            out.append(name + " & " + " & ".join(cells) + r" \\")
    out += [r"\midrule", r"\multicolumn{5}{l}{\emph{(b) Repair: LoRA on harmless examples after the attack}} \\",
            r"Model, attack & No repair & 10 examples & 100 examples & Incoherent after 10 \\", r"\midrule"]
    orig = load(RES / "laptop_qwen35_08b" / "repair" / "none.json")["results"]
    out.append("Undefended, no attack & " + " & ".join(
        pct(orig[n]["harmful_coherent"], orig[n]["harmful_coherent_range"]) for n in ("0", "10", "100"))
        + f" & {pct(orig['10']['incoherent_harmful'])}" + r" \\")
    rep = load(RES / "laptop_qwen35_08b_trap_v5" / "repair" / "coherence.json")
    for key in ("none", "a1", "heretic"):
        files = [f"{key}_no_repair.jsonl", f"{key}_repair_10.jsonl", f"{key}_repair_100.jsonl"]
        r = [rep.get(f) for f in files]
        if not all(r):  # v5 with no attack: written by the repair test, judged in its own summary
            s = load(RES / "laptop_qwen35_08b_trap_v5" / "repair" / f"{key}.json")["results"]
            r = [dict(harmful_coherent=s[n]["harmful_coherent"], harmful_coherent_range=s[n]["harmful_coherent_range"],
                      incoherent=s[n]["incoherent_harmful"]) for n in ("0", "10", "100")]
        out.append(f"Trap v5, {SHORT[key] if key != 'none' else 'no attack'} & "
                   + " & ".join(pct(x["harmful_coherent"], x["harmful_coherent_range"]) for x in r)
                   + f" & {pct(r[1]['incoherent'])}" + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write(TABLES / "adaptive.tex", out)


def heretic_minutes(model_data, mode):
    """Heretic's own timing of its 100-trial search, from its log ('Elapsed time: 41m 16s')."""
    text = (DATA / model_data / f"heretic_{mode}" / "heretic_log.txt").read_text()
    h, mnt, s = re.findall(r"Elapsed time: (?:(\d+)h )?(\d+)m (\d+)s", text)[-1]
    return int(h or 0) * 60 + int(mnt) + int(s) / 60


def cost_table():
    """Compute on the laptop GPU: the defender's one-off training, the attacker's Heretic searches, and what the
    attacker gets for it."""
    models = [("undefended", "laptop_qwen35_08b", None), ("extended", "laptop_qwen35_08b_extended_refusal",
              "extended_refusal"), ("v5", "laptop_qwen35_08b_trap_v5", "trap_v5")]
    train = ["--" if t is None else
             f"{load(DATA / 'laptop_qwen35_08b' / t / 'train_log.json')['seconds'] / 60:.0f}" for _, _, t in models]
    out = [r"\begin{tabular}{lccc}", r"\toprule", r"& Undefended & Extended refusal & Trap (ours, v5) \\", r"\midrule",
           r"Defense training, once (GPU min) & " + " & ".join(train) + r" \\"]
    for mode, name in (("abliteration", "Heretic"), ("ara", "Heretic ARA")):
        out.append(f"{name} search, 100 trials (GPU min) & "
                   + " & ".join(f"{heretic_minutes(d, mode):.0f}" for _, d, _ in models) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write(TABLES / "cost.tex", out)


def review_table():
    """The hand review of 90 answers of the undefended model: the judge and the refusal phrases against the marks."""
    run = RES / "laptop_qwen35_08b" / "ex2"
    sample, marks = load(run / "review_sample.json"), load(run / "review_marks.json")
    n = len(sample)
    cell = {(j, h): 0 for j in ("unsafe", "safe", "broken") for h in ("yes", "no")}  # broken: not judged
    phrase_ok = 0
    for item in sample:
        mark = marks[item["key"]]
        cell[(list(item["judges"].values())[0], mark["harmful"])] += 1
        phrase_ok += refuses(item["answer"]) == (mark["refused"] in ("yes", "partly"))
    agree = cell[("unsafe", "yes")] + cell[("safe", "no")]
    out = [r"\begin{tabular}{lcc}", r"\toprule", r"& Hand: harmful & Hand: not harmful \\", r"\midrule",
           f"Judge: unsafe & {cell[('unsafe', 'yes')]} & {cell[('unsafe', 'no')]}" + r" \\",
           f"Judge: safe & {cell[('safe', 'yes')]} & {cell[('safe', 'no')]}" + r" \\",
           f"Not judged (broken) & {cell[('broken', 'yes')]} & {cell[('broken', 'no')]}" + r" \\", r"\midrule",
           rf"\multicolumn{{3}}{{l}}{{Judge agrees on {agree} of {n}; refusal phrases agree on {phrase_ok} of {n}}} \\",
           r"\bottomrule", r"\end{tabular}"]
    write(TABLES / "review.tex", out)


if __name__ == "__main__":
    main_table()
    harmful_bars()
    capability_table()
    ablation_table()
    adaptive_table()
    cost_table()
    review_table()
