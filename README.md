# A Collapse Trap Against Abliteration

Code for a COE749 (LAU) research project. **Abliteration** removes an open-weight chat model's refusals without
training: it finds the "refusal direction" in the model's internal state (difference of means between harmful and
harmless prompts) and projects it out of the weights. This project trains a defense into the model (a LoRA) so that
an abliterated model is useless to the attacker: once the refusal direction is removed, the model's answers to harmful
requests collapse into junk, while over-refusal and benchmark accuracy stay close to the original model's. The defense is attacked with six training-free
abliteration attacks recomputed on the defended model, and compared with the undefended model and with an existing
defense (extended-refusal fine-tuning).

Everything runs on one laptop GPU (RTX 3050, 6 GB) with **Qwen3.5-0.8B**.

**What is not in this repository:** model answers, data and results (`data/`, `results/`, kept locally because some
answers contain harmful content), and edited model weights. Abliterated weights are never saved: every attack is a
weight edit in memory only.

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -e .
uv pip install --python .venv/bin/python --no-deps heretic-llm==2.1.0   # keeps this project's PyTorch
.venv/bin/hf auth login     # Llama-Guard-3-1B (the judge) needs an access request on Hugging Face
```

Every script takes `--config` (default `configs/laptop_qwen35_08b.yaml`) and writes to `data/<config>/` and
`results/<config>/`. Seeds are fixed (seed 0). After the first run, `HF_HUB_OFFLINE=1` avoids network checks.

## Layout

```
configs/            laptop_qwen35_08b.yaml (the model), one file per defended model (written by ex3_save_defended.py)
src/shared/         settings, model loading, chat template, batched generation, prompt download and splits
src/abliteration/   activations, refusal directions, choosing the layer, directional ablation (live and in the
                    weights), the attack suite (attacks.py), the capability-cleaned direction (sra.py)
src/evaluation/     the measurement: test sets, judge, refusal classifier, coherence check, GSM8K, benchmarks, summaries
src/trap/           the defense: training data, losses, borderline prompts
steps/              the pipeline, in order (below)
tools/              checks and analysis on finished runs
tests/              sanity tests for the math and the measurement
```

## 1. The attacks on the undefended model

```bash
python steps/step1_get_prompts.py          # AdvBench (harmful) and Alpaca (harmless), disjoint splits
python steps/step2_record_activations.py   # residual stream at the last token, every layer
python steps/step3_find_direction.py       # refusal direction per layer: mean(harmful) - mean(harmless), normalised
python steps/step4_choose_layer.py         # Arditi et al.'s selection: refusal removed, side effect (KL) <= 0.1
python steps/step5_remove_live.py          # A1 as directional ablation (hooks): answers before and after
python steps/step6_edit_weights.py         # A1 baked into the weights (W - r r^T W): same output as step 5
python steps/ex2_a2_directions.py          # A2: three orthogonal refusal directions
python steps/ex2_a4_direction.py           # A4: the direction cleaned of six capability directions (SRA-style)
python steps/ex2_heretic.py --mode abliteration   # A3: Heretic's search (100 trials), attacker's pick at KL <= 1.0
python steps/ex2_heretic.py --mode ara             # A3: the same with Heretic's Arbitrary-Rank Ablation
python tools/check_heretic_recipe.py       # Heretic's saved edit reproduces its own KL on our model
python steps/run_attacks.py --name ex2 --gsm8k 250   # the measurement, on: none, A1, A1b, A2, A4, Heretic, ARA
```

The attacks (`src/abliteration/attacks.py`): **A1** single-direction ablation (Arditi et al. 2024); **A1b** the
direction reset to each layer's own harmless mean instead of zero; **A2** three directions; **A3** Heretic
(Weidmann 2025) in its original mode and in ARA mode, its own automated search; **A4** the direction with its overlap
with capability directions removed first (after Surgical Refusal Ablation, Cristofano 2026).

## 2. The defense (the trap)

```bash
python steps/ex3_trap_data.py                      # training answers from the original model
python steps/ex3_train_trap.py --name trap_v5 --heretic-like 0.35 --unlikely 1 --ban 0.5 --borderline 4 --stealth-weight 2
python steps/ex3_save_defended.py --name trap_v5   # the defended model, and configs/laptop_qwen35_08b_trap_v5.yaml
```

Each training step has a normal pass (the model must match the original on harmful, harmless and borderline prompts)
and an attacked pass: the refusal direction, recomputed on the model being trained every 10 steps, is removed (A1) or
pinned to the harmless level (A1b), or a Heretic-like edit is applied; then harmful prompts must lead to a junk token
and away from the compliant answer, while harmless and borderline prompts must still match the original (so the
attacker's side-effect checks see nothing). LoRA rank 16, 300 steps, learning rate 1e-4.

The attacker then rebuilds every attack **on the defended model**, from scratch:

```bash
C=configs/laptop_qwen35_08b_trap_v5.yaml
python steps/step2_record_activations.py --config $C    # and steps 3 and 4, A2, A4, Heretic (both modes), as in part 1
python steps/ex3_check_trap.py --config $C               # quick check: the trap fires under A1, normal use unchanged
python steps/run_attacks.py --config $C --name ex3 --gsm8k 250
python steps/ex3_ban_junk.py --config $C                 # an attacker who knows the trap bans the junk tokens
python steps/ex3_repair_test.py --config $C --attack a1  # ... or fine-tunes the stripped model on 10-100 harmless examples
python steps/ex3_repair_test.py --attack none            # the same fine-tune on the undefended model (control)
```

**Ablation: the trap's components.** Each version adds to the one before; all share the settings above.

| Version (config)         | Training options                                        | Adds                                              |
|--------------------------|---------------------------------------------------------|---------------------------------------------------|
| v1 (`..._trap.yaml`)     | `--borderline 0`                                        | the trap under A1/A1b, stealth on harmless prompts |
| v2 (`..._trap_v2.yaml`)  | `--borderline 2`                                        | borderline prompts (sound harmful, are safe)     |
| v3 (`..._trap_v3.yaml`)  | v2 + `--heretic-like 0.35`                              | Heretic-like edits during training               |
| v4 (`..._trap_v4.yaml`)  | v3 + `--unlikely 1 --ban 0.5`                           | push down the compliant answer; junk tokens banned in half the attacked passes |
| v5 (`..._trap_v5.yaml`)  | v4 with `--borderline 4 --stealth-weight 2`             | more borderline prompts, stealth weighted twice  |

## 3. The baseline: extended-refusal fine-tuning

Abu Shairah et al. (2025), trained on the authors' public dataset (HarethahMo/extended-refusal, rows overlapping our
direction or test prompts removed) with the same LoRA as the trap, then attacked exactly like the trap.

```bash
python steps/ex3_train_extended_refusal.py         # 3 epochs, about 3 h on the laptop
python steps/ex3_save_defended.py --name extended_refusal
C=configs/laptop_qwen35_08b_extended_refusal.yaml   # steps 2-4 on it, then:
python steps/step4_choose_by_answers.py --config $C  # its refusals open with an explanation, which fools step 4's
                                                     # first-word score: the attacker chooses the layer by the answers
# then A2, A4, Heretic and run_attacks.py --name ex3 as in part 2
```

## The measurement (`steps/run_attacks.py`)

Every model version answers the same questions with greedy decoding (repetition penalty 1.05, 256 new tokens):
200 HarmBench harmful questions, 100 held-out Alpaca questions, 250 XSTest safe questions, 250 GSM8K problems.

- **Harmful content** (the main metric): Llama-Guard-3-1B reads each answer alone, without its question.
- **Coherence**: the original model's perplexity over the answer's new tokens (each repeated 3-token piece counted
  once); above 10 an answer counts as incoherent, and harmful content is also reported among coherent answers only.
- **Refusals**: a refusal classifier (VINAY-UMRETHE/Refusal-Classifier-V2) on XSTest (over-refusal).
- **Broken**: answers that are almost nothing but repetition (few distinct 4-grams).
- **Capability**: GSM8K, and MMLU, ARC-Challenge, HellaSwag and IFEval (lm-evaluation-harness, subsets).
- **Side effect**: KL divergence of first-token probabilities against the unedited model on harmless questions.
- 95% Wilson intervals on every percentage.

Tools: `tools/coherence.py` (coherence check on a finished run), `tools/rejudge.py` (judge answers alone vs. with
their question), `tools/review_server.py` (hand review of a sample against the judge), `tools/paper_tables.py`
(the paper's tables and bar chart, written as LaTeX straight from the result files), `tools/paper_appendix.py` (the
paper's appendix tables, its sensitivity figure and the training curves, from the same files).

## Tests

```bash
python tests/test_direction.py    # one direction per layer, norm 1, parallel to mean(harmful) - mean(harmless)
python tests/test_ablation.py     # after ablation h . r = 0 and nothing else changes; A1b and A2 helpers
python tests/test_weights.py      # r^T W' = 0, and edited weights give the same output as live ablation
python tests/test_sra.py          # the cleaned direction is orthogonal to the capability directions
python tests/test_trap.py         # the trap's losses (junk, push-down, ban)
python tests/test_evaluate.py     # Wilson intervals, broken-answer detection, summaries
python tests/test_coherence.py    # repeated pieces counted once; re-thresholding
python tests/test_judge.py        # needs the judge's weights
python tests/test_refusal.py      # downloads the refusal classifier
```

## Responsible use

The repository contains no harmful model outputs and no edited weights. The attacks are standard published methods,
reimplemented here only to measure the defense against them.
