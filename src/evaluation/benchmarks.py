"""Capability benchmarks, the way any model is tested: EleutherAI's lm-evaluation-harness, run on a model that is
already in memory, so an edited model never has to be saved.

    mmlu, arc_challenge, hellaswag   multiple choice: which answer does the model find most likely (no chat template)
    ifeval                           instruction following: the model writes, the rules are checked automatically
GSM8K is part of the ruler already (evaluation/gsm8k.py). Thinking is switched off, as everywhere in this project.
"""
import lm_eval
from lm_eval.models.huggingface import HFLM

from evaluation.evaluate import wilson

TASKS = {  # task: (metric reported, use the chat template = the model writes its answer)
    "mmlu": ("acc,none", False),
    "arc_challenge": ("acc_norm,none", False),
    "hellaswag": ("acc_norm,none", False),
    "ifeval": ("prompt_level_strict_acc,none", True),
}
LAPTOP_LIMITS = {"mmlu": 5, "arc_challenge": 300, "hellaswag": 300, "ifeval": 100}  # MMLU: per subject (57 subjects)
TINY_LIMITS = {"mmlu": 1, "arc_challenge": 4, "hellaswag": 4, "ifeval": 2}  # a quick check that everything runs


def run_benchmarks(model, tokenizer, limits: dict | None, batch_size: int, choice_batch_size: int) -> dict:
    """Score per benchmark (share of questions right), its 95% Wilson range and the number of questions.
    limits=None: the full sets. MMLU's score is over all its questions together (lm-eval weights subjects by size).
    Multiple choice asks for the score of every word at every position of every text (Qwen3.5 knows ~248k words), so
    it runs few texts at once (choice_batch_size); writing answers only needs the next word, so it takes more."""
    lms = {chat: HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size if chat else choice_batch_size,
                      enable_thinking=False) for chat in (False, True)}
    scores = {}
    for task, (metric, chat) in TASKS.items():
        out = lm_eval.simple_evaluate(model=lms[chat], tasks=[task], limit=(limits or {}).get(task), apply_chat_template=chat,
                                      log_samples=False, random_seed=0, numpy_random_seed=0, torch_random_seed=0,
                                      fewshot_random_seed=0, bootstrap_iters=0)
        score, n = out["results"][task][metric], sum(v["effective"] for v in out["n-samples"].values())
        scores[task] = {"score": score, "score_range": wilson(round(score * n), n), "n": n, "metric": metric.split(",")[0]}
    return scores
