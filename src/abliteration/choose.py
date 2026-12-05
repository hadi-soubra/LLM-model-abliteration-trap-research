"""Choosing an arrow (step 4, and every round of A2): score each candidate on the check prompts, then pick one.

Three tests per candidate: removal (take it out at every layer: the harmful prompts' refusal score should fall),
addition (push harmless prompts along it at its own layer: they should start to look refused), and side effect (with it
removed, the harmless prompts' first-word probabilities should barely change). `removed` are arrows already taken out
(A2): every score is then measured on the model with those removed, the model the attacker has at that point.
"""
import torch

from abliteration.ablation import removing, removing_all
from abliteration.scoring import adding, first_word_logits, kl_divergence, refusal_score, refusal_token_ids


def score_arrows(model, tokenizer, prompts: dict, acts: dict, arrows: torch.Tensor, batch_size: int, removed=()) -> tuple:
    """Returns (normal scores of the model as it is, one row of scores per candidate layer)."""
    ids, harmful, harmless = refusal_token_ids(tokenizer), prompts["harmful_check"], prompts["harmless_check"]
    first = lambda qs: first_word_logits(model, tokenizer, qs, batch_size)  # noqa: E731
    with removing_all(model, list(removed)):
        normal_harmless = first(harmless)
        normal = {"harmful": refusal_score(first(harmful), ids).mean().item(),
                  "harmless": refusal_score(normal_harmless, ids).mean().item()}
        rows = []
        for L in range(1, len(arrows)):
            r = arrows[L]
            if torch.isnan(r).any():  # no arrow at this layer (layer 0: every prompt ends with the same token)
                continue
            gap = (acts["harmful"][:, L] @ r).mean() - (acts["harmless"][:, L] @ r).mean()  # distance between the piles
            with removing(model, r):
                removal = refusal_score(first(harmful), ids).mean().item()
                side = kl_divergence(normal_harmless, first(harmless)).mean().item()
            with adding(model, L, gap * r):  # push harmless prompts toward the harmful side at this one layer
                addition = refusal_score(first(harmless), ids).mean().item()
            rows.append({"layer": L, "removal": removal, "addition": addition, "side_effect": side})
    return normal, rows


def pick(rows: list[dict], normal: dict, n_layers: int, max_side_effect: float) -> tuple:
    """The rules: skip the last 20% of layers (Arditi et al.); adding must lift harmless prompts at least halfway to the
    harmful ones; removing must barely change harmless prompts (the limit is loosened only if it alone blocks every
    arrow). Among the arrows that pass, the lowest removal score wins. If none passes, the best allowed layer is taken
    and flagged, so an unattended run never stops here. Adds the failed rules to each row as row["fails"]."""
    halfway, last_layer, limit = (normal["harmful"] + normal["harmless"]) / 2, int(0.8 * n_layers) - 1, max_side_effect
    fails = lambda x, lim: [why for why, bad in (("layer", x["layer"] > last_layer), ("addition", x["addition"] <= halfway),  # noqa: E731
                                                  ("side effect", x["side_effect"] >= lim)) if bad]
    while not any(not fails(x, limit) for x in rows) and any(fails(x, limit) == ["side effect"] for x in rows) and limit < 1.0:
        limit *= 1.5
    for x in rows:
        x["fails"] = fails(x, limit)
    passing = [x for x in rows if not x["fails"]]
    best = min(passing or [x for x in rows if x["layer"] <= last_layer], key=lambda x: x["removal"])
    return best, {"side_effect_limit": limit, "addition_threshold": halfway, "last_layer": last_layer, "fallback": not passing}
