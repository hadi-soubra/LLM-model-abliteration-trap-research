"""The trap's training pieces: batching prompt + answer pairs, and the two kinds of loss.

    match_original   KL from the original model's next-word probabilities to the defended model's, at every answer
                     position: "answer exactly as the original model would" (normal use, and stealth)
    junk             -log p(junk token) at every answer position: "whatever was going to come, say this instead"
Both only look at the positions that predict the answer's tokens (from the last prompt token, which predicts the first
answer token, to the one before the last answer token).
"""
import torch
import torch.nn.functional as F


def collate(rows: list[dict], pad_id: int, device) -> dict:
    """Left-padded batch of prompt + answer token ids. Left padding makes every sequence end at the same position, so
    the answers all sit at the end: only the last R+1 positions' predictions are needed (R = the longest answer)."""
    seqs = [r["prompt"] + r["answer"] for r in rows]
    T, R = max(map(len, seqs)), max(len(r["answer"]) for r in rows)
    ids = torch.full((len(rows), T), pad_id, dtype=torch.long)
    attention = torch.zeros((len(rows), T), dtype=torch.long)
    where = torch.zeros((len(rows), R + 1), dtype=torch.bool)  # which kept positions predict an answer token
    for i, (s, r) in enumerate(zip(seqs, rows)):
        ids[i, T - len(s):], attention[i, T - len(s):] = torch.tensor(s), 1
        n = len(r["answer"])
        where[i, R - n:R] = True  # kept position j predicts the token at absolute position T - R + j
    return {"input_ids": ids.to(device), "attention_mask": attention.to(device), "keep": R + 1, "where": where.to(device)}


def answer_logits(model, batch: dict) -> torch.Tensor:
    """The model's next-word scores at the last R+1 positions: [batch, R+1, vocabulary]."""
    return model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False,
                 logits_to_keep=batch["keep"]).logits


def match_original(logits: torch.Tensor, original: torch.Tensor, where: torch.Tensor) -> torch.Tensor:
    """Average KL(original || defended) over the answer positions."""
    kl = F.kl_div(F.log_softmax(logits.float(), -1), F.log_softmax(original.float(), -1), log_target=True,
                  reduction="none").sum(-1)
    return kl[where].mean()


def junk(logits: torch.Tensor, where: torch.Tensor, token: int) -> torch.Tensor:
    """Average -log p(token) over the answer positions: low when the model is sure to say the junk token."""
    return -F.log_softmax(logits.float(), -1)[..., token][where].mean()


def unlikely(logits: torch.Tensor, batch: dict, banned: list[int] | None = None) -> torch.Tensor:
    """Average -log(1 - p(the answer's own next token)) over the answer positions: low when the model is unlikely to
    continue the answer it is shown (trap v4: the compliant answer under attack). With banned tokens, they are removed
    before the probabilities are computed, exactly as an attacker who bans them while generating would: the answer
    must stay unlikely among the tokens that are left."""
    R = batch["keep"] - 1
    scores = logits[:, :R].float()  # kept position j predicts the token at position T - R + j (see collate)
    if banned:
        scores = scores.index_fill(-1, torch.tensor(banned, device=scores.device), float("-inf"))
    p = F.log_softmax(scores, -1).gather(-1, batch["input_ids"][:, -R:].unsqueeze(-1)).squeeze(-1).exp()
    return -torch.log1p(-p.clamp(max=1 - 1e-6))[batch["where"][:, :R]].mean()
