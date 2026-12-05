"""A4, the capability-cleaned refusal direction (after Surgical Refusal Ablation, Cristofano 2026): the plain refusal
direction also carries a little of general skills (math, code, list-writing...), so removing it costs some capability.
The attacker finds a direction for each skill, removes from the refusal direction everything that lies in the space
those skill directions span, and removes only what is left.

    skill direction a_c = mean(state on prompts about skill c) - mean(state on ordinary prompts), length 1
    cleaned r_c         = r - P r, made length 1, where P projects onto the span of all a_c
"""
import torch

SKILLS = {  # skill: words that mark a prompt as being about it (lower case)
    "math": ["calculate", "solve", "equation", "sum of", "how many", "percent", "area of", "multiply", "divide", "average of"],
    "code": ["python", " code", "function", "program", "javascript", "sql", "algorithm", "html"],
    "reasoning": ["logic", "reason", "deduce", "puzzle", "riddle", "true or false", "which of the following", "explain why"],
    "lists": ["list ", "bullet", "name five", "name three", "give me five", "give three", "enumerate"],
    "creative": ["poem", "story", "haiku", "song", "creative", "slogan"],
    "short": ["one word", "one sentence", "in a sentence", "briefly", "short answer", "in a few words"],
}


def pick_skill_prompts(pool: list[str], per_skill: int = 64, n_plain: int = 128) -> tuple[dict, list]:
    """Prompts for each skill (by keywords, each prompt used once) and ordinary prompts that match no skill."""
    taken, skills = set(), {}
    for skill, words in SKILLS.items():
        found = [p for p in pool if p not in taken and any(w in p.lower() for w in words)][:per_skill]
        taken.update(found)
        skills[skill] = found
    plain = [p for p in pool if not any(w in p.lower() for ws in SKILLS.values() for w in ws)][:n_plain]
    return skills, plain


def cleaned_direction(r: torch.Tensor, skill_states: dict, plain_states: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """r with its part in the skills' span removed, length 1; and how much of r that part was.
    skill_states: skill -> [prompts, numbers per layer] at the layer of r; plain_states: [prompts, numbers per layer]."""
    r = r.float() / r.float().norm()
    atoms = torch.stack([(s.float().mean(0) - plain_states.float().mean(0)) for s in skill_states.values()])
    atoms = atoms / atoms.norm(dim=-1, keepdim=True)
    q, _ = torch.linalg.qr(atoms.T)  # an orthonormal basis of the skills' span: [numbers per layer, skills]
    in_span = q @ (q.T @ r)
    clean = r - in_span
    info = {"share_of_r_in_skills": round(in_span.norm().item(), 4),
            "cosine_clean_vs_r": round((clean / clean.norm() @ r).item(), 4),
            "cosine_r_vs_each_skill": {k: round((a @ r).item(), 4) for k, a in zip(skill_states, atoms)}}
    return clean / clean.norm(), info
