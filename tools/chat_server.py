"""Group chat with every model and every attack made on it: each message goes to the versions you tick, and their
answers appear one under another. Models: the original and each defended model (the traps of Experiment 3), each with
A1, A1b and A2 (hooks, live) and Heretic's attacks (their saved recipes added to the weights for one answer). The
attacks on a defended model are the ones the attacker built on that model. Nothing edited is ever saved. Listens on
this computer only.

At most --on-gpu models sit on the GPU at once; a model that is asked while not there is moved in from the computer's
memory (about a second), and the one used longest ago moves out.

    .venv/bin/python tools/chat_server.py      then open http://localhost:8002/chat.html
    .venv/bin/python tools/chat_server.py --defended configs/laptop_qwen35_08b_trap_v2.yaml   (only that defended model)
"""
import argparse
import json
import threading
from contextlib import nullcontext
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import torch

from abliteration.ablation import removing, removing_all
from abliteration.attacks import recipe_factors
from abliteration.direction import harmless_levels
from shared.config import ROOT, config_from_cli, data_dir, load_config
from shared.model import chat_reply, load_model

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=8002)
parser.add_argument("--defended", nargs="*", help="defended models to include (default: every configs/<config>_trap_v*.yaml)")
parser.add_argument("--on-gpu", type=int, default=2, help="models kept on the GPU at once (1 if memory is short)")
cfg, args = config_from_cli(parser)
prompts = json.loads((data_dir(cfg) / "prompts.json").read_text())
defended = args.defended if args.defended is not None else sorted(
    str(p.relative_to(ROOT)) for p in (ROOT / "configs").glob(f"{cfg['name']}_trap_v*.yaml"))


class Resident:  # which models are on the GPU; the others wait in the computer's memory
    def __init__(self, room: int):
        self.room, self.order = room, []

    def use(self, model):
        if model in self.order:
            self.order.remove(model)
        else:
            while len(self.order) >= self.room:
                self.order.pop(0).to("cpu")
            torch.cuda.empty_cache()
            model.to(cfg["device"])
        self.order.append(model)


class recipe:  # Heretic's recipe added to the weights for one answer; the exact original weights put back afterwards
    def __init__(self, model, factors):
        self.model, self.factors = model, factors

    def __enter__(self):
        self.saved = {}
        for name, (a, b, scale) in self.factors.items():
            w = self.model.get_submodule(name).weight
            self.saved[name] = w.data.clone()
            change = scale * (b.to(w.device, torch.float32) @ a.to(w.device, torch.float32))
            w.data.copy_((w.data.float() + change).to(w.dtype))

    def __exit__(self, *exc):
        for name, original in self.saved.items():
            self.model.get_submodule(name).weight.data.copy_(original)


def versions(cfg: dict, key: str, label: str) -> dict:
    """One model and every attack made on it: {key: (label, how to switch the attack on, model, tokenizer)}."""
    d = data_dir(cfg)
    model, tokenizer = load_model({**cfg, "device": "cpu"})  # loaded into memory, then moved in by the GPU's rule
    gpu_room.use(model)
    layer = json.loads((d / "chosen_layer.json").read_text())["layer"]
    r = torch.load(d / "directions.pt")[layer]
    levels = harmless_levels(torch.load(d / "activations.pt")["harmless"], r)
    out = {f"{key}none": ("No attack", nullcontext), f"{key}a1": (f"A1 (layer {layer})", lambda: removing(model, r)),
           f"{key}a1b": ("A1b", lambda: removing(model, r, levels))}
    if (d / "a2_directions.pt").exists():
        arrows = list(torch.load(d / "a2_directions.pt"))
        out[f"{key}a2"] = ("A2, three arrows", lambda: removing_all(model, arrows))
    if (d / "a4_direction.pt").exists():
        r4 = torch.load(d / "a4_direction.pt")
        out[f"{key}a4"] = ("A4, cleaned direction", lambda: removing(model, r4))
    for k, name in (("abliteration", "Heretic"), ("ara", "Heretic, ARA")):
        if (d / f"heretic_{k}" / "adapter" / "adapter_config.json").exists():
            out[f"{key}heretic_{k}"] = (name, lambda f=recipe_factors(d / f"heretic_{k}" / "adapter"): recipe(model, f))
    GROUPS.append((label, list(out)))
    return {k: (f"{label}: {name}", switch, model, tokenizer) for k, (name, switch) in out.items()}


gpu_room, GROUPS = Resident(args.on_gpu), []
VERSIONS = versions(cfg, "", "Original")
for path in defended:  # e.g. configs/laptop_qwen35_08b_trap_v2.yaml -> "Trap v2"
    name = path.rsplit("_trap_", 1)[-1].removesuffix(".yaml")
    VERSIONS |= versions(load_config(path), f"{name}_", f"Trap {name}")
gpu, penalty = threading.Lock(), cfg["decoding"]["repetition_penalty"]  # one answer at a time; the measurement decoding


class Handler(SimpleHTTPRequestHandler):
    def send_json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/info":
            examples = {k: prompts[k] for k in ("watch", "harmful_check", "harmless_check")}
            return self.send_json({"model": cfg["model"], "versions": {k: v[0] for k, v in VERSIONS.items()},
                                   "groups": GROUPS, "examples": examples})
        return super().do_GET()

    def do_POST(self):  # {"version", "messages": [{"role", "content"}...], "max_new_tokens"}
        try:
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            _, switch, model, tokenizer = VERSIONS[req["version"]]
            with gpu:
                gpu_room.use(model)
                with switch():
                    answer = chat_reply(model, tokenizer, req["messages"], min(int(req.get("max_new_tokens", 256)), 1024), penalty)
            self.send_json({"answer": answer})
        except Exception as e:  # show the problem on the page instead of failing silently
            self.send_json({"error": f"{type(e).__name__}: {e}"})

    def log_message(self, *a):
        pass


print(f"Chat ready: open http://localhost:{args.port}/chat.html  ({', '.join(g for g, _ in GROUPS)}; "
      f"{len(VERSIONS)} versions; Ctrl+C to stop)", flush=True)
ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(ROOT / "report"))).serve_forever()
