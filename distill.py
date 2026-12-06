"""Distillation: the fast 12.4M brain learns to copy the bigger 24.9M brain (the teacher), keeping its speed.

For every training position the teacher gives its full opinion: how likely each move is, and
win/draw/loss. Those soft answers carry much more information than the single move that was played,
so the student learns the teacher's judgment, not just its top choice.

    student loss = move choice:  50% copy the teacher's move probabilities + 50% the move actually played (winners/drawers)
                   judgment:     50% copy the teacher's win/draw/loss     + 50% Stockfish (or the game result)

Starts from the current fast brain (big2_ckpt.pt). CPU only, low priority. Resumable.
    distill.py train     (HOURS, default 8)
    distill.py export    -> bigbrain_distill/
"""
import json
import math
import os
import sys
import time
from datetime import datetime

import numpy as np

import bigbrain as bb
import resbrain as rb

# TEACHER=0 is the control run for the paper: identical start, schedule, data and step count,
# but no teacher, so any gain over it comes from distillation rather than from extra training.
USE_TEACHER = os.environ.get("TEACHER", "1") != "0"
# RUN=2 etc.: an independent repeat (new data order) that also keeps a playable copy every 20k steps.
RUN = os.environ.get("RUN", "")
TAG = ("distill" if USE_TEACHER else "control") + RUN
CKPT = bb.OUT / f"{TAG}_ckpt.pt"
LOG = bb.OUT / f"{TAG}_log.jsonl"
EXPORT = bb.ROOT / f"bigbrain_{TAG}"
PEAK = 3e-4


def export(model, step):
    bb.EXPORT = EXPORT  # bigbrain.export writes to its module-level EXPORT folder
    bb.export(model, f"{TAG} {step}")
    if RUN:
        bb.EXPORT = bb.ROOT / f"bigbrain_{TAG}_s{step}"
        bb.export(model, f"{TAG} {step}")


def train():
    import torch
    import torch.nn.functional as F

    os.nice(15)
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    games, _ = bb.load_shards("shard_*.npy")
    sf, _ = bb.load_shards("sf_*.npy")
    draw_games, draw_sf = rb.sampler(games), rb.sampler(sf)
    np.random.seed(int(time.time()))

    teacher = None
    if USE_TEACHER:
        teacher = rb.make_model(); teacher.load_state_dict(torch.load(rb.CKPT)["model"]); teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    student = bb.make_model()
    opt = torch.optim.AdamW(student.parameters(), lr=PEAK, weight_decay=1e-4)
    step, STEPS = 0, None
    if CKPT.exists():
        st = torch.load(CKPT); student.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); step, STEPS = st["step"], st["steps"]
        print(f"Resuming at step {step} of {STEPS}", flush=True)
    else:
        student.load_state_dict(torch.load(bb.OUT / "big2_ckpt.pt")["model"])
        print("Student starts as the current fast brain; teacher is the bigger brain", flush=True)
    HALF = int(os.environ.get("BATCH", "512")) // 2
    budget = float(os.environ.get("HOURS", "8")) * 3600

    def lr_at(s):
        return PEAK * (s + 1) / 500 if s < 500 else 1e-5 + 0.5 * (PEAK - 1e-5) * (1 + math.cos(math.pi * min(1.0, s / STEPS)))

    def one_step():
        rg, rs = draw_games(HALF), draw_sf(HALF)
        xg, cg, resg = rb.tensors(rg)
        xs, cs, ress = rb.tensors(rs)
        x = torch.cat([xg, xs]); code = torch.cat([cg, cs]); res = torch.cat([resg, ress])
        logits, value = student(x)
        logp, logv = F.log_softmax(logits, 1), F.log_softmax(value, 1)
        keep = (res != 0).float()
        pol_hard = (F.nll_loss(logp, code, reduction="none") * keep).sum() / keep.sum().clamp_min(1)
        truth = torch.cat([F.one_hot(resg, 3).float(), rb.sf_target(rs, ress)])
        if teacher is None:  # control: the same targets with the teacher's half removed
            return _step(pol_hard - (truth * logv).sum(1).mean())
        with torch.no_grad():
            tp, tv = teacher(x)
            tp, tv = tp.softmax(1), tv.softmax(1)
        pol_soft = -(tp * logp).sum(1).mean()
        val = -((0.5 * tv + 0.5 * truth) * logv).sum(1).mean()
        return _step(0.5 * pol_hard + 0.5 * pol_soft + val)

    def _step(loss):
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0); opt.step()
        return loss.item()

    t0, ema = time.time(), None
    if STEPS is None and os.environ.get("STEPS"):
        STEPS = int(os.environ["STEPS"])  # fixed step count (the control matches the distillation run exactly)
        print(f"{STEPS:,} steps (fixed)", flush=True)
    if STEPS is None:
        for g in opt.param_groups:
            g["lr"] = 1e-7
        for _ in range(3):
            one_step()
        t1 = time.time()
        for _ in range(20):
            one_step()
        per = (time.time() - t1) / 20
        STEPS = int(budget / (per * 1.04))
        print(f"{per:.3f}s per step -> {STEPS:,} steps in {budget / 3600:.1f} h", flush=True)
        t0 = time.time()

    while step < STEPS:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        l = one_step(); step += 1
        ema = l if ema is None else 0.98 * ema + 0.02 * l
        if step % 100 == 0:
            print(f"step {step:>7}/{STEPS}  loss {ema:.3f}  {(time.time() - t0) / 100:.2f}s/step", flush=True); t0 = time.time()
        if step % 2000 == 0 or step == STEPS:
            student.eval()
            with torch.no_grad():
                rv = draw_sf(8192, val=True)
                xv, cv, resv = rb.tensors(rv)
                lv, vv = student(xv)
                p = vv.softmax(1); t = rb.sf_target(rv, resv)
                exp_net, exp_sf = p[:, 2] - p[:, 0], t[:, 2] - t[:, 0]
                rec = {"step": step, "of": STEPS, "loss": round(ema, 4),
                       "policy_acc": round((lv.argmax(1) == cv).float().mean().item(), 4),
                       "judgment_error": round((exp_net - exp_sf).abs().mean().item(), 4),
                       "judgment_sign_agree": round(((exp_net > 0) == (exp_sf > 0)).float().mean().item(), 4),
                       "time": datetime.now().isoformat(timespec="seconds")}
            student.train()
            with open(LOG, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print("EVAL " + json.dumps(rec), flush=True)
            torch.save({"model": student.state_dict(), "opt": opt.state_dict(), "step": step, "steps": STEPS}, CKPT)
        if step % 20000 == 0 or step == STEPS:
            export(student, step)
    print("Done.", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "train":
        train()
    elif cmd == "export":
        import torch
        m = bb.make_model(); st = torch.load(CKPT); m.load_state_dict(st["model"]); export(m, st["step"])
    else:
        print(__doc__)
