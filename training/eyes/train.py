"""Train the eyes model: train.py RUN DATA... --hours 1. Continues from RUN/last.pt when it exists."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from group import found, group
from model import KINDS, STEP_M, Eyes
from pictures import batch, load
from torch.nn import functional as F

FILES_AT_ONCE = 4
BATCH = 16
HELD_OUT_FILES = 3
KIND_WEIGHT = (0.5, 1.0, 1.0)


def loss_of(out, kind, step, weight):
    kinds = F.cross_entropy(out[:, :KINDS], kind, torch.tensor(KIND_WEIGHT, device=out.device))
    far = F.smooth_l1_loss(out[:, KINDS:], step, reduction="none", beta=0.1).sum(1)
    return kinds + (far * weight).sum() / weight.sum().clamp(min=1)


@torch.no_grad()
def examine(net, rows, device, pictures=90):
    """Things found on spoiled pictures of scenes never trained on, and by plain exact kinds as a check."""
    net.eval()
    r = np.random.default_rng(0)
    torch.manual_seed(0)
    totals = np.zeros(3, int)
    right = seen = 0
    for i in range(0, pictures, 10):
        x, kind, _, _, points, number = batch(rows, torch.arange(i, i + 10), device, r)
        out = net(x)
        guess = out[:, :KINDS].argmax(1)
        right += (guess == kind).sum().item()
        seen += kind.numel()
        votes = (points + out[:, KINDS:] * STEP_M).permute(0, 2, 3, 1).cpu().numpy()
        valid = (x[:, 4] > 0).cpu().numpy()
        for k in range(len(kind)):
            mine = (guess[k] == 1).cpu().numpy() & valid[k]
            groups = np.zeros(mine.shape, np.int32)
            groups[mine] = group(votes[k][mine])
            totals += found(number[k].cpu().numpy() * valid[k], groups)
    net.train()
    return dict(found=totals[0] / totals[1], things=int(totals[1]), groups=int(totals[2]), kind=right / seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("data", type=Path, nargs="+")
    parser.add_argument("--hours", type=float, default=1.0)
    parser.add_argument("--rate", type=float, default=2e-3)
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    folders = [sorted(d.glob("*.npz")) for d in args.data]
    # The last folder has the newest kind of scenes; its first files are kept for the test.
    held = load(folders[-1][:HELD_OUT_FILES])
    files = [f for d in folders[:-1] for f in d] + folders[-1][HELD_OUT_FILES:]
    args.run.mkdir(parents=True, exist_ok=True)
    net = Eyes().to(device)
    best, spent = 0.0, 0.0
    last = args.run / "last.pt"
    if last.exists():
        state = torch.load(last, weights_only=True)
        net.load_state_dict(state["net"])
        best, spent = state["best"], state["spent"]
    optimiser = torch.optim.AdamW(net.parameters(), args.rate, weight_decay=1e-4)
    print(f"{sum(p.numel() for p in net.parameters())} weights, {len(files)} files, {device}", flush=True)
    r = np.random.default_rng(int(spent) + 1)
    start = time.time()
    while (now := spent + time.time() - start) < args.hours * 3600:
        rate = args.rate * 0.5 * (1 + np.cos(np.pi * now / (args.hours * 3600))) + 1e-5
        for g in optimiser.param_groups:
            g["lr"] = rate
        rows = load([files[i] for i in r.choice(len(files), FILES_AT_ONCE, replace=False)])
        losses = []
        for index in torch.from_numpy(r.permutation(len(rows["depth"]))).split(BATCH):
            x, kind, step, weight, *_ = batch(rows, index, device, r)
            loss = loss_of(net(x), kind, step, weight)
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
            losses.append(loss.detach())
        score = examine(net, held, device)
        line = dict(minutes=round((spent + time.time() - start) / 60, 1), loss=round(torch.stack(losses).mean().item(), 3), **score)
        print(json.dumps(line), flush=True)
        if score["found"] > best:
            best = score["found"]
            torch.save(net.state_dict(), args.run / "best.pt")
        torch.save(dict(net=net.state_dict(), best=best, spent=spent + time.time() - start), last)


if __name__ == "__main__":
    main()
