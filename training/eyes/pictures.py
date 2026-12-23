"""From stored exact pictures to what a real camera would give the network."""

import numpy as np
import torch
from model import HEIGHT_M, STEP_M

THING = 1


def load(paths):
    files = [np.load(p) for p in paths]
    return {k: torch.from_numpy(np.concatenate([f[k] for f in files])) for k in files[0].files}


def rays(focal, h, w, device):
    v, u = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    f = focal[:, None, None]
    return torch.stack([(u + 0.5 - w / 2) / f, (v + 0.5 - h / 2) / f, torch.ones_like(f).expand(-1, h, w)], 1)


def spoil(depth, r):
    """Range noise growing with distance, lost patches, lost edges, and an arm-like blind area now and then."""
    n, h, w = depth.shape
    d = depth.device
    flat = torch.rand(n, 1, 1, device=d) * 0.002
    grow = torch.rand(n, 1, 1, device=d) * 0.002
    out = depth + torch.randn_like(depth) * (flat + grow * depth**2)
    rate = torch.rand(n, 1, 1, device=d) * 0.08
    patches = torch.rand(n, 1, h // 6 + 1, w // 6 + 1, device=d)
    patches = torch.nn.functional.interpolate(patches, scale_factor=6)[:, 0, :h, :w]
    edge = torch.zeros_like(depth, dtype=torch.bool)
    jump_x = (depth[:, :, 1:] - depth[:, :, :-1]).abs() > 0.03
    jump_y = (depth[:, 1:] - depth[:, :-1]).abs() > 0.03
    edge[:, :, 1:] |= jump_x
    edge[:, :, :-1] |= jump_x
    edge[:, 1:] |= jump_y
    edge[:, :-1] |= jump_y
    lost = (patches < rate) | (edge & (torch.rand_like(depth) < torch.rand(n, 1, 1, device=d) * 0.4))
    for i in range(n):
        if r.random() < 0.3:
            x, half = int(r.integers(0, w)), int(r.integers(10, 45))
            lost[i, : int(r.integers(h // 4, h)), max(0, x - half) : x + half] = True
    return torch.where(lost, 0.0, out)


def batch(rows, index, device, r=None):
    """Network input, wanted kind, wanted step and its weight. With `r` the pictures are spoiled at random."""
    take = {k: v[index].to(device) for k, v in rows.items()}
    n = len(index)
    exact = take["depth"].float() / 1e4 if device.type != "mps" else (take["depth"].to(torch.int32)).float() / 1e4
    pose = take["pose"]
    h, w = exact.shape[1:]
    ray = rays(pose[:, 12], h, w, device)
    depth = spoil(exact, r) if r is not None else exact
    up = pose[:, [2, 5, 8]]
    height = torch.einsum("nk,nkhw->nhw", up, ray) * depth + pose[:, 11, None, None]
    colour = take["colour"].permute(0, 3, 1, 2).float() / 255
    if r is not None:
        tilt = torch.randn(n, 1, 1, device=device) * 0.003
        height = height + tilt
        gain = 0.6 + 0.8 * torch.rand(n, 3, 1, 1, device=device)
        colour = (colour * gain + torch.randn_like(colour) * 0.02).clamp(0, 1)
        colour = colour * (torch.rand(n, 1, 1, 1, device=device) > 0.15)
    valid = depth > 0
    height = torch.where(valid, height, 0.0).clamp(-0.05, 0.4) / HEIGHT_M
    x = torch.cat([height[:, None], colour, valid[:, None].float(), up[:, :, None, None].expand(-1, -1, h, w)], 1)
    kind, number = take["kind"].long(), take["number"].long()
    centre = take["centres"][torch.arange(n, device=device)[:, None, None], number].permute(0, 3, 1, 2)
    points = ray * torch.where(valid, depth, exact)[:, None]
    step = (centre - points) / STEP_M
    return x, kind, step, (kind == THING).float(), points, number
