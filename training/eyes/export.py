"""Write trained weights for the robot: export.py RUN/best.pt OUT.bin [--check FILE.json]

Layout, little endian: "EYES1\\n\\0\\0", then per convolution: inputs, outputs, stride, relu (u32 each),
weights (outputs x inputs x 3 x 3) and biases as f32. Batch normalisation is folded into the weights.
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch
from model import INPUTS, Eyes
from torch import nn


def convolutions(net):
    """(convolution, normalisation or None) in the order the network runs them."""
    pairs = []
    for m in net.modules():
        if isinstance(m, nn.Conv2d):
            pairs.append([m, None])
        elif isinstance(m, nn.BatchNorm2d):
            pairs[-1][1] = m
    return pairs


def folded(conv, norm):
    weight = conv.weight.detach()
    if norm is None:
        return weight, conv.bias.detach()
    scale = norm.weight.detach() / torch.sqrt(norm.running_var + norm.eps)
    return weight * scale[:, None, None, None], norm.bias.detach() - norm.running_mean * scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--check", type=Path, help="also write an input and the output it must give")
    args = parser.parse_args()
    net = Eyes()
    net.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    net.eval()
    with args.out.open("wb") as f:
        f.write(b"EYES1\n\0\0")
        for conv, norm in convolutions(net):
            weight, bias = folded(conv, norm)
            f.write(struct.pack("<4I", conv.in_channels, conv.out_channels, conv.stride[0], int(norm is not None)))
            f.write(weight.numpy().astype("<f4").tobytes())
            f.write(bias.numpy().astype("<f4").tobytes())
    if args.check:
        # The same simple pattern is built in the Rust test.
        h, w = 32, 48
        x = np.fromfunction(lambda c, y, x: np.sin(0.37 * c + 0.21 * y + 0.13 * x), (INPUTS, h, w))
        with torch.no_grad():
            y = net(torch.from_numpy(x[None].astype(np.float32)))[0].numpy()
        args.check.write_text(json.dumps([round(float(v), 5) for v in y.ravel()[::97]]))


if __name__ == "__main__":
    main()
