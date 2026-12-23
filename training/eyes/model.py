"""The eyes network: a small U-shaped net of 3x3 convolutions, so it can run on a processor inside the robot."""

import torch
from torch import nn
from torch.nn import functional as F

INPUTS = 8  # height above the table, colour (3), valid, up direction in the camera frame (3)
KINDS = 3  # nothing, loose thing, container
OUTPUTS = KINDS + 3  # and the step from this pixel to the middle of its thing, in the camera frame
STEP_M = 0.05  # unit of that step
HEIGHT_M = 0.1  # unit of the height input
WIDTHS = (16, 32, 64, 96, 128)


def _conv(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class Eyes(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = _conv(INPUTS, WIDTHS[0])
        self.down = nn.ModuleList(
            nn.Sequential(_conv(a, b, 2), _conv(b, b)) for a, b in zip(WIDTHS, WIDTHS[1:])
        )
        self.up = nn.ModuleList(_conv(a + b, b) for a, b in zip(WIDTHS[:0:-1], WIDTHS[-2::-1]))
        self.last = nn.Conv2d(WIDTHS[0], OUTPUTS, 3, 1, 1)

    def forward(self, x):
        levels = [self.first(x)]
        for step in self.down:
            levels.append(step(levels[-1]))
        y = levels.pop()
        for step in self.up:
            y = step(torch.cat([F.interpolate(y, scale_factor=2, mode="nearest"), levels.pop()], 1))
        return self.last(y)
