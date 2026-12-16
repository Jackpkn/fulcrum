"""Freeze replay inputs independently of run order and output paths."""

from hashlib import sha256
import random

from .panel import EPISODES, key


def archive_digest(views):
    digest = sha256()
    for episode in EPISODES:
        folder = views / key(episode)
        if not (folder / "1.json").is_file():
            raise FileNotFoundError(folder / "1.json")
        for path in sorted(folder.glob("*.json")):
            for source in (path, path.with_suffix(".txt")):
                digest.update(source.relative_to(views).as_posix().encode())
                digest.update(sha256(source.read_bytes()).digest())
    return digest.hexdigest()


def seed_episode(seed, name):
    import numpy as np
    import torch

    value = int.from_bytes(sha256(f"{seed}/{name}".encode()).digest()[:4], "big")
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    return value
