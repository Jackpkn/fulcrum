"""Only intended fingertip contact can pass preview."""

from agent.panda_lab.bridge import edge_touch
from agent.panda_lab.garments import tailor
from agent.open_lab.world import garment
from xml.etree import ElementTree
import numpy as np


def test_contact_scope():
    pads = ["bench", "left_left_finger_pad"]
    assert edge_touch("pinch_shirt", "skim hem", pads, -0.0002)
    assert not edge_touch("pinch_shirt", "skim hem", pads, -0.002)
    assert not edge_touch("pinch_towel", "fold", pads, 0)
    assert not edge_touch("egg", "skim hem", pads, 0)
    assert not edge_touch("pinch_shirt", "skim hem", ["bench", "right_link6"], 0)


def test_varied_patterns_preserve_triangles():
    for seed in range(30):
        rng = np.random.default_rng(seed)
        mesh = ElementTree.fromstring(garment(rng))
        tailor(mesh, rng)
        points = np.fromstring(mesh.get("point"), sep=" ").reshape(-1, 3)
        tri = np.fromstring(mesh.get("element"), sep=" ", dtype=int).reshape(-1, 3)
        a, b, c = points[tri].transpose(1, 0, 2)
        assert np.all(np.cross(b - a, c - a)[:, 2] > 0)


def test_unseen_rejects_completed_and_interrupted_runs(tmp_path):
    import pytest
    from scripts.panda_panel import reserve_trial

    (tmp_path / "run").mkdir()
    (tmp_path / "run/request.json").write_text('{"seed": 23}')
    with pytest.raises(ValueError):
        reserve_trial(tmp_path, {"seed": 23})
    reserve_trial(tmp_path, {"seed": 24})
    with pytest.raises(FileExistsError):
        reserve_trial(tmp_path, {"seed": 24})
