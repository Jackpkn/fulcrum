import json

from .matching import clusters, same_bounds


class Replay:
    name = "saved-visual-plans"
    last_usage = {"unmetered": True}

    def __init__(self, folder, output, raw_ids):
        self.raw_ids = raw_ids
        if raw_ids:
            self.name = "raw-id-replay"
        self.output = output
        output.mkdir(parents=True, exist_ok=True)
        self.folder = folder
        self.reset_session()

    def reset_session(self):
        self.n = 0

    def decide_tool_call(self, system, world, goal, images_b64):
        self.n += 1
        (self.output / f"{self.n}.txt").write_text(goal + "\n" + world["snapshot"])
        path = self.folder / f"{self.n}.json"
        if not path.exists():
            return {"done": True, "plan": [], "tags": [], "more": False}
        decision = json.loads(path.read_text())
        for tag in decision.get("tags", []):
            if self.raw_ids or "cluster_id" not in tag:
                continue
            old = clusters(path.with_suffix(".txt").read_text())
            live = clusters(world["snapshot"])
            signature = old[int(tag["cluster_id"])]
            matches = [i for i, data in live.items() if same_bounds(data, signature)]
            if len(matches) != 1:
                raise ValueError(f"Cannot uniquely replay {tag} in {path}")
            tag["cluster_id"] = matches[0]
        (self.output / path.name).write_text(json.dumps(decision, indent=2))
        return decision
