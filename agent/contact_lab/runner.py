"""Run a feedback episode. The policy sees only the adapter sample stream."""

from .evaluation import score


def run(lab, travel, effort, folder=None, *, movie_factory=None, controller=None):
    import json
    import subprocess
    from pathlib import Path
    from contextlib import ExitStack
    from .video import Movie

    plan = dict(task=lab.task, travel=travel, effort=effort)
    binary = controller or (
        Path(__file__).resolve().parents[2] / "target/release/contact_controller"
    )
    trace = []
    with ExitStack() as stack:
        if folder:
            folder.mkdir(parents=True)
            movie = stack.enter_context((movie_factory or Movie)(folder, lab.scene))
        policy = stack.enter_context(
            subprocess.Popen(
                [binary], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
            )
        )
        stack.callback(policy.stdin.close)
        print(json.dumps(plan), file=policy.stdin, flush=True)
        for i in range(1602):
            f = lab.sense()
            print(json.dumps(f), file=policy.stdin, flush=True)
            line = policy.stdout.readline()
            if not line:
                raise ValueError("Rust controller rejected input")
            c = json.loads(line)
            row = dict(
                t=round(lab.d.time, 4),
                **f,
                **{k: v for k, v in c.items() if k != "edge"},
                target_edge=c["edge"],
            )
            trace.append(row)
            if folder and i % 8 == 0:
                movie.write(lab.image(), row)
            if c["done"]:
                break
            lab.apply(c)
        result = dict(
            **plan,
            scene=lab.scene,
            phase=c["phase"],
            sim_s=trace[-1]["t"],
            **score(lab, trace, plan),
        )
        if folder:
            result["folder"] = str(folder)
            movie.finish(lab.image(), trace[-1], result["success"])
            (folder / "result.json").write_text(json.dumps(result, indent=2))
            (folder / "trace.json").write_text(json.dumps(trace))
        return result
