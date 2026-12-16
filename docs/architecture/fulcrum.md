# Fulcrum architecture

**Accepted by the project owner on 16 December 2026.** This is the design to
implement across sessions. [Current experiment](current.md) tracks progress.
Partial implementations and experiment results belong there.

A general-purpose VLM supplies semantic understanding and strategy. Fulcrum
executes through geometry, physical reasoning and feedback, without training
a robotics policy or a task-specific grounding probe.

```text
                       USER INSTRUCTION
                               │
                               ▼
                     GENERAL-PURPOSE VLM
                Semantic and strategic reasoning
                               │
                               ▼
                   PHYSICAL TASK COMPILER
                Goals, constraints, motion intent
                               │
             ┌─────────────────┴──────────────────┐
             ▼                                    ▼
    CONTINUOUS WORLD MODEL                EXPERIENCE MEMORY
    Geometry and occupancy                Successful strategies
    Object identity                       Failed approaches
    Motion and uncertainty                Physical properties
    Hidden-space estimates                Recovery experience
             │                                    │
             └─────────────────┬──────────────────┘
                               ▼
                   PREDICTIVE MOTION ENGINE
                 Candidate generation in Rust
               Collision and feasibility checks
                               │
                               ▼
                   REAL-TIME MANIPULATION
                Force, position, slip, tension
                               │
                               ▼
                       ROBOT HARDWARE
                               │
                  Continuous sensor feedback
                               │
                               └──────► World model
```

## Responsibilities and existing code

These are ownership boundaries. The links identify starting points in the
existing implementation. Some capabilities remain experimental.

| Layer | Contract | Code |
|---|---|---|
| VLM | Propose goals, constraints, grasp and motion options. Asynchronous replies refer to an observation. | [Orchestrator](../../agent/async_orchestrator.py) |
| Physical task compiler | Validate structured intent. Reject stale references and unsupported operations before execution. | [Schema](../../agent/motion/schema.py), [continuations](../../agent/planning/continuation.py), [skill programs](../../crates/fulcrum-control/src/skills/program.rs) |
| Continuous world model | Maintain measured poses, identity, occupancy and uncertainty. Keep predictions distinct from observations. Unknown space stays unknown until observed. | [Identity](../../crates/fulcrum-memory/src/tracker.rs), [motion](../../crates/fulcrum-control/src/live/tracking.rs), [scene cache](../../crates/fulcrum-control/src/scene_cache.rs) |
| Experience memory | Retain strategies, failures and measured properties with context. Revalidate prior choices against the current scene. | [Skill cache](../../crates/fulcrum-memory/src/skill_cache.rs), [motion session](../../agent/motion/session.py) |
| Predictive motion engine | Generate alternatives in Rust. Check reach, full-arm and payload clearance, anticipated contact and the next action. | [Proposals](../../crates/fulcrum-control/src/proposals.rs), [swept geometry](../../crates/fulcrum-control/src/swept.rs) |
| Real-time manipulation | Update from measured motion and contact. Verify acquisition, retention, release and task outcome separately. Stop or recover on contradictory evidence. | [Control](../../crates/fulcrum-control/src/kernel.rs), [dual-arm simulation](../../crates/fulcrum-control/src/bin/panda_motion/) |
| Robot and feedback | Report timestamped observations and device capabilities. Keep simulator scoring outside control. Validate hardware separately. | [Driver interface](../../agent/platforms/hardware_adapter.py), [simulation bridge](../../agent/panda_lab/bridge.py) |

## Latency and research decisions

Keep servo control, contact response and command expiry local to the robot.
A remote VLM can propose future actions while local execution remains valid.
Discard stale proposals. If required evidence expires, hold or stop according to
the device's validated behavior. Remote hardware operation remains unvalidated.

Reuse [shared memory](../../crates/fulcrum-shm/src/lib.rs) for same-host
communication where applicable. Its command ring and snapshots already exist.
Other paths, including the simulation bridge and MCP, have different costs.
Keep Python for integration where useful. Measure before moving code to Rust.

No remote transport has been selected. Compare candidates under identical
payloads, jitter, packet loss and disconnects. Measure frame age at execution,
p50/p95/p99 delay, missed deadlines and time to recover. Separate capture,
assignment, inference, transport, native computation and actuation. Never infer
end-to-end latency from a single fast operation.

Evaluate new algorithms against the same traces and unseen layouts. Document
assumptions, units and failure conditions. Keep a change only when the evidence
supports it. Compare with RoboLive and π0.6/π0.7 using matched tasks, timing,
sensors and outcome definitions. A saved-plan replay measures execution only.
