# Fulcrum working agreement

Read [the accepted architecture](docs/architecture/fulcrum.md) and
[the current experiment](docs/architecture/current.md) before planning changes.
Check the actual code, git status and recent commits against the handoff. Preserve
unrelated local edits. The user's latest explicit direction takes precedence.

- Continue the current experiment unless the user redirects the work. State the
  observed failure, the layer that owns it and how the result will be measured.
- Keep the accepted architecture stable. Before changing a boundary, show a
  reproducible limitation, compare options against the same evidence and discuss
  the decision with the user. Avoid a new roadmap for an implementation issue.
- Prefer Rust for time-critical work. Keep modules focused and use the existing
  interfaces. No robotics-specific model training, scene-specific solutions or
  simulator answers in the controller. Use MCP for requested live VLM trials.
- Test the affected behavior and preserve earlier capabilities. Keep first attempts,
  failures and retries distinct. Report live inference separately from replay.
- Make focused, tested local commits as work progresses. At each meaningful
  checkpoint update the current experiment with evidence, unresolved risks and
  the next executable step. Link results to the revision tested. Do not claim a
  pass for an unrun check. Do not push without authorization.
