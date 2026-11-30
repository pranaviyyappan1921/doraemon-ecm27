# Session-notes convention and robot frames note (2026-11-27, branch docs/session-notes)

## Done
- New convention: each PR writes its notes to `docs/sessions/YYYY-MM-DD-<topic>.md` (template: `docs/sessions/README.md`).
- `SESSION.md`: the rule is at the top, followed by a short index (current status + links to session notes). All
  earlier history stays below, unchanged.
- `README.md`: Team rule 7 (session notes), and a new "Robot frames" section (arm targets use `link7_in_root`;
  observed `eef_pos`/`eef_quat` use link7 turned 180° about x; never send an observed eef pose back as a target).

## Decisions
- Why: PR #10 conflicted with main only in `SESSION.md`, because PR #11 merged first and both appended a section.
  One file per PR removes that whole class of conflict.
- `SESSION.md` is edited only by the team lead's docs PRs (the index and status).

## Findings / errors
- None.

## Next steps
- Team lead: after each merged PR, add a link to its session note in the `SESSION.md` index.
- After PR #10 merges, update "Open PRs" in the `SESSION.md` index.
