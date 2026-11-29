---
name: wtf-doc-sync
description: Synchronize WTF guides, examples, diagrams and navigation with a stable code diff before commit review, or perform an explicitly requested repository-wide documentation audit.
---

# Documentation sync before commit review

Read [AGENTS.md](../../../AGENTS.md), [project context](../../../docs/project-context.md)
and [site maintenance](../../../docs/documentation-site.md). The developer hands
this skill to one separate agent after code changes stabilize and before commit
review. The doc-sync agent performs the work itself; it does not recursively
spawn agents. This is a bounded handoff, not a permanent watcher or Git hook.

## Scope and ownership

Record the target commit/range or staged/unstaged working-tree scope. Preserve
pre-existing edits and coordinate ownership with the developer/reviewer. Read
actual code, schema, presets, parsers and tests; neither old prose nor a release
note overrides executable behavior. An ordinary handoff follows affected paths
and their dependent guides; a requested whole-repo audit also checks all public
guides, examples and visual families. Do not rewrite every page gratuitously.

Edit documentation, repo-local context and relevant diagram authoring sources.
Do not change simulation/viewer behavior, calibrate settings, launch experiments,
create a release, stage, commit, push or publish as part of documentation sync.
Report a code defect or ambiguous product decision to the developer; do not
silently change code to make a document true. Report unavailable evidence instead
of inventing results. Preserve unrelated developer edits.

## Reconcile the contracts

- Trace config/schema/default resolution through execution, learning, capture,
  restore and playback. Distinguish fresh defaults from low-level/legacy omission,
  preset choices from universal defaults, and current source from published builds.
- Update current usage, API/CLI examples, extension recipes and compatibility notes
  together. Retired features must not remain advertised as active options. Keep
  explicit archived-runtime/rejection guidance and historical replay support clear.
- Check Python/C/C++/CUDA boundaries, independent model ownership, learner-specific
  support, observation signatures, action masks and artifact retention claims.
  Preserve valid historical benchmark hardware, precision and workload limits.
- Inspect linked SVG/HTML/demo labels and flows, not only Markdown. Regenerate
  affected assets from their maintained producers; preserve theme/reduced-motion
  contracts. Label simplified/legacy demonstrations explicitly. Avoid new figures
  where a corrected sentence/table is enough.
- Update existing navigation/home/directory links and generated access catalogs.
  Keep current facts in their canonical guide rather than copying whole sections.
  Use the experimentation register for concise decisions; release records describe
  real implementation history, not every experiment or documentation cleanup.
- Respect publication exclusions. Local paper/experiments/results are not website
  sources; preserve historical observations and do not expose ignored artifacts.

## Validation and handoff

Use checks relevant to the changed documentation. Regenerate the field reference
when schema descriptions change, then validate the current site, not an unrelated
or stale output directory:

```sh
.venv/bin/python -m work.build_config_reference
.venv/bin/python -m unittest tests.test_docs_site tests.test_source_docs
.venv/bin/python -m work.docs_access
.venv/bin/python -m work.check_docs_links --config .cache/zensical.build.toml
.venv/bin/python -m work.docs_access --check
```

Remove obsolete generated catalog links before the first strict build if an asset
was deleted, then let the generator own final catalog contents. Run the affected
visual producer's verification when available. If producer source changes, run
its formatter/syntax checks; docs-only changes do not require training or an
unrelated runtime suite. Coordinate global formatting/build ownership with the
parent so concurrent jobs do not overwrite outputs.

Return a concise handoff: scope audited, code-to-doc mismatches fixed, files and
visuals changed, commands and actual outcomes, and unresolved questions/blockers.
Distinguish mechanical link checks from semantic inspection. The developer passes
this evidence to commit review. If review changes a documented contract, rerun a
focused sync for that delta before commit. A blocked or outstanding sync must not
be reported as complete. If a separate agent is unavailable, report a self-sync;
do not claim independent execution or silently skip the requested handoff.
