# ADR-0020: Workflow dirty-check scope

Date: 2026-12-01
Status: Accepted

## Context

A `Workflow` records the code that ran as a git URL plus a checksum.
That record only reproduces the run if the checkout matched a commit, so
deriva-ml refuses to start a workflow from a dirty tree. The original
check had three problems. It matched only the `"M "` porcelain code, so
it missed unstaged, untracked, renamed and deleted files. It fired on
output that runs and notebooks write into the repository (findings,
outputs). And its error named only the script, which left users to run
`git status` to see why (#251).

The [provenance contract](../reference/provenance-contract.md) requires
an artifact-producing workflow to carry a well-formed URL and a non-empty
checksum. This ADR records what "clean" means for that purpose.

## Decision

1. **Clean means the whole worktree.**
   `execution/workflow.py::Workflow._github_url` runs
   `git status --porcelain --untracked-files=all` at the repository root.
   Any remaining line marks the run dirty: modified, staged, untracked,
   renamed, deleted or conflicted. The check covers the whole worktree,
   not just the executable, because a script can read any file in its
   repository.
2. **Semantic exclusions.** `Workflow._filter_dirty_paths` drops porcelain
   lines whose path (the destination, for a rename) starts with one of:
   - the defaults in `Workflow._DEFAULT_DIRTY_CHECK_EXCLUSIONS`
     (`findings/`, `outputs/`, `.scratch/`);
   - a prefix from `DERIVA_ML_DIRTY_CHECK_IGNORE` (colon-separated like
     `PATH`; empty entries are ignored).

   These are output-capture directories by convention, not code a
   workflow reads. Prefixes are matched against repository-relative paths.
3. **Name the offenders.** A rejection raises
   `core/exceptions.py::DerivaMLDirtyWorkflowError` with `dirty_paths`.
   The message lists the offending porcelain lines and both escape
   hatches: `DERIVA_ML_ALLOW_DIRTY` and `DERIVA_ML_DIRTY_CHECK_IGNORE`.
4. **The override downgrades to a warning.** When `allow_dirty` is true,
   `Workflow.get_url_and_checksum(executable_path, allow_dirty=...)` logs a
   warning naming up to three offending paths instead of raising. Any of
   these sets it:
   - the `Workflow.allow_dirty` field;
   - `DERIVA_ML_ALLOW_DIRTY=true` (`deriva-ml-run --allow-dirty` sets it);
   - `DERIVA_ML_DRY_RUN=true` (`deriva-ml-run` sets it for a
     `dry_run=True` override).

   The variables are process-wide so tests and CLIs can scope the
   override to one command.
5. **Outside git.** If the code is not in a git worktree,
   `get_url_and_checksum` raises `DerivaMLException`. With `allow_dirty`
   it instead warns and returns an empty URL and an empty checksum.
6. **What is recorded.**
   - URL: `<origin remote>/blob/<last commit touching the file>/<repo-relative path>`.
   - Checksum: `git hash-object` of the file's current bytes. For a
     notebook it is the hash of the `nbstripout` output, so cell outputs
     do not change it.
   - An interactive REPL always counts as dirty and records the
     checksum `"1"`.

   Workflows are deduplicated by checksum (contract).

## Consequences

- A stray untracked file anywhere in the repository blocks a production
  run. This is intended: the recorded commit has to describe everything
  the script could have read.
- Exclusions are top-level prefix matches. `outputs/` exempts
  `<repo>/outputs/` but not `<repo>/sub/outputs/`; projects that use
  other layouts set `DERIVA_ML_DIRTY_CHECK_IGNORE`.
- Two paths bypass the git check by design:
  - a notebook runner can supply `DERIVA_ML_WORKFLOW_URL` and
    `DERIVA_ML_WORKFLOW_CHECKSUM`;
  - the MCP Docker image records its image digest (or git commit)
    instead.

  A `Workflow` loaded from a catalog row keeps its stored URL and
  checksum.
- Known deviations (follow-ups):
  - An `allow_dirty` run outside git records an empty URL and checksum.
    For an artifact-producer that is the degenerate workflow the contract
    calls a hard violation, but nothing writes a durable mark, and the
    audit does not yet check workflow URL and checksum.
  - A script that has never been committed gets an empty commit in its
    URL (`/blob//…`). Without `allow_dirty` the untracked-file check
    catches this; with it, the URL is recorded anyway.

## History

- Design record:
  [dirty-check scoping](../specs/archive/2026-05-27-dirty-check-scoping.md)
- Issue informatics-isi-edu/deriva-ml#251; PR #252.
- Related: ADR-0019 (workflow identity in the provenance closure).
