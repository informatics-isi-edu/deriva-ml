# ADR-0021: Design documentation lifecycle

Date: 2026-12-01
Status: Accepted

## Context

By late 2026 deriva-ml's design record was spread across six places:
numbered ADRs in `docs/adr/`, dated brainstorming specs and step-by-step
implementation plans in `docs/superpowers/{specs,plans}/` (plus their
`archive/` folders), scoping notes in `docs/design/`, shipped designs and
audit working drafts in `docs/archive/`, and point-in-time reports in
`docs/audits/`. About 150 documents, 107k lines.

The record had stopped being trustworthy:

- Nearly every "active" spec described code that had already shipped;
  several still said "draft" or "awaiting approval".
- ADRs and later specs contradicted each other in about 25 places. ADR-0006
  and ADR-0008 described designs the code no longer follows; most live
  decisions (the execution registry, the commit bag, Format-B bags, the
  lineage walk rules) were recorded only in specs.
- Archive READMEs made false claims about which document was current, and
  about 20 citations in `src/` and `tests/` pointed at moved files.
- The `deriva-ml-docs` RAG source indexes every `.md` file in the repo, so
  stale specs and plans were served to the MCP assistant as current docs.
- The spec → plan ceremony came from the superpowers tooling, which the
  project no longer uses.

## Decision

1. **Each kind of document has one home.**

   | Directory | Holds |
   |---|---|
   | `docs/adr/` | Accepted decisions — the *why*. Indexed in `docs/adr/README.md`. |
   | `docs/reference/` | Contracts for current behaviour — the *what*, including maintainer implementation contracts such as `denormalization-internals.md`. |
   | `docs/specs/` | Specs for work in flight. |
   | `docs/plans/` | Implementation plans for work in flight. |
   | `docs/specs/archive/` | Specs (and design-bearing plans) for shipped work — history only, indexed in its `README.md`. |
   | `docs/audits/` | Point-in-time audit reports — history only. |

   `docs/superpowers/`, `docs/design/` and `docs/archive/` no longer exist.

2. **ADR conventions.** Files are `NNNN-<kebab-slug>.md` with
   `# ADR-NNNN: <Title>`, a `Date:` and a `Status:` line, and sections
   Context / Decision / Consequences / History. Status is one of
   `Accepted`, `Accepted; amended YYYY-MM-DD`, `Superseded by ADR-NNNN`, or
   `Historical`. ADRs are never renumbered or deleted, because code and
   other repos cite them by number. A correction goes in an
   `## Amendment (YYYY-MM-DD)` section directly under the Status line; the
   original body stays as the record of what was decided then. History
   links the archived specs and PRs the decision came from.

3. **Which document wins.** `docs/reference/` describes what the code
   does; an ADR states what was decided and why. When the code contradicts
   an ADR, either the change was deliberate (amend or supersede the ADR) or
   it is a bug (list it under "Known deviations" in the ADR's
   Consequences and track it as an issue). Archived specs never override
   an ADR or a reference contract.

4. **Lifecycle.** Write a spec in `docs/specs/YYYY-MM-DD-<slug>.md` and, if
   needed, a plan in `docs/plans/` with the same date and slug. When the
   work ships, in the same PR or the next one: record the decision in an
   ADR (new or amended), update `docs/reference/` if the behaviour contract
   changed, move the spec to `docs/specs/archive/` with a line in its
   README, and delete the plan. A plan that was the only design record
   for its work is archived like a spec instead.

5. **Delete, don't stub.** Plans for shipped work, process records
   (inventories, verification logs, sweep checklists) and specs whose
   design was removed, replaced or never shipped are deleted; git keeps
   them. No "moved to" placeholders. Every reference to a moved or deleted
   document is updated in the same PR.

6. **Code cites decisions, not drafts.** Docstrings and comments cite an
   ADR or a `docs/reference/` section. They cite an archived spec only for
   detail the ADR deliberately leaves out.

7. **Archived files keep their basenames**, so a search for a spec's slug
   still finds it after it moves.

## Consequences

- A reader looking for why something is the way it is starts at
  `docs/adr/README.md`; nothing under `docs/specs/archive/` needs to be read
  to understand current behaviour.
- The archive still lives in the repo, so the RAG source still indexes it.
  Excluding `docs/specs/archive/` and `docs/audits/` needs `exclude_paths`
  support in deriva-mcp-core's GitHub crawler (follow-up).
- Many docstrings still cite specs by bare section number ("spec §2.2"),
  with no file name. Repointing them at ADRs is a follow-up.
- `docs/audits/` holds the only record of about 230 untriaged P2/P3
  findings from the 2026-05-22 audit. Once those are triaged into issues
  the directory can be deleted.
- `docs/reference/provenance-contract.md` was left untouched during the
  consolidation because open PR #399 edits it; the corrections it needs
  are listed under Known deviations in ADR-0018.

## History

- Consolidation: this PR (2026-12-01). It moved 47 specs and design-bearing
  plans to `docs/specs/archive/`, deleted 74 files, added ADR-0010 to
  ADR-0021, and amended or superseded ADR-0001 to ADR-0008.
- Supersedes the "archive, never delete" policy of the 2026-05-26 cleanup
  (informatics-isi-edu/deriva-ml#245).
