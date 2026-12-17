# Architecture decision records

One file per decision that shapes the code's structure: package boundaries, agent versions, shared runtimes. Feature specs stay in `../specs/`, design docs in `../design/`. An ADR records the decision and why; the design doc next to it holds the detail.

Rules:

- File name: `NNNN-short-title.md`, numbered in order. Numbers are never reused.
- An ADR is not edited after it is Accepted, except its Status line. A new decision gets a new ADR that says which one it supersedes, and the old one's Status becomes `Superseded by NNNN`.
- Status values: `Proposed` (open for review), `Accepted` (Stan approved), `Superseded by NNNN`, `Rejected`.
- Link the Linear issue that carries the work, and the design doc if there is one.

## Index

| ADR | Title | Status | Linear |
|---|---|---|---|
| [0001](0001-package-layers.md) | Package layers and the layer check | Accepted | [STA-247](https://linear.app/stan-ostaszewski/issue/STA-247), [STA-251](https://linear.app/stan-ostaszewski/issue/STA-251) |
| [0002](0002-newest-agent-version-only.md) | Keep only the newest agent versions; no backwards compatibility; the final app ships V1 | Accepted | per deletion, when due |
| [0003](0003-shared-lead-worker-harness.md) | One shared lead-worker harness for every agent | Proposed (awaiting Stan's decision: unify / inject / keep separate) | [STA-258](https://linear.app/stan-ostaszewski/issue/STA-258) |
| [0004](0004-agent-version-name-identity.md) | Agent versions are named by judgement; paid-cache keys use the version name | Accepted | [STA-307](https://linear.app/stan-ostaszewski/issue/STA-307) |
| [0005](0005-experiment-setup-cache.md) | Experiment setups, stage digests, and one mapping path | Proposed | [STA-375](https://linear.app/stan-ostaszewski/issue/STA-375), [STA-376](https://linear.app/stan-ostaszewski/issue/STA-376), [STA-379](https://linear.app/stan-ostaszewski/issue/STA-379) |
| [0006](0006-delineation-arms-and-kb-quality.md) | Delineation arms and the KB-quality table | Proposed | [STA-377](https://linear.app/stan-ostaszewski/issue/STA-377), [STA-378](https://linear.app/stan-ostaszewski/issue/STA-378) |
| [0007](0007-openecg-default-delineator.md) | OpenECG is the only default delineator | Accepted | [STA-366](https://linear.app/stan-ostaszewski/issue/STA-366) |

## Template (Nygard style)

```markdown
# NNNN. Title in a few words

Status: Proposed | Accepted (YYYY-MM-DD, by Stan) | Superseded by NNNN
Date: YYYY-MM-DD
Linear: STA-NNN
Design doc: ../design/<name>.md (optional)

## Context

What forces are at play: the problem, the facts in the code today (with paths), and the constraints. Neutral, no decision yet.

## Decision

What we will do, in active voice: "We will ...".

## Consequences

What becomes easier and what becomes harder, including the follow-up work and the checks that keep the decision true.
```
