<!--
Sync Impact Report
Version change — unversioned template → 1.0.0
Modified principles — none, initial adoption
Added sections — Experiment Traceability, Controlled Storage, Governance
Removed sections — none
Deferred items — none
-->

# lab-mtl-merging Experiment Constitution

## Core Principles

### I. Experiment Traceability

Every experiment MUST preserve its original motivation or research question
and maintain a traceable record of its execution.

Every experiment MUST conclude with an evidence-backed finding, its limitations
and an explicit disposition, including when the outcome is inconclusive.

Vault-backed experiments MUST preserve the original motivation ID and maintain
consistent lifecycle statuses between the repository and the vault. Findings
MUST be returned to the corresponding vault document at experiment closeout.

Supporting evidence MUST remain identifiable and verifiable.

### II. Controlled Storage

Keep secrets, credentials, checkpoints and dataset files out of Git. Keep
local datasets and checkpoints in controlled storage, such as the homeserver.
Record dataset and artifact locations with references that authorized agents
can open. Use a source link for external datasets and keep credentials out of
those references.

## Governance

The researcher approves amendments. Use major versions for incompatible changes,
minor versions for additions, and patch versions for clarifications.

**Version**: 1.0.0 | **Ratified**: 2026-12-17 | **Last Amended**: 2026-12-17
