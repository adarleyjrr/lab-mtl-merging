# Working in this repository

Read the [experiment constitution](.specify/memory/constitution.md) before planning or
running experiments. When resuming a feature, use its numbered directory under
`specs/` and read its current `spec.md`, `plan.md`, and `tasks.md`.

Follow the [repository layout](README.md#repository-layout) when planning features
and adding code, experiment files, or tests.

## Working rules

- Implement and verify requested changes. Summarize them and suggest one short,
  lowercase Conventional Commit subject covering the full pending diff, with no
  body. For example, `chore: share experiment dependencies`.
- Leave changes unstaged and uncommitted. Stage, commit or push only when the
  user explicitly requests that action.
- Run `make setup` once and after dependency changes. Use `make format` for
  automatic fixes. Before finishing Python changes, run `make check` and fix
  failures. Report any checks that could not run and why.
- Keep automated checks on CPU and independent of network access, datasets and
  downloaded weights. Run real-model experiments separately and record evidence
  according to the experiment constitution.

## Dependencies

Follow the [dependency layout](README.md#dependencies). Pin shared runtime,
model and development dependencies in their respective files. Each experiment
includes the requirements of its models and pins only its own additions.
Use the root Makefile for all experiments.

## Experiment lifecycle

Use the linked skills for natural-language experiment requests as well as
explicit skill calls. Read their linked instructions directly if discovery
has not refreshed. If the links are missing, follow the
[checkout instructions](README.md#start-a-feature). Keep ordinary maintenance
outside this workflow.

- For a new experiment use [$experiment-start](.agents/skills/experiment-start/SKILL.md).
  It coordinates `$speckit-specify` once. If specification was invoked directly,
  complete intake in its existing directory. Use the same start skill for
  explicit pause and resume requests.
- Plan and generate tasks within the requested scope. Include execution and
  evidence collection in implementation. Reserve the final return and status
  synchronization for closeout after convergence.
- When asked to complete an experiment, run `$speckit-converge` after
  implementation. Resolve gaps within scope and recheck. After clean convergence
  use [$experiment-closeout](.agents/skills/experiment-closeout/SKILL.md).
  A review-only request ends at review.

For vault-backed experiments this repository opts in to updating the matching
motivation note at start, explicit pause or resume, and closeout. Use the
researcher's designated vault, the cited relative path and matching ID.
Return findings only at closeout. Follow the
[handoff format](docs/handoff-template.md). Never modify unrelated vault
content. Report pending synchronization if the target cannot be verified.

## YOLO and model merging

- Keep code specific to the current experiment. Extract shared functions when
  a second use is clear. Keep behavior in Python and settings in YAML.
- Use a pinned Ultralytics package. Keep any necessary workarounds in the
  YOLO package, document why they exist and test them independently.
- For comparisons, identify the baselines and metrics in the spec. Record
  checkpoint sources, data splits and evaluation settings in the plan.
  Report protocol differences that affect interpretation.
