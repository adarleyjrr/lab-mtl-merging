# lab-mtl-merging

Experiments on merging single-task experts into multi-task learning (MTL)
models, starting with YOLO backbones.

## Repository layout

Create the planned directories and model modules as features need them.

```text
lab-mtl-merging/
├── Makefile                # Shared setup, formatting and checks
├── requirements/           # Common runtime, model and development pins
├── src/
│   └── lab_mtl_merging/    # Reusable Python package
│       ├── models/yolo/    # YOLO experts, multi-task models and custom heads
│       │   └── cfg/
│       │       ├── experts/ # Single-task architecture YAMLs
│       │       └── mtl/     # Multi-task architecture YAMLs
│       └── merging/        # Shared merging algorithms
├── deployment/alliance/    # Shared environment setup and Slurm scripts
├── experiments/            # Runnable scripts and configs by research question
├── tests/                  # Automated tests
└── specs/                  # Numbered Spec Kit features and experiment handoffs
```

An experiment can compare multiple models. Link to its scripts and configs from
the corresponding feature directory in `specs/`. Put experiment-specific
regression tests under `tests/experiments/`. Keep model weights and checkpoints
outside Git as described in the [experiment constitution](.specify/memory/constitution.md).

Model YAMLs define the architecture. An experiment's `config.yaml` selects
models, datasets, seeds and training or merging parameters. Keep one-off
architectures in `experiments/<name>/models/` until another experiment uses them.

## Development

Use Python 3.12, Git and GNU Make. Run these commands from the repository root.

```sh
make setup
make check
```

Setup creates or reuses `.venv` and installs the development tools, YOLO and all
experiment requirements. Rerun it after dependency changes. Select
`.venv/bin/python` in your editor. Make commands work without activation.

Use `make format` to apply Ruff fixes and formatting. `make check` runs Ruff
lint and formatting checks, Basedpyright and CPU unit tests offline. For a
real model run, follow the experiment's quickstart.

To work on a single experiment, use the directory name as `EXP`.

```sh
# Example for an experiment named baseline
make setup EXP=baseline
make check EXP=baseline
```

Scoped setup installs the development tools and the selected experiment's
requirements into the same environment. Existing packages remain installed.
Scoped checks and formatting cover `src/`, the selected experiment and its
test module. Use the full checks before finishing Python changes.

## Dependencies

- [base.txt](requirements/base.txt) pins common runtime packages.
- Each model file, such as [yolo.txt](requirements/models/yolo.txt), includes
  `-r ../base.txt` and pins the model's additional dependencies.
- Each experiment has a file like `experiments/<name>/requirements.txt`.
  Include one `-r ../../requirements/models/<model>.txt` line per model and add
  any experiment-specific pins. Paths are relative to the including file.
- [dev.txt](requirements/dev.txt) pins the development tools separately.

The YOLO smoke test builds YOLOv8n from the architecture YAML bundled with
Ultralytics and runs a CPU prediction on a synthetic image. It needs no
source checkout, dataset or pretrained weights.

The Makefile discovers `experiments/<name>/requirements.txt` automatically.
Use a Python module name for each experiment and put its regression tests in
`tests/experiments/test_<name>.py` for scoped checks.

## Start a feature

This repo uses [Spec Kit 1.5.1](https://github.com/github/spec-kit/releases/tag/v1.5.1)
and two shared experiment skills. Keep a trusted checkout of `agent-workflows`
beside `lab-mtl-merging` under the same parent directory. The relative links in
`.agents/skills/` use that checkout directly. Verify both links from the root
before starting a new agent session.

```sh
test -r .agents/skills/experiment-start/SKILL.md &&
  test -r .agents/skills/experiment-closeout/SKILL.md
```

1. Read the [constitution](.specify/memory/constitution.md). Invoke
   [$experiment-start](.agents/skills/experiment-start/SKILL.md) with a
   standalone question or an approved vault motivation, its vault-relative
   path and full commit ID. Identify the vault root locally. The skill uses
   `$speckit-specify` for a new numbered feature or reuses a matching spec.
2. Run `$speckit-plan`, then `$speckit-tasks`. Review the plan and tasks.
3. Within the approved scope, run `$speckit-implement`, execute the experiment
   and record the evidence. Run `$speckit-converge`. If it appends tasks,
   implement them and repeat the check.
4. After clean convergence, run
   [$experiment-closeout](.agents/skills/experiment-closeout/SKILL.md) to
   verify the evidence, record the disposition and reconcile the
   [handoff](docs/handoff-template.md) with the source note.

A request to start or complete an experiment also selects the corresponding
skill automatically. Start, explicit pause and resume update status only in
the vault, with a reason for a pause. Closeout returns a concise conclusion
and evidence reference. Planning and preliminary results stay local.
Standalone experiments never require a vault.
