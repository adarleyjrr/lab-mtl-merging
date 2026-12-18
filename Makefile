PYTHON ?= python3.12
VENV ?= .venv
BIN := $(VENV)/bin
export PYTHONPATH := src

REQUIREMENTS := $(wildcard experiments/*/requirements.txt)
PATHS := $(wildcard src experiments) tests
TESTS := discover -s tests -t .

ifdef EXP
EXPERIMENTS := $(patsubst experiments/%/requirements.txt,%,$(REQUIREMENTS))
ifneq ($(words $(EXP)),1)
$(error Choose one EXP from: $(EXPERIMENTS))
endif
ifneq ($(filter $(EXPERIMENTS),$(EXP)),$(EXP))
$(error Unknown EXP=$(EXP). Available experiments: $(EXPERIMENTS))
endif
REQUIREMENTS := experiments/$(EXP)/requirements.txt
PATHS := $(wildcard src) experiments/$(EXP) tests/experiments/test_$(EXP).py
TESTS := tests.experiments.test_$(EXP)
endif

.PHONY: setup format check

setup:
	@test -x "$(BIN)/python" || $(PYTHON) -m venv "$(VENV)"
	$(BIN)/python -m pip install -r requirements/dev.txt $(addprefix -r ,$(REQUIREMENTS))

format:
	$(BIN)/ruff check --fix $(PATHS)
	$(BIN)/ruff format $(PATHS)

check:
	$(BIN)/ruff check $(PATHS)
	$(BIN)/ruff format --check $(PATHS)
	$(BIN)/basedpyright --pythonpath $(BIN)/python $(PATHS)
ifeq ($(strip $(REQUIREMENTS) $(shell find tests -name 'test*.py')),)
	@echo "No experiments or unit tests yet. Skipping unittest."
else
	$(BIN)/python -m unittest $(TESTS)
endif
