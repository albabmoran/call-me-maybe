UV          := uv
PYTHON      := python
MODULE      := src

FUNCTIONS   ?= data/input/functions_definition.json
INPUT       ?=
OUTPUT      ?=

GREEN       := \033[1;32m
BLUE        := \033[1;34m
YELLOW      := \033[1;33m
RESET       := \033[0m

MYPY_FLAGS  := --warn-return-any \
               --warn-unused-ignores \
               --ignore-missing-imports \
               --disallow-untyped-defs \
               --check-untyped-defs

ARGS        := $(if $(FUNCTIONS),--functions_definition $(FUNCTIONS)) \
               $(if $(INPUT),--input $(INPUT)) \
               $(if $(OUTPUT),--output $(OUTPUT))

install:
	@if ! command -v uv >/dev/null 2>&1; then \
		echo "$(YELLOW) -> uv not found. Installing...$(RESET)"; \
		$(PYTHON) -m pip install uv; \
	fi
	@echo "$(BLUE) -> Installing project dependencies with uv $(RESET)"
	@$(UV) sync
	@echo "$(GREEN) -> Installation Complete!$(RESET)"

run:
	@echo "$(BLUE) -> Running $(MODULE) $(RESET)"
	@$(UV) run $(PYTHON) -m $(MODULE) $(ARGS)

debug:
	@echo "$(BLUE) -> Starting the debugger (PDB) $(RESET)"
	@$(UV) run $(PYTHON) -m pdb -m $(MODULE) $(ARGS)

clean:
	@echo "$(YELLOW) -> Deleting Temporary Files and Cache $(RESET)"
	@find . -type d -name "__pycache__" -exec rm -rf {} +
	@find . -type d -name ".mypy_cache" -exec rm -rf {} +
	@find . -type d -name "output" -exec rm -rf {} +
	@find . -type f -name "*.pyc" -delete
	@find . -type f -name ".python-version" -delete
	@echo "$(GREEN) -> Cleaning complete!$(RESET)"

fclean: clean
	@echo "$(YELLOW) -> Deleting .venv $(RESET)"
	@find . -type d -name ".venv" -exec rm -rf {} +
	@echo "$(GREEN) -> Exhaustive cleaning complete!$(RESET)"

lint:
	@echo "$(YELLOW) -> Passing the Linter (flake8 and Mypy) $(RESET)"
	@$(UV) run flake8 . --exclude=.venv,llm_sdk
	@$(UV) run mypy . $(MYPY_FLAGS) --exclude=llm_sdk --follow-imports=silent
	@echo "$(GREEN) -> Clean, well-typed code!$(RESET)"

lint-strict:
	@echo "$(YELLOW) -> Passing the STRICT Linter (flake8 and Mypy) $(RESET)"
	@$(UV) run flake8 . --exclude=.venv,llm_sdk
	@$(UV) run mypy . --strict --exclude=llm_sdk --follow-imports=silent
	@echo "$(GREEN) -> Perfect! Code is 100%% strict and well-typed!$(RESET)"

.PHONY: install run debug clean lint lint-strict