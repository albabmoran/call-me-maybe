# call me maybe

argparse
uv
.toml
uv.lock
env

## uv
- `uv init`: initialize project and create .toml
- `uv add <package>`: install library to .venv and add to .toml
- `uv run *.py`: activates environment, installs missing dependencies, executes
- `uv sync`: recreates identical .venv from .lock file --> clone

## next step
- Create mask
- Verify using Numpy (apply mask and take higher logit)
- Create state machine and verify in consequence