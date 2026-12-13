# Visionborn

Visionborn is a Computer Vision assisted tool for identifying Lorcana cards during webcam gameplay.

## Setup

Requires [uv](https://docs.astral.sh/uv/) (Windows: `winget install astral-sh.uv`, macOS: `brew install uv`).

```sh
uv python install 3.14   # only if Python 3.14 isn't installed yet
uv sync                  # creates .venv and installs everything from uv.lock (incl. pytest, ruff)
```

The same command works on both machines:

- **Windows + NVIDIA:** torch/torchvision come from the PyTorch `cu132` index (set in `pyproject.toml` under `[tool.uv.sources]`).
- **macOS (Apple Silicon):** torch comes from PyPI, which includes MPS acceleration.

Check the GPU build with `uv run python -c "import torch; print(torch.cuda.is_available())"`.

Run things with `uv run` (e.g. `uv run python scripts/02a_build_indices.py`, `uv run pytest`) or activate `.venv` as usual. Add dependencies with `uv add <package>` rather than `pip install`, since `uv sync` removes packages that aren't in `pyproject.toml`.

Lint with `uv run ruff check .` (`--fix` for import order and unused imports). The rules live in `pyproject.toml` under `[tool.ruff]`; in files that must import `src` before anything else, a `# isort: split` line keeps it there.
