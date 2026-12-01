# LearnWise

## Setup (Python 3.12, [uv](https://docs.astral.sh/uv/))

```bash
uv sync
```

This creates `.venv` and installs the locked dependencies from `uv.lock`.

## Run

```bash
uv run fastapi dev src/learnwise/main.py
```

Then open http://127.0.0.1:8000/docs

## Dependencies

```bash
uv add <package>          # runtime dependency
uv add --dev <package>    # dev-only dependency
```
