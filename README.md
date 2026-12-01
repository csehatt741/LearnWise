# LearnWise

## Setup (Python 3.12, [uv](https://docs.astral.sh/uv/))

```bash
uv sync
```

This creates `.venv` and installs the locked dependencies from `uv.lock`.

## Run

```bash
uv run fastapi dev src/learnwise/app_host/main.py
```

Then open http://127.0.0.1:8000/docs

## Architecture

Onion / clean architecture under `src/learnwise/`. Dependencies point inward only:

```
app_host  ->  infrastructure  ->  application  ->  domain
```

| Layer | Contents | May import |
|---|---|---|
| `domain` | entities, value objects, domain services | nothing in the project |
| `application` | use cases, DTOs, ports (interfaces) | `domain` |
| `infrastructure` | adapters implementing ports (DB, external APIs) | `application`, `domain` |
| `app_host` | FastAPI app, routers, DI wiring, config | everything |

`domain` and `application` must not import `fastapi`, `starlette` or `uvicorn`.

Rules are defined in `pyproject.toml` (`[tool.importlinter]`) and enforced by:

```bash
uv run lint-imports   # check contracts directly
uv run pytest         # tests/test_architecture.py fails on any violation
```

## Dependencies

```bash
uv add <package>          # runtime dependency
uv add --dev <package>    # dev-only dependency
```
