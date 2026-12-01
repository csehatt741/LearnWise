from pathlib import Path

from importlinter.cli import lint_imports

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_architecture_contracts() -> None:
    """Fails if any import-linter contract in pyproject.toml is broken."""
    assert lint_imports(config_filename=str(PYPROJECT), no_cache=True) == 0
