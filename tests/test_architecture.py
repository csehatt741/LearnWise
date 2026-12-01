import subprocess
import sys
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"

# In a subprocess: import-linter reconfigures logging (disable_existing_loggers),
# which would silently switch off this process's loggers for later tests.
LINT = (
    "import sys; from importlinter.cli import lint_imports; "
    "sys.exit(lint_imports(config_filename=sys.argv[1], no_cache=True))"
)


def test_architecture_contracts() -> None:
    """Fails if any import-linter contract in pyproject.toml is broken."""
    result = subprocess.run(
        [sys.executable, "-c", LINT, str(PYPROJECT)], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stdout + result.stderr
