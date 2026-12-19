#!/usr/bin/env bash
# Apply the installed MoDiff runtime profile environment, then run one command.
set -euo pipefail

if (( $# == 0 )); then
  echo "Usage: ./scripts/with-runtime-env.sh <command> [args...]" >&2
  exit 2
fi

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MANAGED_PYTHON="$PROJECT_ROOT/.venv/bin/python"
if [[ ! -x "$MANAGED_PYTHON" ]]; then
  if [[ "${MODIFF_RUNTIME_PROFILE:-}" != "amd-rocm-linux" ]]; then
    exec "$@"
  fi
  MANAGED_PYTHON="$(command -v python3)"
fi

# The OS loader reads LD_LIBRARY_PATH at exec. Use the same profile resolver
# as the supervisor and the native developer entrypoint before starting it.
exec "$MANAGED_PYTHON" -c '
import os
from pathlib import Path
import sys

project = Path(sys.argv[1])
sys.path.insert(0, str(project))
from modiff.runtime_environment import configure_allocator, configure_launch_profile

environment = os.environ.copy()
# With an explicit Ryzen profile and no managed venv, python3 is only
# bootstrapping the command. Its Torch wheel can differ from the worker.
if os.access(project / ".venv/bin/python", os.X_OK):
    configure_allocator(environment)
configure_launch_profile(environment, venv=project / ".venv", project=project)
os.execvpe(sys.argv[2], sys.argv[2:], environment)
' "$PROJECT_ROOT" "$@"
