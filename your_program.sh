#!/bin/sh
set -eu
source_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PYTHONSAFEPATH=1 PYTHONPATH="$source_dir" exec "${PYTHON:-python3}" -m app.main "$@"
