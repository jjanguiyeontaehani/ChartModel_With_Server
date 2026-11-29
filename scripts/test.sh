#!/usr/bin/env sh
# Full local test run (CPU only, synthetic data, no network, no training on real data).
# Usage (repo root):  sh scripts/test.sh [extra pytest args]
# Needs:              uv sync --extra web --extra dev   (or an env with those packages)
set -e
cd "$(dirname "$0")/.."
python -m pytest "$@"
(cd web_app && python manage.py test)
