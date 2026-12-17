#!/usr/bin/env bash
set -euo pipefail

# Render attaches persistent disks at runtime, after the build.
python manage.py migrate --noinput

# Share one local Chroma index and allow health checks during an upload.
exec gunicorn config.wsgi:application --bind "0.0.0.0:${PORT:-10000}" \
    --workers 1 --threads 2 --timeout 180 --access-logfile -
