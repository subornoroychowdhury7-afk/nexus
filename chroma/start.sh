#!/bin/sh
set -eu

DATA_PATH="${PERSIST_DIRECTORY:-/chroma/chroma}"
mkdir -p "$DATA_PATH"
python /app/seed_chroma_server.py
exec chroma run --path "$DATA_PATH" --host 0.0.0.0 --port "${PORT:-8000}"
