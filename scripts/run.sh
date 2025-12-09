#!/usr/bin/env bash
set -e
CMD=$1
CONFIG=configs/experiment.yaml

if [ "$CMD" == "build_index" ]; then
  python -m src.indexer --config $CONFIG
elif [ "$CMD" == "serve" ]; then
  uvicorn src.server:app --host 127.0.0.1 --port 8000 --reload
else
  echo "Usage: $0 {build_index|serve}"
fi
