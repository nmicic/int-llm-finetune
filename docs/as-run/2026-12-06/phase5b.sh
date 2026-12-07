#!/bin/sh
cd "$(dirname "$0")/repo" || exit 1
echo "start $(TZ=Europe/Berlin date +%T)"
mkdir -p results/models.rows14 && cp results/models/smol17.check.json results/models.rows14/
ROWS=14 GRAD=0 CHECK=0 MODELS=smol17 OUT=results/models.rows14 ./tools/run_models.sh
echo "PHASE5B_DONE $(TZ=Europe/Berlin date +%T)"
