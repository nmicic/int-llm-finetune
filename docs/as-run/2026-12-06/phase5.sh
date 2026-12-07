#!/bin/sh
cd "$(dirname "$0")/repo" || exit 1
echo "start $(TZ=Europe/Berlin date +%T)"
GRAD=0 CHECK=0 MODELS=smol17 STEPS=32 ./tools/run_models.sh
echo "smol17 done $(TZ=Europe/Berlin date +%T)"
passed() { python3 -c "import json,sys; s=json.load(open(sys.argv[1]))['summary'][0]; sys.exit(0 if s['first_pass_step'] else 1)" "$1" 2>/dev/null; }
for m in smol135 smol360; do
  DZ=2048 CHECK=0 MODELS=$m OUT=results/models.dz2048 ./tools/run_models.sh
  if passed results/models.dz2048/$m/probe/results.json; then echo "$m: dz2048 passed"; continue; fi
  echo "$m: dz2048 no pass, trying 1024 $(TZ=Europe/Berlin date +%T)"
  DZ=1024 CHECK=0 MODELS=$m OUT=results/models.dz1024 ./tools/run_models.sh
done
echo "PHASE5_DONE $(TZ=Europe/Berlin date +%T)"
