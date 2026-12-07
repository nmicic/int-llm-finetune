#!/bin/sh
# The command block of tests/tools/flags/README.md ("GPU checks"), verbatim, one check per invocation:
#   sh rev8_checks.sh a|b|c|d|e      (run from the repo root)
R='--data data/capital_edit.json --train mlp@17 --steps 12 --lr-codes 1 --extra-bits 0'
R="$R --deadzone-q8 4096 --gemm int8 --eval-every 12"
run() {  # run NAME ARGS...: finetune.py on the GPU host, output in results/rev8-checks/NAME
  n=$1; shift   # (the runs before the commit used results/rev8-smoke in place of results/rev8-checks)
  PULL=rev8-checks tools/remote.sh "sh -c '. ./config.local.sh && LOG=results/rev8-checks/$n.log \
tools/locked.sh finetune.py --model \$MODEL_TINYLLAMA --out results/rev8-checks/$n $* $R'"
}
case $1 in
  a) run a-legacy  --name legacy --arm int --legacy ;;
  b) run b-default --name default --arm int ;;
  c) run c-fp64x   --name fp64x --arm fp --fp-dtype float64x ;;
  d) run d-sweep   --sweep tests/tools/flags/rev8_smoke_sweep.txt --arm int ;;   # exit status 3
  e) run e-fp64x-lean --name fp64x-lean --arm fp --fp-dtype float64x --fp-lean \
       --expect-master results/precision-ladder/first/fp64x/results.json ;;
  *) echo "usage: rev8_checks.sh a|b|c|d|e" >&2; exit 2 ;;
esac
