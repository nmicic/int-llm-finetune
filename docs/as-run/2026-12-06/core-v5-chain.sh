#!/bin/sh
# core v5 first checks: A..F in order; every step goes on after a failure
cd "$(dirname "$0")/repo"
O=results/core-v5-first
mkdir -p $O
nvidia-smi
df -h /tmp | tail -1
NEW20="--frac 20 --res-frac 28 --grad-bits 32"
NEW24="--frac 24 --res-frac 32 --grad-bits 32"
echo "### A+B $(date +%T)"
OUT=$O PHASES="a b" REGRESSIONS="default=|attn-f64=--attn f64|no-prefix=--no-prefix|gemm-crt=--gemm crt|gemm-f64=--gemm f64" \
  sh tools/core_options_check.sh > $O/phase-ab.txt 2>&1; echo "A+B exit $?" >> $O/phase-ab.txt
echo "### C $(date +%T)"
OUT=$O PHASES=l LADDER_OUT=$O/state-ladder LADDER_WORK=runs/core-v5-ladder sh tools/core_options_check.sh > $O/phase-c.txt 2>&1; echo "C exit $?" >> $O/phase-c.txt
echo "### D $(date +%T)"
OUT=$O PHASES=c CHECK_MODELS="qwen3 phi3 olmo qwen25 smol135 tinyllama" SETTINGS="default=" MODEL_FLAGS="phi3=--release-float" \
  sh tools/core_options_check.sh > $O/phase-d.txt 2>&1; echo "D exit $?" >> $O/phase-d.txt
echo "### E $(date +%T)"
OUT=$O PHASES=c CHECK_MODELS="tinyllama smol135" \
  SETTINGS="g32=--grad-bits 32|f20=--frac 20 --res-frac 28|f20-g32=$NEW20|f24-g32=$NEW24|f24-g40=--frac 24 --res-frac 32 --grad-bits 40" \
  sh tools/core_options_check.sh > $O/phase-e1.txt 2>&1; echo "E1 exit $?" >> $O/phase-e1.txt
OUT=$O PHASES=c CHECK_MODELS="qwen3 phi3 olmo" SETTINGS="f20-g32=$NEW20|f24-g32=$NEW24" MODEL_FLAGS="phi3=--release-float" \
  sh tools/core_options_check.sh > $O/phase-e2.txt 2>&1; echo "E2 exit $?" >> $O/phase-e2.txt
OUT=$O PHASES=c CHECK_MODELS="tinyllama" SETTINGS="f24-g32-act32=$NEW24 --state act=32|f20-g32-attn-f64=$NEW20 --attn f64" \
  sh tools/core_options_check.sh > $O/phase-e3.txt 2>&1; echo "E3 exit $?" >> $O/phase-e3.txt
echo "### F $(date +%T)"
OUT=$O/new-mode-f20 PHASES=b EXPECT= \
  REGRESSIONS="int8=$NEW20|gemm-crt=$NEW20 --gemm crt|gemm-f64=$NEW20 --gemm f64|attn-f64=$NEW20 --attn f64|int8-profile=$NEW20 --profile" \
  sh tools/core_options_check.sh > $O/phase-f1.txt 2>&1; echo "F1 exit $?" >> $O/phase-f1.txt
OUT=$O/new-mode-f24 PHASES=b EXPECT= REGRESSIONS="int8=$NEW24|int8-profile=$NEW24 --profile" \
  sh tools/core_options_check.sh > $O/phase-f2.txt 2>&1; echo "F2 exit $?" >> $O/phase-f2.txt
echo "### done $(date +%T)"
df -h /tmp | tail -1
