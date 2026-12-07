#!/usr/bin/env python3
"""Show that check_manifest.py catches what it claims to: each case below changes one thing in a copy of
tools/rounds/precision.txt (in a temporary folder, removed afterwards) and expects check_manifest.py to fail with
a line naming it; the last cases expect exit status 2 for manifests it cannot read. Standard library only; it
reads the repo and writes only its temporary folder.

  python3 -B tests/tools/round/check_catches.py

Output: "ok CASE" or "FAIL CASE: why" per case; the last line is "check_catches: all N passed" or
"check_catches: F of N failed".
Exit status: 0 every case passed; 1 a case failed; 2 the manifest has changed so that a case's text is no longer
in it (the case list must follow the manifest).
"""
import contextlib
import importlib.util
import io
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MANIFEST = ROOT / "tools" / "rounds" / "precision.txt"
_spec = importlib.util.spec_from_file_location("check_manifest", HERE / "check_manifest.py")
check_manifest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_manifest)

# (case, text in the manifest, its replacement (the first occurrence is changed), text the FAIL line must hold)
CASES = [
    ("run.sh STEPS", "STEPS=12 EVAL=4 DET", "STEPS=13 EVAL=4 DET", "STEPS='13'"),
    ("run.sh CORE", "\"CORE='--frac 24 --res-frac 32 --grad-bits 32'\" OUT={OUT} RELEASE",
     "\"CORE='--frac 24 --res-frac 32 --grad-bits 40'\" OUT={OUT} RELEASE", "CORE gives"),
    ("regression left out", "gemm-crt=--legacy --gemm crt|", "", "recorded but not rerun ['gemm-crt']"),
    ("regression core options", "f20-g32-int8=--frac 20 --res-frac 28 --grad-bits 32|",
     "f20-g32-int8=--frac 20 --res-frac 28 --grad-bits 40|", "regression f20-g32-int8: core options"),
    ("core options not explicit", "f20-g32-crt=--frac 20 --res-frac 28 --grad-bits 32 --gemm crt",
     "f20-g32-crt=--frac 20 --res-frac 28 --gemm crt", "core options not explicit"),
    ("regression state", "--state act=32,delta=16,grad=16,mom=32'", "--state act=32,delta=16,grad=32,mom=32'",
     "regression pick-narrow: state"),
    ("phase b TRAIN", "PHASES=b TRAIN=mlp@17", "PHASES=b TRAIN=mlp@18", "train 'mlp@18'"),
    ("phase c reference dtype", "\"CHECK_FLAGS='--ref-dtype float64 --no-generate'\"",
     "\"CHECK_FLAGS='--no-generate'\"", "--ref-dtype float32, recorded float64"),
    ("phase c released float", "\"MODEL_FLAGS='phi3=--release-float'\" ", "", "released float False"),
    ("state-ladder reference", "PHASES=l LADDER_REF=results/core-v7-first/state-ladder/results.json",
     "PHASES=l LADDER_REF=results/state-ladder/results.json", "does not hold the recorded state ladder's outcome"),
    ("ladder RUNS", "'fp32 legacy g32 f18-g32 f20-g32", "'fp32 legacy g32 f20-g32", "RUNS"),
    ("ladder DZ", "DZ=4096 GEMM=int8 SWEEP", "DZ=2048 GEMM=int8 SWEEP", "DZ='2048'"),
    ("ladder F64", "\"F64='fp64 fp64x'\"", "F64=fp64x", "F64 'fp64x'"),
    ("push left out", "run: tools/sync.sh push-results results/precision-ladder/first/summary.json\n", "",
     "which no earlier push-results copied"),
    ("uncommitted path", "PREV=results/precision-ladder/first/summary.json",
     "PREV=results/precision-ladder/none/summary.json", "neither under"),
    ("remote.sh without PULL", "run: PULL={PULL} tools/remote.sh OUT={OUT} PHASES=a",
     "run: tools/remote.sh OUT={OUT} PHASES=a", "takes PULL="),
    ("determinism steps", "--steps 3 --deadzone-q8 0 --pairs cuda", "--steps 4 --deadzone-q8 0 --pairs cuda",
     "gpu-host.tiny.json: steps '4'"),
    ("determinism settings", "--pairs cuda:int8,cuda:crt --settings f24-g32,f24-g32+act32",
     "--pairs cuda:int8,cuda:crt --settings f24-g32", "settings 'f24-g32'"),
    ("second machine EXPECT", "EXPECT={OUT}/gpu-host.tiny.json OUT", "EXPECT={OUT}/gpu-host.tiny-wide.json OUT",
     "EXPECT"),
    ("tail float dtype", "phi3=--fp-dtype float32", "phi3=--fp-dtype float64x", "float dtype float64x"),
    ("tail model left out", "qwen3 olmo phi3 jp150 jp440'", "qwen3 olmo phi3 jp150'", "['tail.jp440.json']"),
    ("probe gradient kind", "--wgrad-kind v", "--wgrad-kind k", "--wgrad-kind k"),
    ("probe output outside OUT", "--out {OUT}/smol135.f24-g32.json",
     "--out results/probe-backward/smol135.f24-g32.json", "is not under"),
    ("unknown variable", "CHECK=1 TEST=1 ./run.sh", "CHECK=1 TEST=1 NOPE=1 ./run.sh",
     "does not read NOPE"),
    ("unknown flag", "--steps-from 2 --plain legacy", "--steps-from 2 --nope --plain legacy",
     "defines no flag --nope"),
    ("redirection not moved", " && \\\n  mv {OUT}/summary.md.new {OUT}/summary.md'", "'",
     "is written but not moved into place"),
    ("text WINDOWS", "WINDOWS=8 LEN=96", "WINDOWS=4 LEN=96", "WINDOWS='4'"),
    ("models MODELS", "qwen25 qwen3 olmo phi3'\" \\\n  \"CORE=", "qwen25 qwen3 olmo'\" \\\n  \"CORE=", "MODELS"),
    ("work folder given", "OUT={OUT} RELEASE=1 KEEP=0", "OUT={OUT} TRAINED=runs/x RELEASE=1 KEEP=0",
     "run.sh refuses TRAINED (not taken)"),
    ("release check left out", "OUT={OUT} RELEASE=1 KEEP=0", "OUT={OUT} KEEP=0",
     "the record holds the release check"),
    ("release check twice", "CHECK=1 TEST=1 ./run.sh\n",
     "CHECK=1 TEST=1 ./run.sh\nrun: PULL={PULL} tools/remote.sh OUT={OUT} tools/release_check.sh\n",
     "which run.sh RELEASE=1 checked already"),
    ("compare redirected", "tools/remote.sh python3 -B tools/compare_checks.py {OUT}/check.olmo.default.json \\\n"
     "  results/core-v7-first/check.olmo.default.json --out {OUT}/compare.olmo.default.json\n",
     "tools/remote.sh 'python3 -B tools/compare_checks.py {OUT}/check.olmo.default.json \\\n"
     "  results/core-v7-first/check.olmo.default.json > {OUT}/compare.olmo.default.json.new && \\\n"
     "  mv {OUT}/compare.olmo.default.json.new {OUT}/compare.olmo.default.json'\n",
     "tools/compare_checks.py takes --out FILE"),
]
BROKEN = [
    ("unknown key", "\nmodel: tinyllama\n", "\nmodels: tinyllama\n"),
    ("unknown placeholder", "OUT={OUT} PHASES=a", "OUT={OUTS} PHASES=a"),
    ("trailing backslash", None, "run: true \\\n"),
    ("piece without recorded:", "recorded: results/probe-backward\n", ""),
]


def run(text, folder, name):
    path = Path(folder) / f"{name}.txt"
    path.write_text(text, encoding="utf-8")
    buf, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
        status = check_manifest.main(["--manifest", str(path)])
    path.unlink()
    return status, buf.getvalue() + err.getvalue()


def main():
    base = MANIFEST.read_text(encoding="utf-8")
    missing = [c[0] for c in CASES + BROKEN if c[1] is not None and c[1] not in base]
    if missing:
        print(f"check_catches: the manifest no longer holds the text of: {', '.join(missing)}", file=sys.stderr)
        return 2
    failed = total = 0
    with tempfile.TemporaryDirectory(prefix="check_catches.") as folder:
        for n, (case, old, new, want) in enumerate(CASES):
            total += 1
            status, out = run(base.replace(old, new, 1), folder, f"case{n}")
            fails = [line for line in out.splitlines() if line.startswith("FAIL ")]
            if status == 1 and any(want in line for line in fails):
                print(f"ok {case}")
            else:
                failed += 1
                print(f"FAIL {case}: exit {status}, no FAIL line holding {want!r} ({len(fails)} FAIL lines)")
        for n, (case, old, new) in enumerate(BROKEN):
            total += 1
            text = base + new if old is None else base.replace(old, new, 1)
            status, out = run(text, folder, f"broken{n}")
            if status == 2 and "check_manifest:" in out:
                print(f"ok {case} (exit 2)")
            else:
                failed += 1
                print(f"FAIL {case}: exit {status}, expected 2")
    if failed:
        print(f"check_catches: {failed} of {total} failed")
        return 1
    print(f"check_catches: all {total} passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
