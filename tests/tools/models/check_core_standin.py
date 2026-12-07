"""Stand-in for tools/check_core.py in the sandbox of tests/tools/models: sandbox.sh copies it there as
tools/check_core.py. It takes the core flags of intft/flags.py (so a refused combination exits 2, as there) and
--model, --out, --no-selftest (other check_core.py flags are accepted and ignored), and writes --out: the argv it
got, the core options those flags give, and a passing check in the shape tools/summarize_models.py reads.
Environment: SB_CHECK_ERROR=NAME  for the model folder named NAME, the JSON records an "error" and the exit
             status is 1, as check_core.py records an error.
             SB_CHECK_SKIP=NAME   for the model folder named NAME, the JSON records a skipped float64 reference
             (refs_skipped, as check_core.py records one) and the exit status is 3.
Exit status: 0 written; 1 an error recorded; 2 refused arguments (argparse); 3 written, a reference skipped.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "intft"))
import flags  # noqa: E402  (intft/flags.py, standard library only)


def main():
    p = argparse.ArgumentParser(description="check_core.py stand-in (tests/tools/models)")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-selftest", action="store_true")
    flags.add_core_flags(p)
    a, _ = p.parse_known_args()
    out = dict(argv=sys.argv[1:], core_options=flags.core_options(a), format="sandbox", train="all@1")
    error = os.environ.get("SB_CHECK_ERROR") == a.model.name
    if error:
        out["error"] = "RuntimeError: sandbox: the core check failed (SB_CHECK_ERROR)"
    else:
        out["grad_check"] = dict(tensors={"model.layers.1.mlp.up_proj.weight": dict(
            cos=1 - 1e-7, rel_l2=1e-4, sign_agree=0.9999, sign_agree_weighted=0.99999)})
        out["first_answer_logits"] = dict(top1_agree=6, n=6, max_abs_diff=0.001, mean_kl=1e-7)
        out["int_vs_fp_answers"] = dict(identical={"edit_train": 6}, counts={"edit_train": 6})
    skipped = not error and os.environ.get("SB_CHECK_SKIP") == a.model.name
    if skipped:
        out["refs_skipped"] = {"fp64xn": "norms: sandbox (SB_CHECK_SKIP)"}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print("check stand-in:", " ".join(sys.argv[1:]))
    print("error" if error else "a reference skipped" if skipped else "check passed")
    return 1 if error else 3 if skipped else 0


if __name__ == "__main__":
    sys.exit(main())
