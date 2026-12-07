"""Recompute the memory records of tools/memory_report.py (results/cost-first/memory.*.json) from the model's
shapes, without PyTorch: every count and byte total the README's memory figures come from.

The shapes are the record's describe() block (hidden D, layers L, heads H, kv heads Gk, head dim hd) and two
sizes it does not hold, derived from the recorded counts and required to be whole numbers: the MLP width
I = gate weights / (L D) and the vocabulary V = head weights / D. The number of int8 limbs per weight, n,
is the one key of by_limbs ("2 limbs"). Rules, each an exact equality:
  - matrix groups: exactly q, k, v, o, gate, up, down (L matrices each) and head (1 matrix), with
    H hd D, Gk hd D, Gk hd D, D H hd, I D, I D, D I weights per layer and V D for the head; bytes n x weights;
  - by_limbs: 7L + 1 matrices, the sum of the weights, n x that in bytes, equal to weight_bytes;
  - embedding: 2 V D bytes (int16 codes); vectors: 8 (2L + 1) D bytes (int64 norm weights: two per layer and
    the final norm, no biases); tables: pow2 8 x 63 and tab 8 x 1025 bytes, tables_bytes their sum;
  - total_bytes = weight_bytes + embedding + vectors + tables_bytes;
  - float32: parameters = projections + head + embedding + norm weights (the head counted once more than a
    tied one: the record's tied_head, untied when absent), parameter_bytes = 4 x parameters;
  - fractions: 7L projection tensors and 2L + 3 others (norms, embedding, head);
  - the trained matrices of `train` ("mlp@N": gate, up and down of layer N): trained_matrices 3,
    trained_weights 3 I D (also in describe), lowest_trained_layer N; integer trained = n x trained_weights
    bytes and frozen = weight_bytes - trained;
  - momentum: int64 (8 bytes) or int32 (4) as describe's state_bits mom, times trained_weights;
  - ratio_integer_weights_to_float32 = total_bytes / parameter_bytes (and ratio_with_momentum_to_float32 =
    (total + momentum) / parameter_bytes where recorded), as the same double.
Not recomputed: `allocated` (measured on the GPU) and `seconds`.

Usage:
    python3 tests/review/check_memory.py [FILE ...]

FILE defaults to every results/cost-first/memory.*.json. Needs only the Python standard library. Under a
second. Read-only. Output: one line per problem, then "check_memory: F files, R values, P problems". Exit 0 no
problem, 1 at least one problem, 2 refused (no file, a file that is not JSON, a record without a field used).
"""
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KINDS = ("q", "k", "v", "o", "gate", "up", "down")


def check(d, rel, say):
    """Compare every recomputed value with the record; `say(label, recomputed, recorded)` counts and reports."""
    ds, it, fp = d["describe"], d["integer"], d["float32"]
    D, L, H, Gk, hd = ds["hidden"], ds["layers"], ds["heads"], ds["kv_heads"], ds["head_dim"]
    w = it["weights"]
    I, r1 = divmod(w["gate"]["weights"], L * D)
    V, r2 = divmod(w["head"]["weights"], D)
    say("gate weights a multiple of L D (I whole)", 0, r1)
    say("head weights a multiple of D (V whole)", 0, r2)
    limbs = list(it["by_limbs"])
    say("one limb count in by_limbs", 1, len(limbs))
    n = int(re.fullmatch(r"(\d+) limbs?", limbs[0]).group(1))
    per = dict(q=H * hd * D, k=Gk * hd * D, v=Gk * hd * D, o=D * H * hd, gate=I * D, up=I * D, down=D * I)
    say("matrix groups", sorted(KINDS + ("head",)), sorted(w))
    for k in KINDS:
        if k in w:
            say(f"{k} matrices", L, w[k]["matrices"])
            say(f"{k} weights", L * per[k], w[k]["weights"])
            say(f"{k} bytes", n * L * per[k], w[k]["bytes"])
    say("head matrices", 1, w["head"]["matrices"])
    say("head bytes", n * V * D, w["head"]["bytes"])
    proj, head, emb, norms = L * sum(per.values()), V * D, V * D, (2 * L + 1) * D
    bl = it["by_limbs"][limbs[0]]
    say("by_limbs matrices", 7 * L + 1, bl["matrices"])
    say("by_limbs weights", proj + head, bl["weights"])
    say("by_limbs bytes", n * (proj + head), bl["bytes"])
    say("weight_bytes", n * (proj + head), it["weight_bytes"])
    say("embedding bytes", 2 * emb, it["embedding"])
    say("vector bytes", 8 * norms, it["vectors"])
    say("tables", {"pow2": 8 * 63, "tab": 8 * 1025}, it["tables"])
    say("tables_bytes", 8 * 63 + 8 * 1025, it["tables_bytes"])
    total = n * (proj + head) + 2 * emb + 8 * norms + 8 * 63 + 8 * 1025
    say("total_bytes", total, it["total_bytes"])
    tied = bool(d.get("tied_head", False))
    params = proj + emb + norms + (0 if tied else head)
    say("float32 parameters" + (" (tied head)" if tied else ""), params, fp["parameters"])
    say("float32 parameter_bytes", 4 * params, fp["parameter_bytes"])
    say("fractions: tensors by kind", [7 * L, 2 * L + 3],
        [sum(c for k, c in d["fractions"].items() if k.startswith("proj")),
         sum(c for k, c in d["fractions"].items() if not k.startswith("proj"))])
    m = re.fullmatch(r"mlp@(\d+)", d["train"])
    say("train of the form mlp@N", True, bool(m))
    if m:
        trained = 3 * I * D
        say("trained_matrices", 3, d["trained_matrices"])
        say("trained_weights", trained, d["trained_weights"])
        say("describe trained_weights", trained, ds["trained_weights"])
        say("lowest_trained_layer", int(m.group(1)), ds["lowest_trained_layer"])
        say("integer trained bytes", n * trained, it["trained"])
        say("integer frozen bytes", n * (proj + head - trained), it["frozen"])
        mom_bits = ds["state_bits"]["mom"]
        width = {64: ("int64", 8), 32: ("int32", 4)}[mom_bits]
        say("momentum dtype", width[0], d["momentum"]["dtype"])
        say("momentum bytes", width[1] * trained, d["momentum"]["bytes"])
    say("ratio_integer_weights_to_float32", total / (4 * params), d["ratio_integer_weights_to_float32"])
    if "ratio_with_momentum_to_float32" in d:
        say("ratio_with_momentum_to_float32", (total + d["momentum"]["bytes"]) / (4 * params),
            d["ratio_with_momentum_to_float32"])
    return f"{rel}: I {I}, V {V}, {n} limbs, total {total:,d} bytes, ratio {total / (4 * params):.6f}"


def main(argv):
    if any(a.startswith("-") for a in argv):
        print(__doc__)
        return 0 if argv in (["-h"], ["--help"]) else 2
    files = [Path(a) for a in argv] or sorted((REPO / "results" / "cost-first").glob("memory.*.json"))
    if not files:
        print("check_memory: refused: no memory.*.json file")
        return 2
    problems = values = 0
    for f in files:
        rel = str(f.resolve().relative_to(REPO)) if f.resolve().is_relative_to(REPO) else str(f)
        bad = []

        def say(label, mine, rec):
            nonlocal values
            values += 1
            if mine != rec:
                bad.append(f"{rel}: {label}: recomputed {mine}, recorded {rec}")
        try:
            line = check(json.loads(f.read_text()), rel, say)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            print(f"check_memory: refused: {rel}: {type(e).__name__}: {e}")
            return 2
        for b in bad:
            print(b)
        problems += len(bad)
        print(line + ("" if not bad else f": {len(bad)} problems"))
    print(f"check_memory: {len(files)} files, {values} values, {problems} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
