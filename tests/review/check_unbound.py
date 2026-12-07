"""A static check for UnboundLocalError: a function's local name read before the function binds it.

Python makes a name local to a function when the function binds it anywhere (assignment, def, class, import,
for, with ... as, except ... as, :=, match capture), unless it is declared global or nonlocal. A read of
such a name that comes, in source order, before every binding of it in that function raises
UnboundLocalError when it runs, even if a global of the same name exists (the kind of defect a nested def
placed after its first call produced). For every function and lambda of every .py file under the folders
given (default: intft/ and tools/ of the repo), this check parses the source with ast (nothing is imported
or run) and reports each such read, as FILE:LINE FUNCTION NAME, with the line of the first binding.

Source order: a read counts as before a binding when it starts before the binding takes effect. An
assignment (=, +=, annotated) and := bind at the end of their statement or expression, so `x = x + 1`
reads x first; += reads its target too. def, class, import, for, with and except bind at their target.
Nested functions, lambdas, classes and comprehensions are scopes of their own and are checked on their
own; their decorators, defaults, base classes and the first iterator of a comprehension are read in the
enclosing function and checked there. A read in a loop body before a binding later in the same body
counts, since the first pass of the loop reads it unbound unless a branch prevents it: such a case, when
deliberate, goes in ACCEPTED below with the reason.

Pass rule: every finding is in ACCEPTED, and every ACCEPTED entry is still found (a stale entry fails, so the
list stays exact); and the check passes its own SELF_TEST first: eleven small sources (a def after its call,
`x = x + 1`, +=, an import after its use, a loop, a default read by the enclosing function; and six safe
forms) must give exactly the findings listed. Today's intft/ and tools/ give no finding.

Usage:
    python3 tests/review/check_unbound.py [FOLDER ...]

Needs only the Python standard library. Under a second. Output: one line per problem, then
"check_unbound: N functions in M files, K findings (A accepted); self-test S cases; P problems".
Exit 0 no problem, 1 at least one problem, 2 refused (a folder that does not exist, or a file that does not
parse).
"""
import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT = ("intft", "tools")
# (file relative to the repo, function, name) -> why the read before the binding is safe
ACCEPTED = {}
# The check on itself: (source, the (function, name) findings it must give, exactly)
SELF_TEST = [
    ("def f():\n    g()\n    def g():\n        return 1\n", {("f", "g")}),               # a def after its call
    ("x = 0\ndef f():\n    x = x + 1\n    return x\n", {("f", "x")}),                  # the value is read first
    ("def f():\n    n += 1\n    return n\n", {("f", "n")}),                               # += reads its target
    ("def f():\n    os.getcwd()\n    import os\n", {("f", "os")}),
    ("def f(xs):\n    for v in xs:\n        if v:\n            print(prev)\n        prev = v\n", {("f", "prev")}),
    ("def f():\n    def g(k=z):\n        return k\n    z = 1\n", {("f", "z")}),           # a default, read by f
    ("def f():\n    y = (lambda: w)()\n    w = 2\n    return y\n", set()),                # a lambda's own scope
    ("def f():\n    def g():\n        return h()\n    def h():\n        return 1\n    return g()\n", set()),
    ("def f(a):\n    global q\n    print(q)\n    q = a\n", set()),
    ("def f(xs):\n    ys = [y for y in xs]\n    y = 3\n    return ys, y\n", set()),           # a comprehension's own
    ("def f(a):\n    a = a + 1\n    with open(a) as h:\n        b = h.read()\n    return b\n", set()),
]

SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef, ast.ListComp, ast.SetComp,
          ast.DictComp, ast.GeneratorExp)
LATE = (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.NamedExpr)


def pos(node, end=False):
    return (node.end_lineno, node.end_col_offset) if end else (node.lineno, node.col_offset)


def outer_parts(node):
    """The parts of a nested scope's node that the enclosing function evaluates."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        a = node.args
        parts = list(a.defaults) + [d for d in a.kw_defaults if d is not None]
        if not isinstance(node, ast.Lambda):
            parts += list(node.decorator_list) + ([node.returns] if node.returns else [])
            parts += [x.annotation for x in a.posonlyargs + a.args + a.kwonlyargs if x.annotation]
        return parts
    if isinstance(node, ast.ClassDef):
        return list(node.decorator_list) + list(node.bases) + [k.value for k in node.keywords]
    return [node.generators[0].iter]                                # a comprehension


def scan(fn):
    """(reads, bindings, declared) of one function's own scope: reads and bindings as {name: [position]}."""
    reads, binds, declared = {}, {}, set()

    def bind(name, at):
        binds.setdefault(name, []).append(at)

    def walk(node, late_at=None):
        for child in ast.iter_child_nodes(node):
            visit(child, late_at)

    def visit(node, late_at):
        if isinstance(node, SCOPES):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bind(node.name, pos(node))
            for part in outer_parts(node):
                visit(part, late_at)
            return
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            declared.update(node.names)
            return
        if isinstance(node, LATE):
            at = pos(node, end=True)
            if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                reads.setdefault(node.target.id, []).append(pos(node.target))
            walk(node, at)
            return
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                reads.setdefault(node.id, []).append(pos(node))
            else:
                bind(node.id, late_at or pos(node))
            return
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name != "*":
                    bind((alias.asname or alias.name).split(".")[0], pos(node))
            return
        if isinstance(node, ast.ExceptHandler) and node.name:
            bind(node.name, pos(node))
        if isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            bind(node.name, pos(node))
        if isinstance(node, ast.MatchMapping) and node.rest:
            bind(node.rest, pos(node))
        walk(node, late_at)

    if isinstance(fn, ast.Lambda):
        visit(fn.body, None)
    else:
        for stmt in fn.body:
            visit(stmt, None)
    return reads, binds, declared


def findings(src, rel):
    tree = ast.parse(src, rel)
    out, nfun = [], 0
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        nfun += 1
        a = fn.args
        params = {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs}
        params |= {x.arg for x in (a.vararg, a.kwarg) if x}
        reads, binds, declared = scan(fn)
        name = getattr(fn, "name", "<lambda>")
        for var, places in binds.items():
            if var in declared or var in params:
                continue
            first = min(places)
            for r in sorted(reads.get(var, ())):
                if r < first:
                    out.append((rel, name, var, r[0], first[0]))
                    break
    return out, nfun


def main(argv):
    if any(a.startswith("-") for a in argv):
        print(__doc__)
        return 0 if argv in (["-h"], ["--help"]) else 2
    folders = [Path(a) if Path(a).is_absolute() else REPO / a for a in (argv or DEFAULT)]
    for f in folders:
        if not f.is_dir():
            print(f"check_unbound: refused: {f} is not a folder")
            return 2
    files = sorted({p for f in folders for p in f.rglob("*.py") if "__pycache__" not in p.parts})
    found, nfun = [], 0
    for p in files:
        rel = str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)
        try:
            got, n = findings(p.read_text(), rel)
        except (SyntaxError, UnicodeDecodeError, OSError) as e:
            print(f"check_unbound: refused: {rel} does not parse ({e})")
            return 2
        found += got
        nfun += n
    problems = 0
    for i, (src, want) in enumerate(SELF_TEST):
        got = {(fn, var) for _, fn, var, _, _ in findings(src, f"<self-test {i}>")[0]}
        if got != want:
            problems += 1
            print(f"self-test {i}: found {sorted(got)}, wanted {sorted(want)}")
    keys = set()
    for rel, fn, var, line, first in found:
        keys.add((rel, fn, var))
        if (rel, fn, var) not in ACCEPTED:
            problems += 1
            print(f"{rel}:{line} {fn}(): {var!r} read before the function binds it (first binding: line {first})")
    if not argv:
        for key, why in ACCEPTED.items():
            if key not in keys:
                problems += 1
                print(f"accepted but no longer found: {key} ({why})")
    accepted = sum(1 for f in found if f[:3] in ACCEPTED)
    print(f"check_unbound: {nfun} functions in {len(files)} files, {len(found)} findings ({accepted} accepted); "
          f"self-test {len(SELF_TEST)} cases; {problems} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
