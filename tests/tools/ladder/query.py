"""The conditions of tests/tools/ladder/check_ladder.sh on the JSON files a ladder writes.

Usage: python3 query.py FILE EXPR
prints the Python expression EXPR (written by check_ladder.sh itself) evaluated with d = the JSON of FILE, or
d = None when FILE does not exist. Standard library only.
Exit status: 0 printed; 1 EXPR raised (the error is printed); 2 wrong arguments."""
import json
import sys
from pathlib import Path

if len(sys.argv) != 3:
    print("usage: python3 query.py FILE EXPR", file=sys.stderr)
    sys.exit(2)
path = Path(sys.argv[1])
d = json.loads(path.read_text()) if path.exists() else None
try:
    print(eval(sys.argv[2], {"d": d}))  # noqa: S307  (expressions of check_ladder.sh only)
except Exception as error:  # noqa: BLE001
    print(f"{type(error).__name__}: {error}")
    sys.exit(1)
