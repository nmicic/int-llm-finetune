"""Integer fine-tuning: release-grid loader (grid) and, when present, the integer core (core).

Two modules are not imported here, so that importing the package costs nothing extra:
  intft.flags     the integer core's command-line flags (add_core_flags, core_options, words); standard library
                  only, so tests and `python3 intft/flags.py words FILE.json` load it by path, without torch
  intft.floatref  the exact float64 reference of --fp-dtype float64x (exact_rotary, float64_norms,
                  exact_float64, Unsupported)
"""
from .grid import load_model, load_tokenizer, snap_to_grid, to_grid, on_grid, fraction_summary  # noqa: F401

try:
    from .core import IntLM  # noqa: F401
except ModuleNotFoundError as error:  # the integer core is written separately; hide only its absence
    if error.name != f"{__name__}.core":
        raise
    IntLM = None
