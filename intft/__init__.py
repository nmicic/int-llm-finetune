"""Integer fine-tuning: release-grid loader (grid) and, when present, the integer core (core)."""
from .grid import load_model, load_tokenizer, snap_to_grid, to_grid, on_grid, fraction_summary  # noqa: F401

try:
    from .core import IntLM  # noqa: F401
except ModuleNotFoundError as error:  # the integer core is written separately; hide only its absence
    if error.name != f"{__name__}.core":
        raise
    IntLM = None
