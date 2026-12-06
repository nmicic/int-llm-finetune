"""Load a Llama-family checkpoint on the GPU and snap its weights onto the release integer grid.

The release stores every weight as a two-byte code c with value c * 2^-F, one F per tensor:
F starts at 12 for the decoder-layer projections and at 11 for everything else (embedding,
head, norm weights), and is lowered until every code lies in [-32768, 32639]. Biases keep 16
fractional bits and no range limit.
"""
from pathlib import Path
import re

import torch

PROJ = re.compile(r"\.(q|k|v|o|gate|up|down|qkv|gate_up)_proj\.weight$")
LAYER = re.compile(r"\.(layers|h|blocks)\.\d+\.")
CODE_MIN, CODE_MAX = -32768, 32639
PROJ_F, OTHER_F, BIAS_F = 12, 11, 16


def load_model(path, device="cuda"):
    """Float32 HF causal LM built on `device`, filled one tensor at a time (no host copy), eval mode."""
    import safetensors
    import transformers
    from transformers.modeling_utils import no_init_weights
    path = Path(path)
    config = transformers.AutoConfig.from_pretrained(path, local_files_only=True)
    with no_init_weights(), torch.device(device):
        model = transformers.AutoModelForCausalLM.from_config(config, torch_dtype=torch.float32,
                                                              attn_implementation="sdpa")
    params = dict(model.named_parameters(remove_duplicate=False))
    seen = set()
    with torch.no_grad():
        for file in sorted(path.glob("*.safetensors")):
            with safetensors.safe_open(str(file), framework="pt", device=device) as f:
                for key in f.keys():
                    if key not in params:
                        raise RuntimeError(f"unexpected tensor in checkpoint: {key}")
                    params[key].copy_(f.get_tensor(key).to(torch.float32))
                    seen.add(key)
    model.tie_weights()
    missing = set(params) - seen
    if config.tie_word_embeddings:
        missing.discard("lm_head.weight")
    if missing:
        raise RuntimeError(f"tensors missing from checkpoint: {sorted(missing)}")
    model.eval()
    model.requires_grad_(False)
    return model, load_tokenizer(path, config)


def load_tokenizer(path, config=None):
    import transformers
    path = Path(path)
    if (path / "tokenizer_config.json").exists():
        return transformers.AutoTokenizer.from_pretrained(path, local_files_only=True)
    tok = transformers.PreTrainedTokenizerFast(tokenizer_file=str(path / "tokenizer.json"))
    if config is not None:
        for attr in ("bos", "eos"):
            idx = getattr(config, f"{attr}_token_id", None)
            if isinstance(idx, int):
                setattr(tok, f"{attr}_token", tok.convert_ids_to_tokens(idx))
    return tok


def round_half_away(x):
    return torch.copysign(torch.floor(x.abs() + 0.5), x)


def start_fraction(name, parameter):
    if name.endswith(".bias"):
        return None
    if parameter.ndim == 2 and LAYER.search(name) and PROJ.search(name):
        return PROJ_F
    return OTHER_F


def codes_for(w64, fraction):
    return round_half_away(w64 * (2.0 ** fraction))


def snap_tensor(parameter, fraction):
    """Snap one tensor in place; return the fraction actually used (lowered until the codes fit)."""
    w64 = parameter.detach().double()
    while True:
        codes = codes_for(w64, fraction)
        if int(codes.max()) <= CODE_MAX and int(codes.min()) >= CODE_MIN:
            break
        fraction -= 1
    parameter.data.copy_((codes * 2.0 ** -fraction).to(parameter.dtype))
    return fraction


@torch.no_grad()
def snap_to_grid(model):
    """In place: every weight onto the release grid. Returns {parameter name: fractional bits F}.

    Tied embedding/head appears once (named_parameters drops the duplicate)."""
    fracs = {}
    for name, parameter in model.named_parameters():
        start = start_fraction(name, parameter)
        if start is None:
            w64 = parameter.detach().double()
            parameter.data.copy_((round_half_away(w64 * 2.0 ** BIAS_F) * 2.0 ** -BIAS_F).to(parameter.dtype))
            fracs[name] = BIAS_F
        else:
            fracs[name] = snap_tensor(parameter, start)
    return fracs


def to_grid(tensor, fraction):
    """Round a float tensor to fraction bits and clamp to the code range (export of trained weights)."""
    codes = codes_for(tensor.detach().double(), fraction).clamp(CODE_MIN, CODE_MAX)
    return (codes * 2.0 ** -fraction).to(tensor.dtype)


def on_grid(tensor, fraction):
    codes = tensor.detach().double() * 2.0 ** fraction
    return bool((codes == torch.round(codes)).all()) and int(codes.max()) <= CODE_MAX and int(codes.min()) >= CODE_MIN


def fraction_summary(fracs):
    """{'proj F=12': n, 'other F=11': n, ...} for a report."""
    out = {}
    for name, f in fracs.items():
        kind = "bias" if name.endswith(".bias") else "proj" if PROJ.search(name) and LAYER.search(name) else "other"
        key = f"{kind} F={f}"
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))
