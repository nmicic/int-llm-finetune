"""Write a copy of a release MGWI checkpoint (tagged int16 codes) with some tensors replaced.

The release packer reads BF16 or F16 safetensors only, and neither holds a 15-bit code times 2^-F
exactly, so a trained copy cannot go through it losslessly. Instead this copies the packed file and
overwrites the codes of the trained tensors in place. The values must already be on each tensor's
grid (code * 2^-F with the F recorded in the MGWI index); anything else is refused.

With --model, the untrained codes of the same tensors are also computed from the HF checkpoint with
this repo's grid rules and compared with the packed file, which checks that the two grids agree.

  python3 tools/patch_mgwi.py BASE.mgwi TRAINED.safetensors OUT.mgwi [--model HF_DIR] [--json OUT.json]
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

HEADER = struct.Struct("<4sIIIQQ32s")
CONFIG_SIZE = 64
INDEX = struct.Struct("<64sQQIIII")


def read_index(path):
    with open(path, "rb") as f:
        magic, version, endian, count, index_offset, data_offset, _ = HEADER.unpack(f.read(HEADER.size))
        if magic != b"MGWI" or version != 1 or endian != 0x01020304:
            raise ValueError(f"{path}: not an MGWI v1 file")
        f.seek(index_offset)
        out = {}
        for _ in range(count):
            name, elements, offset, ndims, s0, s1, frac = INDEX.unpack(f.read(INDEX.size))
            out[name.rstrip(b"\0").decode()] = dict(elements=elements, offset=offset, ndims=ndims,
                                                    shape=(s0, s1) if ndims == 2 else (s0,), frac=frac)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("base", type=Path)
    p.add_argument("trained", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", type=Path, help="HF checkpoint of the untrained model, to check the grids agree")
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    import torch
    from safetensors import safe_open
    if a.output.exists():
        sys.exit(f"refusing to overwrite {a.output}")
    index = read_index(a.base)
    report = dict(base=a.base.name, trained=a.trained.name, tensors={})
    patches = {}
    with safe_open(str(a.trained), "pt") as st:
        for name in st.keys():
            if name not in index:
                sys.exit(f"{name}: not in {a.base}")
            e = index[name]
            v = st.get_tensor(name).double()
            if tuple(v.shape) != e["shape"]:
                sys.exit(f"{name}: shape {tuple(v.shape)} but packed {e['shape']}")
            c = v * 2.0 ** e["frac"]
            codes = torch.round(c)
            if not bool((codes == c).all()) or codes.min() < -32768 or codes.max() > 32767:
                sys.exit(f"{name}: values are not int16 codes on the F={e['frac']} grid")
            patches[name] = codes.to(torch.int16).numpy().reshape(-1)
    mm = np.memmap(a.base, dtype="<i2", mode="r")
    for name, codes in patches.items():
        e = index[name]
        old = np.asarray(mm[e["offset"] // 2: e["offset"] // 2 + e["elements"]])
        row = dict(frac=e["frac"], codes_changed=int((old != codes).sum()), elements=int(e["elements"]),
                   max_abs_code_change=int(np.abs(old.astype(np.int32) - codes.astype(np.int32)).max()))
        if a.model:
            from intft.grid import codes_for
            with safe_open(str(a.model / "model.safetensors"), "pt") as src:
                base_codes = codes_for(src.get_tensor(name).double(), e["frac"]).to(torch.int16).numpy().reshape(-1)
            row["untrained_codes_match_packed"] = bool((base_codes == old).all())
        report["tensors"][name] = row
    del mm
    tmp = a.output.with_suffix(a.output.suffix + ".part")
    shutil.copyfile(a.base, tmp)
    with open(tmp, "r+b") as f:
        for name, codes in patches.items():
            f.seek(index[name]["offset"])
            f.write(codes.astype("<i2").tobytes())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, a.output)
    print(json.dumps(report, indent=1))
    if a.json:
        a.json.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
