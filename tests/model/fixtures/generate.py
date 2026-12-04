"""Regenerate the tiny independent torch.save fixtures used by native reader tests."""
from argparse import Namespace
from collections import OrderedDict
from io import BytesIO
import zipfile
from pathlib import Path
import torch

root = Path(__file__).resolve().parent
base = torch.arange(12, dtype=torch.float16).reshape(3, 4)
state = OrderedDict(view=base[1:, ::2].T, scalar=torch.tensor(-0.0), empty=base[:0],
                    counter=torch.tensor(17, dtype=torch.int64), bf=torch.tensor([1.5], dtype=torch.bfloat16))
checkpoint = {"model": state, "optimizer": {"unused": torch.ones(7)}, "args": Namespace(epoch=7)}
for version in range(2, 6):
    torch.save(checkpoint, root / f"torch{version}.zip.fixture", pickle_protocol=version)
torch.save(checkpoint, root / "legacy.fixture", _use_new_zipfile_serialization=False)

# A deflated big-endian copy of a real archive verifies byte order for every scalar width.
all_types = OrderedDict()
for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.int64, torch.int32,
              torch.int16, torch.int8, torch.uint8, torch.bool):
    values = ([0.0, -0.0, 2**-24, -2.25] if dtype == torch.float16 else
              [False, True] if dtype == torch.bool else [0, 13] if dtype == torch.uint8 else [-3, 7])
    all_types[str(dtype)] = torch.tensor(values, dtype=dtype)
all_types["parameter"] = torch.nn.Parameter(torch.tensor([13.5]))
archive = BytesIO()
torch.save(all_types, archive)
with zipfile.ZipFile(archive) as source, zipfile.ZipFile(root / "big-deflated.fixture", "w", zipfile.ZIP_DEFLATED) as dest:
    for name in source.namelist():
        data = source.read(name)
        if name.endswith("/byteorder"):
            data = b"big"
        elif "/data/" in name:
            width = list(all_types.values())[int(name.rsplit("/", 1)[1])].element_size()
            data = b"".join(data[i:i+width][::-1] for i in range(0, len(data), width))
        dest.writestr(name, data)

# Preserve container CRCs when changing one field, so tests exercise the intended validation layer.
with zipfile.ZipFile(root / "torch2.zip.fixture") as source:
    for bad in ("storage-length", "view-offset", "pickle-stop", "unsupported-opcode", "memo"):
        with zipfile.ZipFile(root / f"bad-{bad}.fixture", "w", zipfile.ZIP_DEFLATED) as dest:
            for name in source.namelist():
                data = source.read(name)
                if bad == "storage-length" and name.endswith("/data/0"):
                    data = data[:-2]
                if name.endswith("/data.pkl"):
                    if bad == "view-offset":
                        pos = data.index(b"QK\x04") + 2
                        data = data[:pos] + b"\xff" + data[pos+1:]
                    elif bad == "pickle-stop":
                        data = data[:-1]
                    elif bad == "unsupported-opcode":
                        data = data[:2] + b"\xff" + data[3:]
                    elif bad == "memo":
                        data = data[:2] + b"h\xff."  # reference absent from the memo
                dest.writestr(name, data)

# Dense weights next to an unsupported tensor must not result in a partially loaded model.
torch.save({"dense": torch.ones(1), "sparse": torch.sparse_coo_tensor([[1]], [2.0], (3,))},
           root / "unsupported-layout.fixture")
