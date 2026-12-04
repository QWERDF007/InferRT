"""Generate an independent file-format fixture using the upstream writer."""
from pathlib import Path

import torch
from safetensors.torch import save_file

weights = {str(t): torch.tensor([-3, 7], dtype=t) for t in (
    torch.float64, torch.float32, torch.float16, torch.bfloat16, torch.int64, torch.int32, torch.int16, torch.int8)}
weights.update(byte=torch.tensor([0, 255], dtype=torch.uint8), flag=torch.tensor([False, True]),
               scalar=torch.tensor(-0.0), empty=torch.empty((2, 0)))
save_file(weights, Path(__file__).with_name("safetensors.fixture"), metadata={"source": "official writer"})
