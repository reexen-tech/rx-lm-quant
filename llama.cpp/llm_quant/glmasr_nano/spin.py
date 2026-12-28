"""Compact GLM-ASR R1: signed Sylvester basis + trainable Givens pairs."""
import math
import numpy as np
import torch

from llm_quant.spinquant.hadamard import fixed_hadamard_matrix

WIDTH = 2048


def givens(x, angle):
    a, b = x.chunk(2, dim=-1)
    c, s = angle.cos(), angle.sin()
    return torch.cat((a*c - b*s, a*s + b*c), dim=-1)


def encode(signs, angle):
    if signs.shape != (WIDTH,) or angle.shape != (WIDTH//2,):
        raise ValueError("invalid R1 shape")
    if not torch.isfinite(angle).all() or not torch.all(signs.abs()==1):
        raise ValueError("R1 must have finite angles and unit signs")
    # Fixed point turns avoid locale-dependent text conversion in the C++ reader.
    turns = (angle.detach().double().cpu().numpy() / (2 * math.pi)) % 1
    codes = (np.rint(turns * 65536).astype(np.int64) % 65536).astype(">u2")
    return "H1" + "".join("+" if v>0 else "-" for v in signs.tolist()) + codes.tobytes().hex()


def deserialize(value, device):
    signs = value[2:2+WIDTH]
    if len(value)!=6146 or value[:2]!="H1" or not set(signs)<=set("+-"):
        raise ValueError("bad GLM-ASR R1")
    array = np.frombuffer(bytes.fromhex(value[2+WIDTH:]), dtype=">u2")
    theta = torch.tensor(array.astype("float64"), device=device) * (2 * math.pi / 65536)
    d = torch.tensor([1 if c=="+" else -1 for c in signs],device=device)
    h = fixed_hadamard_matrix(WIDTH,device=device)
    return givens(d[:,None] * h, theta).float()
