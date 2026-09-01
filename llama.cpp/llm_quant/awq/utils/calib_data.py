import os
from pathlib import Path

import torch
from datasets import load_dataset

_CALIB_PATH_ENV_VARS = (
    "GPTQ_PILEVAL_PATH",
    "AWQ_PILEVAL_PATH",
    "SMOOTHQUANT_PILEVAL_PATH",
)


def _resolve_calib_source(data: str) -> tuple[str, str | None]:
    """Return ``('local', path)`` or ``('hf', None)`` for pileval."""
    if data != "pileval":
        path = Path(data).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Local calibration dataset not found: {path}")
        if path.suffix != ".jsonl":
            raise ValueError(f"Expected a .jsonl calibration dataset, got: {path}")
        return "local", str(path)

    for var in _CALIB_PATH_ENV_VARS:
        value = os.environ.get(var)
        if value:
            path = Path(value).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"{var} points to missing file: {path}")
            return "local", str(path)
    return "hf", None


def get_calib_dataset(
    data="pileval",
    tokenizer=None,
    n_samples=512,
    block_size=512,
    exact_blocks=False,
):
    mode, local_path = _resolve_calib_source(data)
    if mode == "local":
        dataset = load_dataset("json", data_files=local_path, split="train")
        print(f" * Using local calibration dataset: {local_path}")
    elif data == "pileval":
        dataset = load_dataset("mit-han-lab/pile-val-backup", split="validation")
    else:
        raise NotImplementedError(f"unsupported calibration data: {data!r}")
    dataset = dataset.shuffle(seed=42)
    samples = []
    n_run = 0
    n_tokens = 0
    for data in dataset:
        line = data["text"]
        line = line.strip()
        line_encoded = tokenizer.encode(line)
        if len(line_encoded) > block_size:
            line_encoded = line_encoded[:block_size]
        if len(line_encoded) == 0:
            continue
        sample = torch.tensor([line_encoded])
        if sample.numel() == 0:
            continue
        samples.append(sample)
        n_run += 1
        n_tokens += sample.numel()
        if exact_blocks and n_tokens >= n_samples * block_size:
            break
        if not exact_blocks and n_run == n_samples:
            break
    # now concatenate all samples and split according to block size
    cat_samples = torch.cat(samples, dim=1)
    n_split = cat_samples.shape[1] // block_size
    print(f" * Split into {n_split} blocks")
    blocks = [
        cat_samples[:, i * block_size : (i + 1) * block_size] for i in range(n_split)
    ]
    return blocks[:n_samples] if exact_blocks else blocks
