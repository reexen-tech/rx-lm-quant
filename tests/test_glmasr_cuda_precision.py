"""Opt-in GPU regression for the GLM-ASR text decoder with BF16 KV.

Set GLMASR_BINARY_DIR to the probe directory and GLMASR_CUDA_CASES to a JSON
file containing "locks" (ordered paths) and "cases". Each case supplies text,
audio, controls, teacher (HF reference directory), and sample_id. Use frozen
development samples with an audio chunk longer than 16 positions. Compare
repeats within each math mode and report cross-mode differences in JUnit.
"""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest


def _run_probe(binary_dir, case, controls, out, tf32):
    # cuBLAS reads the override during initialization, so use a fresh process.
    env = os.environ | {
        "LD_LIBRARY_PATH": str(binary_dir), "NVIDIA_TF32_OVERRIDE": tf32,
        "GGML_CUDA_DISABLE_GRAPHS": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "LLAMA_REEX_SAGE_A8W8": "0", "LLAMA_REEX_SAGE_VISION": "0",
        "LLAMA_REEX_A16W4G64": "0",
    }
    subprocess.run([
        binary_dir / "reex-glmasr-nano-asr-probe", case["text"], case["audio"], controls, out, "gpu",
        "--input-mode", "pcm", "--kv-type", "bf16", "--n-ctx", "8192",
        "--n-batch", "512", "--n-ubatch", "512", "--threads", "4",
        "--max-new-tokens", "500", "--group", "structure",
        "--teacher-reference", case["teacher"],
    ], env=env, check=True)
    folder = out / case["sample_id"]
    sample = json.loads((folder / "result.json").read_text())
    assert sample["status"] == "completed"
    assert any(c["type"] == "audio" and c["count"] > 16 for c in sample["chunks"])
    teacher = sample["teacher_forced"]
    shape = (len(teacher["teacher_prefix"]) + 1, 59264)
    scores = np.fromfile(folder / teacher["logits"]["path"], dtype="<f4").reshape(shape)
    assert np.isfinite(scores).all()
    generation = sample["generation"]
    output = {k: generation[k] for k in ("generation_ids", "transcript", "stop_token_id", "stop_reason")}
    return scores, output, teacher["teacher_prefix"]


@pytest.mark.skipif(not os.getenv("GLMASR_CUDA_CASES"), reason="requires GLM-ASR CUDA fixtures")
def test_bf16_kv_repeatability_per_math_mode(tmp_path, record_property):
    import fcntl

    fixtures = json.loads(Path(os.environ["GLMASR_CUDA_CASES"]).read_text())
    binary_dir = Path(os.environ["GLMASR_BINARY_DIR"]).resolve()
    assert fixtures["cases"]
    with ExitStack() as stack:
        for path in fixtures["locks"]:
            lock = stack.enter_context(Path(path).open("rb"))
            fcntl.flock(lock, fcntl.LOCK_EX)
        for index, case in enumerate(fixtures["cases"]):
            selection = json.loads(Path(case["controls"]).read_text())
            sid = case["sample_id"]
            selection["samples"] = [s for s in selection["samples"] if s["id"] == sid]
            assert len(selection["samples"]) == 1 and selection["samples"][0]["split"] == "development"
            controls = tmp_path / f"selection-{index}.json"
            controls.write_text(json.dumps(selection))
            results = {}
            for tf32 in ("0", "1"):
                out = tmp_path / f"case-{index}-{tf32}"
                first = _run_probe(binary_dir, case, controls, out, tf32)
                repeat = _run_probe(binary_dir, case, controls, out.with_name(out.name + "-repeat"), tf32)
                assert first[1:] == repeat[1:], (sid, tf32)
                np.testing.assert_array_equal(first[0].view("<u4"), repeat[0].view("<u4"),
                                              err_msg=f"{sid}, NVIDIA_TF32_OVERRIDE={tf32}")
                results[tf32] = first

            fp32, baseline, prefix = results["0"]
            tf32_scores, candidate, candidate_prefix = results["1"]
            assert prefix == candidate_prefix
            delta = np.abs(fp32 - tf32_scores)
            record_property(f"case_{index}_{sid}", json.dumps({
                "positions": len(fp32),
                "top1_changes": int(np.count_nonzero(fp32.argmax(1) != tf32_scores.argmax(1))),
                "mean_abs_logit_delta": float(delta.mean()),
                "max_abs_logit_delta": float(delta.max()),
                "transcript_equal": baseline["transcript"] == candidate["transcript"],
            }))
