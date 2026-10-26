"""Qwen4Exp weight-only R1 must preserve hyper-connections and QSA selection."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers", minversion="5.16.1")

import export_spinquant_hf
from llm_quant.gptq import layer_runner
from llm_quant.spinquant.hadamard import (
    random_hadamard_matrix,
    random_permutation_matrix,
    random_signed_permutation_matrix,
)
from llm_quant.spinquant.learn_r1 import learn_r1
from llm_quant.spinquant.runner import run_spinquant
from llm_quant.tests.test_qwen4exp_gptq import _Tokenizer, _tiny_multimodal_model


def _record(module, target: dict[str, object], name: str):
    def capture(_module, _inputs, output):
        if isinstance(output, tuple):
            target[name] = tuple(value.detach().clone() for value in output)
        else:
            target[name] = output.detach().clone()

    return module.register_forward_hook(capture)


def test_qwen4exp_r1_preserves_hc_ple_indexer_and_logits() -> None:
    torch.manual_seed(11)
    model = _tiny_multimodal_model().eval()
    # HF initializes these zero-centered norm weights to zero. Vary them so
    # the test also verifies their channel permutation, not just the linears.
    with torch.no_grad():
        for module in model.modules():
            if type(module).__name__ == "Qwen4ExpTextRMSNorm":
                module.weight.uniform_(-0.3, 0.3)
        ple = model.model.language_model.layers[0].ple
        ple.key_proj.weight.normal_(0, 0.25)
        ple.value_proj.weight.normal_(0, 0.25)
        ple.conv1d.weight.fill_(0.5)
        for module in ple.ple_embedding.modules():
            if isinstance(module, torch.nn.Embedding):
                module.weight.normal_(0, 0.5)
    text = model.model.language_model
    tokens = torch.arange(2, 18).unsqueeze(0)
    before: dict[str, object] = {}
    after: dict[str, object] = {}
    modules = {
        "hc": text.layers[1].attn_hyper_connection,
        "ple": text.layers[0].ple,
        "index_qk": text.layers[1].self_attn.indexer.index_qk_proj,
        "selection": text.layers[1].self_attn.indexer,
    }

    handles = [_record(module, before, name) for name, module in modules.items()]
    with torch.no_grad():
        logits_before = model(input_ids=tokens, use_cache=False).logits
    for handle in handles:
        handle.remove()

    spin = run_spinquant(model, seed=7)
    assert not spin.apply_r2
    assert spin.fuse.fused_norms == 0
    r1 = random_permutation_matrix(64, seed=7).float()
    hc_r1 = torch.block_diag(*([r1] * 4))

    handles = [_record(module, after, name) for name, module in modules.items()]
    with torch.no_grad():
        logits_after = model(input_ids=tokens, use_cache=False).logits
    for handle in handles:
        handle.remove()

    assert torch.allclose(logits_after, logits_before, atol=1e-6, rtol=1e-6)
    assert torch.allclose(
        after["ple"], before["ple"] @ hc_r1, atol=1e-6, rtol=1e-6
    )
    assert before["ple"].abs().max() > 0.01
    for index in (0, 1):
        rotation = r1 if index == 0 else hc_r1
        assert torch.allclose(
            after["hc"][index], before["hc"][index] @ rotation,
            atol=1e-6, rtol=1e-6,
        )
    assert torch.allclose(
        after["hc"][2], before["hc"][2], atol=1e-6, rtol=1e-6
    )
    assert torch.allclose(
        after["index_qk"], before["index_qk"], atol=1e-6, rtol=1e-6
    )
    assert torch.equal(after["selection"], before["selection"])
    assert int((after["selection"][..., -1, :] == 0).sum()) < tokens.numel()


def test_qwen4exp_rejects_dense_r1_before_changing_weights() -> None:
    model = _tiny_multimodal_model().eval()
    original = model.model.language_model.embed_tokens.weight.detach().clone()
    with pytest.raises(ValueError, match="signed permutation"):
        run_spinquant(model, r1=random_hadamard_matrix(64), apply_r2=False)
    assert torch.equal(model.model.language_model.embed_tokens.weight, original)
    with pytest.raises(ValueError, match="unsigned R1 permutation"):
        run_spinquant(model, r1=random_signed_permutation_matrix(64), apply_r2=False)
    assert torch.equal(model.model.language_model.embed_tokens.weight, original)
    with pytest.raises(ValueError, match="online runtime transform"):
        run_spinquant(model, apply_r2=True)
    with pytest.raises(ValueError, match="Cayley learning"):
        learn_r1(model, tokenizer=None, device="cpu", max_steps=1)


def test_qwen4exp_rotate_only_hf_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "source"
    output = tmp_path / "output"
    model = _tiny_multimodal_model().to(torch.bfloat16).eval()
    tokens = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9]])
    with torch.no_grad():
        expected = model(input_ids=tokens, use_cache=False).logits
    model.save_pretrained(source, safe_serialization=True)
    monkeypatch.setattr(
        export_spinquant_hf.AutoTokenizer,
        "from_pretrained",
        lambda *_args, **_kwargs: _Tokenizer(),
    )

    export_spinquant_hf.export_spinquant_hf(
        str(source), str(output), rotate_only=True, device="cpu"
    )
    from transformers import AutoModelForImageTextToText

    restored = AutoModelForImageTextToText.from_pretrained(output, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        actual = restored(input_ids=tokens, use_cache=False).logits
    assert torch.allclose(actual, expected, atol=5e-3, rtol=5e-3)


def test_qwen4exp_spinquant_gptq_uses_q8_indexer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    output = tmp_path / "output"
    model = _tiny_multimodal_model().to(torch.bfloat16).eval()
    model.save_pretrained(source, safe_serialization=True)
    monkeypatch.setattr(
        export_spinquant_hf.AutoTokenizer,
        "from_pretrained",
        lambda *_args, **_kwargs: _Tokenizer(),
    )
    monkeypatch.setattr(
        layer_runner,
        "get_calib_dataset",
        lambda **_kwargs: [torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9]])],
    )

    export_spinquant_hf.export_spinquant_hf(
        str(source), str(output), device="cpu", bits=4,
        format_name="Q4_0_64", n_samples=1, seq_len=8,
    )

    from transformers import AutoModelForImageTextToText

    restored = AutoModelForImageTextToText.from_pretrained(output, dtype=torch.bfloat16)
    indexer_after = (
        restored.model.language_model.layers[1]
        .self_attn.indexer.index_qk_proj.weight.detach()
    )
    shard = torch.load(output / "gptq_q4_0_64.layer001.pt", weights_only=True)
    q_name = "blk.1.indexer.q_proj.weight"
    k_name = "blk.1.indexer.k_proj.weight"
    from llm_quant.gptq.formats import Q8_0_64

    restored = []
    for name in (q_name, k_name):
        entry = shard["tensors"][name]
        assert entry["format"] == "Q8_0_64"
        codes, scales = Q8_0_64.unpack(entry["packed"], logical_size=64)
        restored.append(Q8_0_64.dequantize(codes, scales).to(torch.bfloat16))
    assert torch.equal(indexer_after, torch.cat(restored))
    manifest = torch.load(output / "gptq_q4_0_64.pt", weights_only=True)
    assert manifest["quantization_config"]["model_family"] == "Qwen3.8-Flash-Next"
    assert manifest["quantization_config"]["indexer_qk_mode"] == "gptq"
    assert manifest["quantization_config"]["indexer_qk_format"] == "Q8_0_64"
