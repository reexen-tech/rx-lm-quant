"""Unit tests for SpinQuant R1 fuse+rotate (no HF download)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm_quant.gptq.adapters import QwenGPTQAdapter
from llm_quant.spinquant.fuse_norm import fuse_residual_norms
from llm_quant.spinquant.hadamard import orthogonality_error, random_hadamard_matrix
from llm_quant.spinquant.rotate import absorb_r1
from llm_quant.spinquant.runner import run_spinquant


class _ZeroCenteredRMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = 1e-6

    def forward(self, x):
        var = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return x * (1.0 + self.weight)


# Pretend to be Qwen3.5 MoE RMSNorm for the fuse path.
_ZeroCenteredRMSNorm.__name__ = "Qwen3_5MoeRMSNorm"


class _Router(nn.Module):
    def __init__(self, hidden: int, n_experts: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_experts, hidden))


class _Experts(nn.Module):
    def __init__(self, hidden: int, intermediate: int, n_experts: int):
        super().__init__()
        self.gate_up_proj = nn.Parameter(
            torch.randn(n_experts, 2 * intermediate, hidden)
        )
        self.down_proj = nn.Parameter(torch.randn(n_experts, hidden, intermediate))
        self.act_fn = F.silu


class _SharedExpert(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)
        self.act_fn = F.silu


class _MLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int, n_experts: int):
        super().__init__()
        self.gate = _Router(hidden, n_experts)
        self.experts = _Experts(hidden, intermediate, n_experts)
        self.shared_expert = _SharedExpert(hidden, intermediate)
        self.shared_expert_gate = nn.Linear(hidden, 1, bias=False)


class _SelfAttn(nn.Module):
    def __init__(self, hidden: int, num_heads: int = 4, num_kv: int = 2, head_dim: int = 8):
        super().__init__()
        self.q_proj = nn.Linear(hidden, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, num_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, num_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden, bias=False)


class _LinearAttn(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.in_proj_qkv = nn.Linear(hidden, 3 * hidden, bias=False)
        self.in_proj_z = nn.Linear(hidden, hidden, bias=False)
        self.in_proj_a = nn.Linear(hidden, hidden, bias=False)
        self.in_proj_b = nn.Linear(hidden, hidden, bias=False)
        self.out_proj = nn.Linear(hidden, hidden, bias=False)


class _DecoderLayer(nn.Module):
    def __init__(self, hidden: int, intermediate: int, n_experts: int, kind: str):
        super().__init__()
        self.input_layernorm = _ZeroCenteredRMSNorm(hidden)
        self.post_attention_layernorm = _ZeroCenteredRMSNorm(hidden)
        self.mlp = _MLP(hidden, intermediate, n_experts)
        if kind == "full_attention":
            self.self_attn = _SelfAttn(hidden)
        else:
            self.linear_attn = _LinearAttn(hidden)


class _TextModel(nn.Module):
    def __init__(self, hidden: int, vocab: int, intermediate: int, n_experts: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList(
            [
                _DecoderLayer(hidden, intermediate, n_experts, "full_attention"),
                _DecoderLayer(hidden, intermediate, n_experts, "linear_attention"),
            ]
        )
        self.norm = _ZeroCenteredRMSNorm(hidden)


class _Config:
    hidden_size = 32
    num_attention_heads = 4
    num_key_value_heads = 2
    head_dim = 8


class TinyQwen35(nn.Module):
    """Minimal stand-in for Qwen3_5MoeForConditionalGeneration text tower."""

    def __init__(self):
        super().__init__()
        hidden, vocab, intermediate, n_experts = 32, 64, 16, 4
        self.model = nn.Module()
        self.model.language_model = _TextModel(hidden, vocab, intermediate, n_experts)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.config = type(
            "Cfg",
            (),
            {"text_config": _Config(), "model_type": "qwen3_5_moe"},
        )()


# Make get_model_adapter recognize this toy via class name monkeypatch in tests.
TinyQwen35.__name__ = "Qwen3_5MoeForConditionalGeneration"


def _adapter(model: TinyQwen35) -> QwenGPTQAdapter:
    text = model.model.language_model
    return QwenGPTQAdapter(
        model=model,
        text_model=text,
        text_config=model.config.text_config,
        tensor_prefix="model.language_model.layers",
        model_family="qwen3_5_moe",
    )


def test_random_hadamard_orthogonal():
    r1 = random_hadamard_matrix(32, seed=0)
    assert orthogonality_error(r1) < 1e-10


def test_r1_invariance_on_tiny_qwen35():
    torch.manual_seed(0)
    model = TinyQwen35()
    adapter = _adapter(model)
    hidden = adapter.text_config.hidden_size

    # Random residual-stream activation and a synthetic "next" matmul path
    # through fused+rotated input-side weights should match unfused path.
    x = torch.randn(2, 5, hidden, dtype=torch.float64)

    # Capture original tensors
    layer0 = adapter.layers[0]
    q_w0 = layer0.self_attn.q_proj.weight.detach().double().clone()
    o_w0 = layer0.self_attn.o_proj.weight.detach().double().clone()
    gate_up0 = layer0.mlp.experts.gate_up_proj.detach().double().clone()
    down0 = layer0.mlp.experts.down_proj.detach().double().clone()
    ln_w = layer0.input_layernorm.weight.detach().double().clone()
    post_w = layer0.post_attention_layernorm.weight.detach().double().clone()

    # Reference: apply (1+w) then matmul
    scale_in = 1.0 + ln_w
    x_n = x * scale_in  # emulate norm scale after unit RMS for the test
    y_q_ref = F.linear(x_n, q_w0)
    # residual add + output projection path
    y_o_ref = F.linear(y_q_ref, o_w0)

    scale_post = 1.0 + post_w
    x_mlp = x * scale_post
    # one expert path
    gu = torch.einsum("bth,ehk->btek", x_mlp, gate_up0.transpose(-1, -2))
    # simplify: take first half as gate activation * second half, then down
    mid = gu.shape[-1] // 2
    h = F.silu(gu[..., :mid]) * gu[..., mid:]
    y_e_ref = torch.einsum("btei,ehi->bth", h, down0)

    r1 = random_hadamard_matrix(hidden, seed=1)
    fuse_residual_norms(adapter)
    absorb_r1(adapter, r1)

    # After fuse, norm weights are 0 ⇒ scale 1; activation must be rotated: x @ R1
    assert torch.equal(layer0.input_layernorm.weight, torch.zeros_like(ln_w.float()))
    x_rot = x @ r1
    y_q = F.linear(x_rot, layer0.self_attn.q_proj.weight.double())
    # Input-side absorb keeps Q-space equal to the unrotated reference.
    assert torch.allclose(y_q, y_q_ref, atol=1e-5, rtol=1e-5)
    # Output-side absorb puts the result back into the rotated residual basis.
    y_o = F.linear(y_q, layer0.self_attn.o_proj.weight.double())
    assert torch.allclose(y_o, y_o_ref @ r1, atol=1e-5, rtol=1e-5)

    gu2 = torch.einsum(
        "bth,ehk->btek",
        x_rot,
        layer0.mlp.experts.gate_up_proj.double().transpose(-1, -2),
    )
    h2 = F.silu(gu2[..., :mid]) * gu2[..., mid:]
    y_e = torch.einsum(
        "btei,ehi->bth", h2, layer0.mlp.experts.down_proj.double()
    )
    assert torch.allclose(y_e, y_e_ref @ r1, atol=1e-5, rtol=1e-5)


def test_run_spinquant_smoke():
    model = TinyQwen35()
    # Bypass get_model_adapter class-name dispatch by patching.
    import llm_quant.spinquant.runner as runner

    real = runner.get_model_adapter

    def fake_adapter(m):
        if type(m).__name__ == "Qwen3_5MoeForConditionalGeneration":
            return _adapter(m)
        return real(m)

    runner.get_model_adapter = fake_adapter
    try:
        result = run_spinquant(model, seed=0)
    finally:
        runner.get_model_adapter = real

    assert result.model_family == "qwen3_5_moe"
    assert result.hidden_size == 32
    assert result.fuse.zero_centered is True
    assert result.rotate.expert_tensors == 4  # 2 layers × 2 tensors
    assert result.apply_r2 is True
    assert result.r2_layers == 1  # only the full_attention toy layer
    assert result.apply_r4 is False
    assert result.head_dim == 8
    assert result.r1_orthogonality_error < 1e-10
    d = result.to_dict()
    assert "fuse" in d and "rotate" in d
    assert d["apply_r4"] is False


def test_r2_invariance_v_o():
    """Without attention gating, R2 on v_proj/o_proj is an exact equivalence."""

    torch.manual_seed(0)
    hidden, num_heads, num_kv, head_dim = 32, 4, 2, 8
    v = nn.Linear(hidden, num_kv * head_dim, bias=False)
    o = nn.Linear(num_heads * head_dim, hidden, bias=False)
    from llm_quant.spinquant.rotate import _apply_r2_to_linear
    from llm_quant.spinquant.hadamard import random_hadamard_matrix

    r2 = random_hadamard_matrix(head_dim, seed=7)
    x = torch.randn(2, 5, hidden, dtype=torch.float64)
    # Fake attention: identity map from V heads repeated to Q heads, then o_proj.
    v0 = v.weight.detach().double().clone()
    o0 = o.weight.detach().double().clone()

    v_out = torch.nn.functional.linear(x, v0)  # [B,T,num_kv*hd]
    # repeat_kv: each kv head → n_rep q heads
    n_rep = num_heads // num_kv
    v_heads = v_out.view(2, 5, num_kv, head_dim)
    v_rep = v_heads.unsqueeze(3).expand(2, 5, num_kv, n_rep, head_dim)
    v_rep = v_rep.reshape(2, 5, num_heads, head_dim)
    attn = v_rep.reshape(2, 5, num_heads * head_dim)
    y_ref = torch.nn.functional.linear(attn, o0)

    _apply_r2_to_linear(v, r2, head_dim=head_dim, output=True)
    _apply_r2_to_linear(o, r2, head_dim=head_dim, output=False)

    v_out2 = torch.nn.functional.linear(x, v.weight.double())
    v_heads2 = v_out2.view(2, 5, num_kv, head_dim)
    # After R2: each head's value is original @ R2
    assert torch.allclose(v_heads2, v_heads @ r2, atol=1e-5, rtol=1e-5)
    v_rep2 = v_heads2.unsqueeze(3).expand(2, 5, num_kv, n_rep, head_dim)
    v_rep2 = v_rep2.reshape(2, 5, num_heads, head_dim)
    attn2 = v_rep2.reshape(2, 5, num_heads * head_dim)
    y = torch.nn.functional.linear(attn2, o.weight.double())
    assert torch.allclose(y, y_ref, atol=1e-5, rtol=1e-5)


def test_online_r2_invariance_with_elementwise_gate():
    """Offline R2 alone breaks under gate; online R2^T→gate→R2 restores it."""

    torch.manual_seed(0)
    from llm_quant.spinquant.hadamard import random_hadamard_matrix
    from llm_quant.spinquant.rotate import _apply_r2_to_linear, apply_r2_to_heads

    hidden, num_heads, num_kv, head_dim = 32, 4, 2, 8
    v = nn.Linear(hidden, num_kv * head_dim, bias=False)
    o = nn.Linear(num_heads * head_dim, hidden, bias=False)
    r2 = random_hadamard_matrix(head_dim, seed=11)

    x = torch.randn(2, 5, hidden, dtype=torch.float64)
    gate = torch.randn(2, 5, num_heads * head_dim, dtype=torch.float64)
    v0 = v.weight.detach().double().clone()
    o0 = o.weight.detach().double().clone()

    def attn_from_v(weight: torch.Tensor) -> torch.Tensor:
        v_out = torch.nn.functional.linear(x, weight)
        n_rep = num_heads // num_kv
        v_heads = v_out.view(2, 5, num_kv, head_dim)
        v_rep = v_heads.unsqueeze(3).expand(2, 5, num_kv, n_rep, head_dim)
        return v_rep.reshape(2, 5, num_heads * head_dim)

    attn = attn_from_v(v0)
    y_ref = torch.nn.functional.linear(attn * torch.sigmoid(gate), o0)

    _apply_r2_to_linear(v, r2, head_dim=head_dim, output=True)
    _apply_r2_to_linear(o, r2, head_dim=head_dim, output=False)

    attn_rot = attn_from_v(v.weight.double())
    # Offline-only (broken with gate):
    y_broken = torch.nn.functional.linear(attn_rot * torch.sigmoid(gate), o.weight.double())
    assert not torch.allclose(y_broken, y_ref, atol=1e-3, rtol=1e-3)

    # Online sandwich:
    unrot = apply_r2_to_heads(attn_rot, r2, head_dim=head_dim, inverse=True)
    gated = unrot * torch.sigmoid(gate)
    rerot = apply_r2_to_heads(gated, r2, head_dim=head_dim, inverse=False)
    y_online = torch.nn.functional.linear(rerot, o.weight.double())
    assert torch.allclose(y_online, y_ref, atol=1e-5, rtol=1e-5)


def test_r4_invariance_linear_and_experts():
    """R4 absorb + online Hadamard keeps SwiGLU→down equivalent."""

    torch.manual_seed(0)
    from llm_quant.spinquant.hadamard import fixed_hadamard_matrix
    from llm_quant.spinquant.rotate import (
        _absorb_r4_into_experts_down,
        _absorb_r4_into_linear_weight,
        _install_experts_r4_online,
        _install_linear_r4_pre_hook,
        absorb_r4,
    )

    hidden, inter, n_experts = 32, 16, 4
    # Dense down_proj
    down = nn.Linear(inter, hidden, bias=False).double()
    h = torch.randn(3, 5, inter, dtype=torch.float64)
    y_ref = F.linear(h, down.weight)
    r4 = fixed_hadamard_matrix(inter)
    _absorb_r4_into_linear_weight(down, r4)
    _install_linear_r4_pre_hook(down, r4)
    y = down(h)
    assert torch.allclose(y, y_ref, atol=1e-5, rtol=1e-5)

    # MoE 3D experts
    experts = _Experts(hidden, inter, n_experts).double()
    x = torch.randn(8, hidden, dtype=torch.float64)
    top_k_index = torch.tensor([[0, 1], [1, 2], [0, 3], [2, 3], [0, 1], [1, 2], [0, 2], [1, 3]])
    top_k_weights = torch.full((8, 2), 0.5, dtype=torch.float64)

    def _experts_ref(mod, hidden_states, idx, wts):
        out = torch.zeros_like(hidden_states)
        mask = F.one_hot(idx, num_classes=mod.down_proj.shape[0]).permute(2, 1, 0)
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e in hit:
            e = e[0]
            pos, tok = torch.where(mask[e])
            state = hidden_states[tok]
            gate, up = F.linear(state, mod.gate_up_proj[e]).chunk(2, dim=-1)
            mid = mod.act_fn(gate) * up
            cur = F.linear(mid, mod.down_proj[e]) * wts[tok, pos, None]
            out.index_add_(0, tok, cur)
        return out

    y_e_ref = _experts_ref(experts, x, top_k_index, top_k_weights)
    gu0 = experts.gate_up_proj.detach().clone()
    _absorb_r4_into_experts_down(experts.down_proj, r4)
    _install_experts_r4_online(experts, r4)
    assert torch.equal(experts.gate_up_proj, gu0)
    y_e = experts(x, top_k_index, top_k_weights)
    assert torch.allclose(y_e, y_e_ref, atol=1e-5, rtol=1e-5)

    # absorb_r4 via adapter on the toy model
    model = TinyQwen35()
    adapter = _adapter(model)
    stats, used = absorb_r4(adapter)
    assert stats.r4_linears == 2  # shared_expert.down × 2 layers
    assert stats.r4_expert_modules == 2
    assert stats.r4_skipped == 0
    assert 16 in used


def test_run_spinquant_with_r4_smoke():
    model = TinyQwen35()
    import llm_quant.spinquant.runner as runner

    real = runner.get_model_adapter

    def fake_adapter(m):
        if type(m).__name__ == "Qwen3_5MoeForConditionalGeneration":
            return _adapter(m)
        return real(m)

    runner.get_model_adapter = fake_adapter
    try:
        result = run_spinquant(model, seed=0, apply_r2=True, apply_r4=True)
    finally:
        runner.get_model_adapter = real

    assert result.apply_r4 is True
    assert result.r4_linears == 2
    assert result.r4_expert_modules == 2
    d = result.to_dict()
    assert d["apply_r4"] is True
    assert "online Hadamard" in d["note"]


def test_tied_embeddings_preserve_logits_through_norm_fusion_and_r1():
    torch.manual_seed(7)
    model = TinyQwen35()
    adapter = _adapter(model)
    text = adapter.text_model
    model.lm_head.weight = text.embed_tokens.weight
    model.config.tie_word_embeddings = True
    adapter.text_config.tie_word_embeddings = True
    with torch.no_grad():
        text.norm.weight.copy_(torch.linspace(-0.2, 0.3, text.norm.weight.numel()))
    tokens = torch.tensor([[0, 1, 3]])
    embedding_before = text.embed_tokens.weight.detach().clone()
    with torch.no_grad():
        expected = model.lm_head(text.norm(text.embed_tokens(tokens))).clone()
    fuse_residual_norms(adapter)
    assert model.lm_head.weight.data_ptr() != text.embed_tokens.weight.data_ptr()
    assert model.config.tie_word_embeddings is False
    assert adapter.text_config.tie_word_embeddings is False
    torch.testing.assert_close(text.embed_tokens.weight, embedding_before)
    with torch.no_grad():
        fused = model.lm_head(text.norm(text.embed_tokens(tokens)))
    torch.testing.assert_close(fused, expected, rtol=1e-5, atol=1e-5)
    absorb_r1(adapter, random_hadamard_matrix(32, seed=2))
    with torch.no_grad():
        rotated = model.lm_head(text.norm(text.embed_tokens(tokens)))
    torch.testing.assert_close(rotated, expected, rtol=1e-5, atol=1e-5)


def test_untied_head_keeps_its_parameter_identity():
    model = TinyQwen35()
    adapter = _adapter(model)
    parameter = model.lm_head.weight
    fuse_residual_norms(adapter)
    assert model.lm_head.weight is parameter


def test_tied_transformers_model_stays_untied_after_save_reload(tmp_path):
    from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM
    from llm_quant.gptq.adapters import get_model_adapter
    config = Qwen3_5TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=0, num_attention_heads=4,
                             num_key_value_heads=2, head_dim=8, tie_word_embeddings=True)
    model = Qwen3_5ForCausalLM(config).eval()
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        model.model.norm.weight.copy_(torch.linspace(-0.2, 0.3, 32))
        expected = model(ids, use_cache=False).logits.clone()
    adapter = get_model_adapter(model)
    fuse_residual_norms(adapter)
    absorb_r1(adapter, random_hadamard_matrix(32, seed=0))
    model.save_pretrained(tmp_path)
    restored = Qwen3_5ForCausalLM.from_pretrained(tmp_path).eval()
    assert restored.config.tie_word_embeddings is False
    assert restored.lm_head.weight.data_ptr() != restored.get_input_embeddings().weight.data_ptr()
    with torch.no_grad():
        actual = restored(ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
