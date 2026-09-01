"""Tests for learned SpinQuant R1 (Cayley SGDG + online wrappers)."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm_quant.gptq.adapters import QwenGPTQAdapter
from llm_quant.spinquant.cayley import SGDG
from llm_quant.spinquant.fake_quant import fake_quantize_weight
from llm_quant.spinquant.fuse_norm import fuse_residual_norms
from llm_quant.spinquant.hadamard import orthogonality_error, random_hadamard_matrix
from llm_quant.spinquant.learn_r1 import learn_r1
from llm_quant.spinquant.online_r1 import install_online_r1, uninstall_online_r1
from llm_quant.spinquant.rotate import absorb_r1


class _RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = 1e-6

    def forward(self, x):
        var = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return x * (1.0 + self.weight)


_RMSNorm.__name__ = "Qwen3_5MoeRMSNorm"


class _Router(nn.Module):
    def __init__(self, hidden: int, n_experts: int, top_k: int = 2):
        super().__init__()
        self.top_k = top_k
        self.num_experts = n_experts
        self.hidden_dim = hidden
        self.weight = nn.Parameter(torch.randn(n_experts, hidden) * 0.02)

    def forward(self, hidden_states):
        hs = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hs, self.weight)
        router_logits = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
        router_top_value, router_indices = torch.topk(router_logits, self.top_k, dim=-1)
        router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)
        router_top_value = router_top_value.to(router_logits.dtype)
        return router_logits, router_top_value, router_indices


class _Experts(nn.Module):
    def __init__(self, hidden: int, intermediate: int, n_experts: int):
        super().__init__()
        self.num_experts = n_experts
        self.gate_up_proj = nn.Parameter(
            torch.randn(n_experts, 2 * intermediate, hidden) * 0.02
        )
        self.down_proj = nn.Parameter(
            torch.randn(n_experts, hidden, intermediate) * 0.02
        )
        self.act_fn = F.silu

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(
                top_k_index, num_classes=self.num_experts
            )
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate, up = F.linear(current_state, self.gate_up_proj[expert_idx]).chunk(
                2, dim=-1
            )
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = F.linear(
                current_hidden_states, self.down_proj[expert_idx]
            )
            current_hidden_states = (
                current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            )
            final_hidden_states.index_add_(
                0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
            )
        return final_hidden_states


class _Shared(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)
        self.act_fn = F.silu

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _MLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int, n_experts: int):
        super().__init__()
        self.gate = _Router(hidden, n_experts)
        self.experts = _Experts(hidden, intermediate, n_experts)
        self.shared_expert = _Shared(hidden, intermediate)
        self.shared_expert_gate = nn.Linear(hidden, 1, bias=False)

    def forward(self, hidden_states):
        b, t, h = hidden_states.shape
        flat = hidden_states.view(-1, h)
        shared = self.shared_expert(flat)
        _, routing_weights, selected = self.gate(flat)
        expert_out = self.experts(flat, selected, routing_weights)
        shared = torch.sigmoid(self.shared_expert_gate(flat)) * shared
        out = (expert_out + shared).view(b, t, h)
        return out


class _Attn(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x):
        # Toy attention: skip softmax for speed/stability in unit tests.
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        ctx = torch.softmax(q @ k.transpose(-1, -2) / (q.shape[-1] ** 0.5), dim=-1) @ v
        return self.o_proj(ctx)


class _Layer(nn.Module):
    def __init__(self, hidden: int, intermediate: int, n_experts: int):
        super().__init__()
        self.input_layernorm = _RMSNorm(hidden)
        self.post_attention_layernorm = _RMSNorm(hidden)
        self.self_attn = _Attn(hidden)
        self.mlp = _MLP(hidden, intermediate, n_experts)

    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _Text(nn.Module):
    def __init__(self, hidden: int, vocab: int, intermediate: int, n_experts: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList(
            [_Layer(hidden, intermediate, n_experts) for _ in range(2)]
        )
        self.norm = _RMSNorm(hidden)

    def forward(self, input_ids):
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class TinyCausalQwen35(nn.Module):
    def __init__(self, hidden=32, vocab=64, intermediate=16, n_experts=4):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = _Text(hidden, vocab, intermediate, n_experts)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(
                hidden_size=hidden,
                num_attention_heads=4,
                num_key_value_heads=4,
                head_dim=hidden // 4,
            ),
            model_type="qwen3_5_moe",
            use_cache=False,
        )

    def forward(self, input_ids, labels=None):
        hidden = self.model.language_model(input_ids)
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )
        return SimpleNamespace(logits=logits, loss=loss)


TinyCausalQwen35.__name__ = "Qwen3_5MoeForConditionalGeneration"


def _adapter(model: TinyCausalQwen35) -> QwenGPTQAdapter:
    text = model.model.language_model
    return QwenGPTQAdapter(
        model=model,
        text_model=text,
        text_config=model.config.text_config,
        tensor_prefix="model.language_model.layers",
        model_family="qwen3_5_moe",
    )


def test_fake_quant_ste_has_grad():
    w = torch.randn(8, 64, requires_grad=True)
    q = fake_quantize_weight(w, bits=4, groupsize=64)
    q.sum().backward()
    assert w.grad is not None
    assert torch.isfinite(w.grad).all()


def test_sgdg_preserves_orthogonality():
    r = nn.Parameter(random_hadamard_matrix(16, seed=0).float())
    opt = SGDG([r], lr=0.5, stiefel=True)
    for _ in range(5):
        loss = (r @ torch.randn(16, 4)).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert orthogonality_error(r.detach().double()) < 1e-4


def test_online_r1_matches_absorb_without_quant():
    torch.manual_seed(0)
    model = TinyCausalQwen35()
    adapter = _adapter(model)
    fuse_residual_norms(adapter)
    r1 = random_hadamard_matrix(32, seed=3)

    ids = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        ref_logits = model(ids).logits.clone()

    # Online R1 with w_bits=16 should match unrotated fused model (exact).
    r1_param = nn.Parameter(r1.float())
    install_online_r1(adapter, r1_param, w_bits=16, groupsize=64)
    with torch.no_grad():
        online_logits = model(ids).logits.clone()
    uninstall_online_r1(adapter)
    assert torch.allclose(online_logits, ref_logits, atol=1e-4, rtol=1e-4)

    # Absorb path should also match.
    absorb_r1(adapter, r1)
    with torch.no_grad():
        absorbed_logits = model(ids).logits.clone()
    assert torch.allclose(absorbed_logits, ref_logits, atol=1e-4, rtol=1e-4)


def test_learn_r1_smoke_cpu():
    torch.manual_seed(0)
    model = TinyCausalQwen35()
    # get_model_adapter via class name
    from llm_quant.gptq.adapters import get_model_adapter

    adapter = get_model_adapter(model)
    assert adapter.model_family == "qwen3_5_moe"

    r1_init = random_hadamard_matrix(32, seed=0)
    batches = [torch.randint(0, 64, (1, 16)) for _ in range(3)]
    result = learn_r1(
        model,
        tokenizer=None,
        seed=0,
        device="cpu",
        max_steps=3,
        lr=0.5,
        seq_len=16,
        w_bits=4,
        groupsize=16,
        fuse_norms=True,
        r1_init=r1_init,
        log_every=1,
        batches=iter(batches),
    )
    assert result.r1.shape == (32, 32)
    assert result.orthogonality_error < 1e-5
    # Learning under fake-quant should move R1 away from the Hadamard init.
    delta = (result.r1 - r1_init).abs().max().item()
    assert delta > 1e-4
    assert result.final_loss == result.final_loss  # not NaN
