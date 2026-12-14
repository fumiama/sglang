import torch
from sgl_kernel import gated_delta_rule, gated_delta_rule_verify
from sgl_kernel.mamba import causal_conv1d_update_verify_xpu, causal_conv1d_update_xpu

from sglang.kernels.ops.attention.linear.fused_gdn_gating import fused_gdn_gating
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel


def causal_conv1d_verify_xpu(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    activation: str | None,
    *,
    conv_state_indices: torch.Tensor,
    intermediate_conv_window: torch.Tensor,
    intermediate_state_indices: torch.Tensor,
    retrieve_next_token: torch.Tensor | None,
    retrieve_next_sibling: torch.Tensor | None,
    retrieve_parent_token: torch.Tensor | None,
) -> torch.Tensor:
    return causal_conv1d_update_verify_xpu(
        x,
        conv_state,
        weight,
        intermediate_conv_window,
        intermediate_state_indices,
        retrieve_next_token,
        retrieve_next_sibling,
        retrieve_parent_token,
        bias=bias,
        activation=activation,
        cache_indices=conv_state_indices,
    )


def causal_conv1d_update_xpu_dispatch(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    **kwargs,
) -> torch.Tensor:
    if "intermediate_conv_window" in kwargs:
        return causal_conv1d_verify_xpu(
            x, conv_state, weight, bias, activation, **kwargs
        )
    return causal_conv1d_update_xpu(x, conv_state, weight, bias, activation, **kwargs)


class XpuGDNKernel(TritonGDNKernel):
    """Standalone SYCL GDN recurrence, with Triton for unsupported prefill modes."""

    supports_packed_decode = False
    supports_fused_proj_conv_decode = True
    supports_strided_target_verify_qkv = True
    defers_prefill_gates = True

    @staticmethod
    def _tokens(x: torch.Tensor) -> torch.Tensor:
        return x.reshape(-1, x.shape[-2], x.shape[-1])

    @staticmethod
    def can_use_fused_proj_conv_decode(
        *,
        projected_qkvz: torch.Tensor,
        projected_ba: torch.Tensor,
        conv_weights: torch.Tensor | tuple[torch.Tensor, ...] | None,
        conv_bias: torch.Tensor | tuple[torch.Tensor, ...] | None,
        activation: str | None,
        A_log: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor | None,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
    ) -> bool:
        num_decodes = projected_qkvz.shape[0]
        if (
            num_decodes <= 0
            or query_start_loc is None
            or projected_qkvz.ndim != 2
            or projected_ba.ndim != 2
            or projected_ba.shape[0] != num_decodes
            or not projected_qkvz.is_contiguous()
            or not projected_ba.is_contiguous()
            or activation not in ("silu", "swish")
            or not isinstance(conv_weights, torch.Tensor)
            or (conv_bias is not None and not isinstance(conv_bias, torch.Tensor))
            or A_log is None
            or dt_bias is None
            or not conv_weights.is_contiguous()
            or not A_log.is_contiguous()
            or not dt_bias.is_contiguous()
            or ssm_states.shape[0] <= 0
            or not ssm_states[0].is_contiguous()
            or query_start_loc.numel() != num_decodes + 1
            or cache_indices.numel() < num_decodes
            or num_k_heads <= 0
            or num_v_heads % num_k_heads != 0
        ):
            return False
        expected_qkvz_dim = num_k_heads * (
            2 * head_k_dim + 2 * head_v_dim * (num_v_heads // num_k_heads)
        )
        return (
            projected_qkvz.shape[1] == expected_qkvz_dim
            and projected_ba.shape[1] == 2 * num_v_heads
        )

    def fused_proj_conv_decode(
        self,
        projected_qkvz: torch.Tensor,
        projected_ba: torch.Tensor,
        *,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        conv_weights: torch.Tensor,
        conv_bias: torch.Tensor | None,
        activation: str,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_decodes = projected_qkvz.shape[0]
        q_dim = num_k_heads * head_k_dim
        k_dim = q_dim
        v_dim = num_v_heads * head_v_dim
        mixed_qkv = projected_qkvz[:, : q_dim + k_dim + v_dim]
        z = projected_qkvz[:, q_dim + k_dim + v_dim :].view(
            num_decodes, num_v_heads, head_v_dim
        )
        b = projected_ba[:, :num_v_heads]
        a = projected_ba[:, num_v_heads:]

        state_idx = cache_indices[:num_decodes].to(torch.int32).clamp(min=0)
        if not state_idx.is_contiguous():
            state_idx = state_idx.contiguous()
        query_start_loc_i32 = query_start_loc.to(torch.int32)
        if not query_start_loc_i32.is_contiguous():
            query_start_loc_i32 = query_start_loc_i32.contiguous()

        causal_conv1d_update_xpu(
            mixed_qkv,
            conv_states,
            conv_weights,
            conv_bias,
            activation,
            conv_state_indices=state_idx,
        )
        query = mixed_qkv[:, :q_dim].view(num_decodes, num_k_heads, head_k_dim)
        key = mixed_qkv[:, q_dim : q_dim + k_dim].view(
            num_decodes, num_k_heads, head_k_dim
        )
        value = mixed_qkv[:, q_dim + k_dim :].view(num_decodes, num_v_heads, head_v_dim)
        core_attn_out = value.new_empty(value.shape)
        gated_delta_rule(
            core_attn_out,
            query,
            key,
            value,
            b,
            a,
            A_log,
            dt_bias,
            ssm_states,
            query_start_loc_i32,
            state_idx,
            num_prefills=0,
            num_decodes=num_decodes,
        )
        return core_attn_out, z

    def decode(
        self,
        q,
        k,
        v,
        a,
        b,
        *,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        query_start_loc,
        **kwargs,
    ):
        out = v.new_empty(v.shape)
        gated_delta_rule(
            out.reshape(-1, *out.shape[-2:]),
            self._tokens(q),
            self._tokens(k),
            self._tokens(v),
            b,
            a,
            A_log,
            dt_bias,
            ssm_states,
            query_start_loc,
            cache_indices.clamp(min=0),
            num_prefills=0,
            num_decodes=cache_indices.numel(),
        )
        return out

    def extend(
        self,
        q,
        k,
        v,
        g,
        beta,
        *,
        ssm_states,
        cache_indices,
        query_start_loc,
        **kwargs,
    ):
        a, b = kwargs.get("a"), kwargs.get("b")
        if (
            a is None
            or b is None
            or not kwargs.get("inplace_update", True)
            or kwargs.get("track_state") is not None
            or kwargs.get("needs_track_state", False)
        ):
            if g is None:
                g, beta = fused_gdn_gating(kwargs["A_log"], a, b, kwargs["dt_bias"])
            return super().extend(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                **kwargs,
            )
        out = v.new_empty(v.shape)
        gated_delta_rule(
            out.reshape(-1, *out.shape[-2:]),
            self._tokens(q),
            self._tokens(k),
            self._tokens(v),
            b,
            a,
            kwargs["A_log"],
            kwargs["dt_bias"],
            ssm_states,
            query_start_loc,
            cache_indices,
            num_prefills=cache_indices.numel(),
            num_decodes=0,
            has_initial_state=kwargs["extend_prefix_lens"] > 0,
        )
        return out, None, None

    def target_verify(
        self,
        A_log,
        dt_bias,
        q,
        k,
        v,
        a,
        b,
        *,
        ssm_states,
        cache_indices,
        query_start_loc,
        intermediate_states_buffer,
        intermediate_state_indices,
        cache_steps,
        retrieve_parent_token,
        **kwargs,
    ):
        out = v.new_empty(v.shape)
        # Padded graph replays carry -1 slots; the seed-state load is unguarded.
        num_seqs = query_start_loc.numel() - 1
        seed_indices = cache_indices[:num_seqs].clamp(min=0)
        gated_delta_rule_verify(
            out.reshape(-1, *out.shape[-2:]),
            self._tokens(q),
            self._tokens(k),
            self._tokens(v),
            b,
            a,
            A_log,
            dt_bias,
            ssm_states,
            seed_indices,
            intermediate_states_buffer,
            intermediate_state_indices[:num_seqs],
            cache_steps,
            retrieve_parent_token=retrieve_parent_token,
        )
        return out
