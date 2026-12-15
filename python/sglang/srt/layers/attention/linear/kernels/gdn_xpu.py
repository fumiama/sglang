import sgl_kernel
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

    # Its XPU verify kernels keep batch-position scratch.
    supports_request_scratch = False

    supports_packed_decode = False
    supports_fused_proj_conv_decode = True
    # The strided Conv1D/recurrence route is parity-validated through TP4/B12.
    fused_proj_conv_decode_max_batch_size = 12
    defers_prefill_gates = True

    @property
    def supports_strided_target_verify_qkv(self) -> bool:
        return getattr(sgl_kernel, "GDN_VERIFY_STRIDED_QKV_BA_SUPPORTED", False)

    def _tokens(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.reshape(-1, x.shape[-2], x.shape[-1])
        if tokens.shape[0] > self.fused_proj_conv_decode_max_batch_size:
            return tokens.contiguous()
        return tokens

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

        causal_conv1d_update_xpu(
            mixed_qkv,
            conv_states,
            conv_weights,
            conv_bias,
            activation,
            conv_state_indices=cache_indices.clamp(min=0),
        )
        query = mixed_qkv[:, :q_dim].view(num_decodes, num_k_heads, head_k_dim)
        key = mixed_qkv[:, q_dim : q_dim + k_dim].view(
            num_decodes, num_k_heads, head_k_dim
        )
        value = mixed_qkv[:, q_dim + k_dim :].view(num_decodes, num_v_heads, head_v_dim)
        core_attn_out = self.decode(
            query,
            key,
            value,
            a,
            b,
            A_log=A_log,
            dt_bias=dt_bias,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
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
