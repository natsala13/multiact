import math
from einops import rearrange
from typing import Optional, Union, Callable

import torch
from torch import Tensor
from torch.nn import (
    TransformerDecoderLayer,
    TransformerDecoder,
    MultiheadAttention,
)
import torch.nn.functional as F
from torch.nn.functional import linear, softmax
from torch.nn.modules.transformer import _get_seq_len, _detect_is_causal_mask

def diff(x: Tensor, y: Tensor | float = 0):
    return ((x - y) ** 2).mean()


class AttentionStoreTransformerDecoderLayer(TransformerDecoderLayer):
    r"""This class should be identical to TransformerDecoderLayer, only saving the attention weights."""

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        tgt_is_causal: bool = False,
        memory_is_causal: bool = False,
        average_attn_weights: bool = True,
    ) -> tuple[Tensor, Tensor]:
        # see Fig. 1 of https://arxiv.org/pdf/2002.04745v1.pdf

        x = tgt

        assert not self.norm_first, "Not implemented yet..."
        # Default is set to False, leave it here in case needs to be tried.
        # if self.norm_first:   
        #     x = x + self._sa_block(
        #         self.norm1(x), tgt_mask, tgt_key_padding_mask, tgt_is_causal
        #     )
        #     x = x + self._mha_block(
        #         self.norm2(x),
        #         memory,
        #         memory_mask,
        #         memory_key_padding_mask,
        #         memory_is_causal,
        #     )
        #     x = x + self._ff_block(self.norm3(x))
        # else:
        x = self.norm1(
            x + self._sa_block(x, tgt_mask, tgt_key_padding_mask, tgt_is_causal)
        )

        ca, attention = self._mha_block(
                x,
                memory,
                memory_mask,
                memory_key_padding_mask,
                memory_is_causal,
                average_attn_weights=average_attn_weights,
            )
        x = self.norm2(x + ca)

        res = self._ff_block(x)
        res2 = x + res
        # with torch.no_grad():
        x = self.norm3(res2)
    
        return x, attention

    def _mha_block(
        self,
        x: Tensor,
        mem: Tensor,
        attn_mask: Optional[Tensor],
        key_padding_mask: Optional[Tensor],
        is_causal: bool = False,
        average_attn_weights: bool = True,
    ) -> tuple[Tensor, Tensor]:
        """Cross attention layer"""
        x, attention = self.multihead_attn(
            x,
            mem,
            mem,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            is_causal=is_causal,
            need_weights=True,
            average_attn_weights=average_attn_weights,
        )
        return self.dropout2(x), attention


class AttentionStoreTransformerDecoder(TransformerDecoder):
    r"""TransformerDecoder that return CA attention matrices."""

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        tgt_is_causal: Optional[bool] = None,
        memory_is_causal: bool = False,
        debug: int = -1,
        debug_condition: Tensor | None = None,
        **kwargs,
    ) -> tuple[Tensor, Tensor]:
        output = tgt

        seq_len = _get_seq_len(tgt, self.layers[0].self_attn.batch_first)
        tgt_is_causal = _detect_is_causal_mask(tgt_mask, tgt_is_causal, seq_len)

        all_attentions = []
        all_outputs = []
        for i, mod in enumerate(self.layers):
            # if debug_remove_jump_from_layer == i:
            #     assert debug_condition is not None, "debug_condition must be provided"
            #     memory = debug_condition

            output, attention = mod(
                output,
                memory if debug == -1 or i >= debug else debug_condition,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
                tgt_is_causal=tgt_is_causal,
                memory_is_causal=memory_is_causal,
                **kwargs,
            )
            all_attentions += [attention]
            all_outputs += [output]

        if self.norm is not None:
            output = self.norm(output)

        return output, torch.stack(all_attentions), torch.stack(all_outputs)


class NestedAttentionTransformerDecoderLayer(TransformerDecoderLayer):
    """Applying nested attention. meaning given a text condition and a nested condition, apply attention twice and inject one into the other."""
    def __init__(
        self,
        d_model: int,
        nhead: int,
        
        # dim_feedforward: int = 2048,
        # activation: Union[str, Callable[[Tensor], Tensor]] = F.relu,
        # layer_norm_eps: float = 1e-5,
        # norm_first: bool = False,
        
        dropout: float = 0.1,
        batch_first: bool = False,
        bias: bool = True,
        device=None,
        dtype=None,
        **kwargs
    ) -> None:
        super().__init__(
            d_model,
            nhead,
            # dim_feedforward,
            dropout=dropout,
            # activation,
            # layer_norm_eps,
            batch_first=batch_first,
            # norm_first,
            bias=bias,
            device=device,
            dtype=dtype,
            **kwargs
        )

        self.multihead_attn = NesteddMultiheadAttention(
            d_model,
            nhead,
            dropout=dropout,
            batch_first=batch_first,
            bias=bias,
            device=device,
            dtype=dtype,
        )
    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        nested_prompt: Tensor | None = None,
        nested_index: int = -1,
        nested_scale: int = 1,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        tgt_is_causal: bool = False,
        memory_is_causal: bool = False,
    ) -> tuple[Tensor, Tensor]:
        # see Fig. 1 of https://arxiv.org/pdf/2002.04745v1.pdf

        x = tgt

        assert not self.norm_first, "Not implemented yet..."

        x = self.norm1(
            x + self._sa_block(x, tgt_mask, tgt_key_padding_mask, tgt_is_causal)
        )

        ca, attention = self._mha_block(
                x,
                memory,
                memory_mask,
                memory_key_padding_mask,
                memory_is_causal,
                nested_prompt,
                nested_index,
                nested_scale
        )

        x = self.norm2(x + ca)
        x = self.norm3(x + self._ff_block(x))

        return x, attention
    
    # multihead attention block
    def _mha_block(
        self,
        x: Tensor,
        mem: Tensor,
        attn_mask: Optional[Tensor],
        key_padding_mask: Optional[Tensor],
        is_causal: bool = False,
        nested_prompt: Tensor | None = None,
        nested_index: int = -1,
        nested_scale: int = 1,
    ) -> tuple[Tensor, Tensor]:
        x, att = self.multihead_attn(
            x,
            mem,
            mem,
            nested_prompts=nested_prompt,
            nested_indexes=nested_index,
            nested_scale=nested_scale,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            is_causal=is_causal,
            need_weights=True,
        )
        return self.dropout2(x), att


class NestedAttentionTransformerDecoder(TransformerDecoder):
    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        nested_prompt: Tensor | None = None,
        nested_index: int = -1,
        nested_scale: int = 1,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        tgt_is_causal: Optional[bool] = None,
        memory_is_causal: bool = False,
    ) -> tuple[Tensor, list[Tensor]]:
        output = tgt

        seq_len = _get_seq_len(tgt, self.layers[0].self_attn.batch_first)
        tgt_is_causal = _detect_is_causal_mask(tgt_mask, tgt_is_causal, seq_len)

        all_attentions = []
        for mod in self.layers:
            output, attention = mod(
                output,
                memory,
                nested_prompt=nested_prompt,
                nested_index=nested_index,
                nested_scale=nested_scale,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
                tgt_is_causal=tgt_is_causal,
                memory_is_causal=memory_is_causal,
            )
            all_attentions += [attention]

        if self.norm is not None:
            output = self.norm(output)

        return output, all_attentions


class NesteddMultiheadAttention(MultiheadAttention):

    def _why_not_fast_path(
            self,
            key: Tensor,
            query: Tensor,
            value: Tensor,
            attn_mask: Optional[Tensor],
            key_padding_mask: Optional[Tensor]
    ) -> str:
        why_not_fast_path = ""
        if (
            (attn_mask is not None and torch.is_floating_point(attn_mask))
            or (key_padding_mask is not None)
            and torch.is_floating_point(key_padding_mask)
        ):
            why_not_fast_path = "floating-point masks are not supported for fast path."

        is_batched = query.dim() == 3
        is_fastpath_enabled = torch.backends.mha.get_fastpath_enabled()

        if not is_fastpath_enabled:
            why_not_fast_path = "torch.backends.mha.get_fastpath_enabled() was not True"
        elif not is_batched:
            why_not_fast_path = (
                f"input not batched; expected query.dim() of 3 but got {query.dim()}"
            )
        elif query is not key or key is not value:
            # When lifting this restriction, don't forget to either
            # enforce that the dtypes all match or test cases where
            # they don't!
            why_not_fast_path = "non-self attention was used (query, key, and value are not the same Tensor)"
        elif self.in_proj_bias is not None and query.dtype != self.in_proj_bias.dtype:
            why_not_fast_path = f"dtypes of query ({query.dtype}) and self.in_proj_bias ({self.in_proj_bias.dtype}) don't match"
        elif self.in_proj_weight is None:
            why_not_fast_path = "in_proj_weight was None"
        elif query.dtype != self.in_proj_weight.dtype:
            # this case will fail anyway, but at least they'll get a useful error message.
            why_not_fast_path = f"dtypes of query ({query.dtype}) and self.in_proj_weight ({self.in_proj_weight.dtype}) don't match"
        elif self.training:
            why_not_fast_path = "training is enabled"
        elif (self.num_heads % 2) != 0:
            why_not_fast_path = "self.num_heads is not even"
        elif not self.batch_first:
            why_not_fast_path = "batch_first was not True"
        elif self.bias_k is not None:
            why_not_fast_path = "self.bias_k was not None"
        elif self.bias_v is not None:
            why_not_fast_path = "self.bias_v was not None"
        elif self.add_zero_attn:
            why_not_fast_path = "add_zero_attn was enabled"
        elif not self._qkv_same_embed_dim:
            why_not_fast_path = "_qkv_same_embed_dim was not True"
        elif query.is_nested and (
            key_padding_mask is not None or attn_mask is not None
        ):
            why_not_fast_path = "supplying both src_key_padding_mask and src_mask at the same time \
                                 is not supported with NestedTensor input"
        elif torch.is_autocast_enabled():
            why_not_fast_path = "autocast is enabled"
        
        
        if not why_not_fast_path:
            tensor_args = (
                query,
                key,
                value,
                self.in_proj_weight,
                self.in_proj_bias,
                self.out_proj.weight,
                self.out_proj.bias,
            )
            # We have to use list comprehensions below because TorchScript does not support
            # generator expressions.
            if torch.overrides.has_torch_function(tensor_args):
                why_not_fast_path = "some Tensor argument has_torch_function"
            elif _is_make_fx_tracing():
                why_not_fast_path = "we are running make_fx tracing"
            elif not all(_check_arg_device(x) for x in tensor_args):
                why_not_fast_path = (
                    "some Tensor argument's device is neither one of "
                    f"cpu, cuda or {torch.utils.backend_registration._privateuse1_backend_name}"
                )
            elif torch.is_grad_enabled() and any(
                _arg_requires_grad(x) for x in tensor_args
            ):
                why_not_fast_path = (
                    "grad is enabled and at least one of query or the "
                    "input/output projection weights or biases requires_grad"
                )
        
        return why_not_fast_path

    def _calculate_masks(
            self, 
            key_padding_mask: Tensor | None,
            attn_mask: Tensor | None,
            query_type
    ) -> tuple[Tensor | None, Tensor | None]:
        key_padding_mask = F._canonical_mask(
            mask=key_padding_mask,
            mask_name="key_padding_mask",
            other_type=F._none_or_dtype(attn_mask),
            other_name="attn_mask",
            target_type=query_type,
        )

        attn_mask = F._canonical_mask(
            mask=attn_mask,
            mask_name="attn_mask",
            other_type=None,
            other_name="",
            target_type=query_type,
            check_other=False,
        )
    
        return key_padding_mask, attn_mask

    @property
    def attention_args(self) -> list:
        '''Use attention with Identity as out projection so that that step will be skipped.
        Then we can apply our nested attention manipulation and call the out projection ourself.
        '''
        return [
            self.embed_dim,
            self.num_heads,
            self.in_proj_weight,
            self.in_proj_bias,
            self.bias_k,
            self.bias_v,
            self.add_zero_attn,
            self.dropout,
            torch.eye(self.embed_dim, device=self.in_proj_weight.device),
            torch.zeros_like(self.out_proj.bias, device=self.in_proj_weight.device),
            # self.out_proj.weight,
            # self.out_proj.bias,
        ]

    @property
    def projections(self) -> dict:
        if self._qkv_same_embed_dim:
            return {}

        return {
            'use_separate_proj_weight': True,
            'q_proj_weight': self.q_proj_weight,
            'k_proj_weight': self.k_proj_weight,
            'v_proj_weight': self.v_proj_weight,
        }

    @staticmethod
    def _scale_keys(key: Tensor, nested_indexes: list[int], scales: list[float]) -> Tensor:
        '''Scale each key[i] by a factor scales[i] for i in nested indexes.
        
        We want to scale the attention given at each nested index so we factor the key 
        in advance which will matematically lead to factoring the attention istself.
        '''
        if len(scales) == 0:
            return key
        
        scale_vec = torch.ones(key.shape[0])
        scale_vec[nested_indexes] = torch.tensor(scales)

        scale_vec = rearrange(scale_vec, 'prompt -> prompt 1 1').cuda()

        return scale_vec * key

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        nested_prompts: list[Tensor] = [],
        nested_indexes: list[int] = [],
        nested_scale: list[float] = [],
        key_padding_mask: Optional[Tensor] = None,
        need_weights: bool = True,
        attn_mask: Optional[Tensor] = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ) -> tuple[Tensor, Optional[Tensor]]:
        
        is_batched = query.dim() == 3

        key_padding_mask, attn_mask = self._calculate_masks(key_padding_mask, attn_mask, query.dtype)

        why_not_fast_path = self._why_not_fast_path(
            key, query, value, attn_mask, key_padding_mask
        )
        if not why_not_fast_path:
            merged_mask, mask_type = self.merge_masks(
                attn_mask, key_padding_mask, query
            )

            if self.in_proj_bias is not None and self.in_proj_weight is not None:
                return torch._native_multi_head_attention(
                    query,
                    key,
                    value,
                    self.embed_dim,
                    self.num_heads,
                    self.in_proj_weight,
                    self.in_proj_bias,
                    self.out_proj.weight,
                    self.out_proj.bias,
                    merged_mask,
                    need_weights,
                    average_attn_weights,
                    mask_type,
                )

        any_nested = query.is_nested or key.is_nested or value.is_nested
        assert not any_nested, (
            "MultiheadAttention does not support NestedTensor outside of its fast path. "
            + f"The fast path was not hit because {why_not_fast_path}"
        )

        if self.batch_first and is_batched:
            # make sure that the transpose op does not affect the "is" property
            if key is value:
                if query is key:
                    query = key = value = query.transpose(1, 0)
                else:
                    query, key = (x.transpose(1, 0) for x in (query, key))
                    value = key
            else:
                query, key, value = (x.transpose(1, 0) for x in (query, key, value))

        attention_kwargs = {
            'training': self.training,
            'key_padding_mask': key_padding_mask,
            'attn_mask': attn_mask,
            'is_causal': is_causal,
            **self.projections
        }

        if key.shape[0] == 2 or all(s == -1 for s in nested_scale):
            nested_prompts = []
            nested_indexes = []
            nested_scale = []

        if len(nested_prompts) > 0:
            value = value.clone()
            for index in nested_indexes:
                value[index] = 0.0

        key = self._scale_keys(key, nested_indexes, nested_scale)

        # TODO: A problem here is also we zeroed value[nested index] the bias projection still adds some value to it.
        output, attn_weights = F.multi_head_attention_forward(
            query,
            key,
            value,
            *self.attention_args,
            **attention_kwargs,
            average_attn_weights=False,
            need_weights=True
        )

        assert attn_weights is not None  # for mypy
        save_nested_attentions = []
        if len(nested_prompts) > 0:
            for nested_prompt, nested_index in zip(nested_prompts, nested_indexes):
                _, nested_attention , nested_values = self.simplified_attention(
                    query,
                    nested_prompt,
                    nested_prompt,
                    self.in_proj_weight,
                    self.in_proj_bias,
                    torch.eye(self.embed_dim, device=self.in_proj_weight.device),
                    torch.zeros_like(self.out_proj.bias, device=self.in_proj_weight.device),
                    average_attn_weights=False,
                    )
                nested_out = torch.bmm(nested_attention[0], nested_values)
                heads_nested_value = attn_weights[0, ..., nested_index].unsqueeze(-1) * nested_out
                output += rearrange(heads_nested_value, 'heads time dim -> time 1 (heads dim)')
                save_nested_attentions += [nested_attention]

        tgt_len, bsz, _ = query.shape
        attn_output = linear(output, self.out_proj.weight, self.out_proj.bias)
        attn_output = attn_output.view(tgt_len, bsz, attn_output.size(2))

        if self.batch_first and is_batched:
            return output.transpose(1, 0), attn_weights
        else:
            if len(save_nested_attentions) == 0:
                return attn_output, attn_weights.mean(dim=1)
            else:
                return attn_output, (attn_weights.mean(dim=1), save_nested_attentions[0].mean(dim=1))
    

    def simplified_attention(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        in_proj_weight: Tensor,
        in_proj_bias: Tensor,
        out_proj_weight: Tensor,
        out_proj_bias: Tensor,
        
        num_heads: int = 4,
        average_attn_weights: bool = True,
        debug_zero: bool = False
    ) -> tuple[Tensor, Tensor, Tensor]:
        '''Simplified version of attention - plus it returns the values projection.'''

        tgt_len, bsz, embed_dim = query.shape
        src_len, _, _ = key.shape

        # key_padding_mask = _canonical_mask(  # TODO: Is needed?
        # attn_mask = _canonical_mask(  # TODO: Is needed?
        
        head_dim = embed_dim // num_heads

        w_q, w_k, w_v = in_proj_weight.chunk(3)
        b_q, b_k, b_v = in_proj_bias.chunk(3)
        q, k, v = linear(query, w_q, b_q), linear(key, w_k, b_k), linear(value, w_v, b_v)
    

        q = q.view(tgt_len, bsz * num_heads, head_dim).transpose(0, 1)
        k = k.view(k.shape[0], bsz * num_heads, head_dim).transpose(0, 1)
        v = v.view(v.shape[0], bsz * num_heads, head_dim).transpose(0, 1)

        # TODO: Check if this bias is that important??
        # if debug_zero:
        #     v[:, -2] = 0.0  # This hard codded patch does not let us run any code other than our example.

        # key_padding_mask = (  # TODO: is needed?

        src_len = k.size(1)

        B, Nt, E = q.shape
        q_scaled = q * math.sqrt(1.0 / float(E))

        attn_output_weights = torch.bmm(q_scaled, k.transpose(-2, -1))

        attn_output_weights = softmax(attn_output_weights, dim=-1)

        attn_output = torch.bmm(attn_output_weights, v)  # attn - [4, 120, 6], v - [4, 6, 128], out - [4, 120, 128]
        attn_output = (
            attn_output.transpose(0, 1).contiguous().view(tgt_len * bsz, embed_dim)  # out - [120, 512]  rearrange(res3, 'heads time dim -> time (heads dim)'
        )
        attn_output = linear(attn_output, out_proj_weight, out_proj_bias) # out - [120, 512]
        attn_output = attn_output.view(tgt_len, bsz, attn_output.size(1))  # out - [120, 1, 512]

        # optionally average attention weights over heads
        attn_output_weights = attn_output_weights.view(bsz, num_heads, tgt_len, src_len)  # out - [1, 4, 120, 6]
        if average_attn_weights:
            attn_output_weights = attn_output_weights.mean(dim=1)

        return attn_output, attn_output_weights, v

