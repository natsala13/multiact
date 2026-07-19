from __future__ import annotations
from typing import Optional, Tuple, List, Callable

import torch
from torch import Tensor
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from torch.nn.functional import relu
from torch.nn.modules.activation import MultiheadAttention

def assert_padding_type(src_key_padding_mask: Optional[Tensor]):
    if src_key_padding_mask is not None:
            _skpm_dtype = src_key_padding_mask.dtype
            if _skpm_dtype != torch.bool and not torch.is_floating_point(src_key_padding_mask):
                raise AssertionError(
                    "only bool and floating types of key_padding_mask are supported")
            
            
class AttentionStoreTransformerEncoderLayer(TransformerEncoderLayer):
    """Should be identical to TransformerEncoderLayer, except that it stores the attention weights."""
    __constants__ = ['batch_first', 'norm_first']

    # def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1,
    #              activation: Union[str, Callable[[Tensor], Tensor]] = F.relu,
    #              layer_norm_eps: float = 1e-5, batch_first: bool = False, norm_first: bool = False,
    #              device=None, dtype=None) -> None:
    #     factory_kwargs = {'device': device, 'dtype': dtype}
    #     super(TransformerEncoderLayer, self).__init__()
    #     self.self_attn = MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first,
    #                                         **factory_kwargs)
    #     # Implementation of Feedforward model
    #     self.linear1 = Linear(d_model, dim_feedforward, **factory_kwargs)
    #     self.dropout = Dropout(dropout)
    #     self.linear2 = Linear(dim_feedforward, d_model, **factory_kwargs)

    #     self.norm_first = norm_first
    #     self.norm1 = LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
    #     self.norm2 = LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
    #     self.dropout1 = Dropout(dropout)
    #     self.dropout2 = Dropout(dropout)

    #     # Legacy string support for activation function.
    #     if isinstance(activation, str):
    #         activation = _get_activation_fn(activation)

    #     # We can't test self.activation in forward() in TorchScript,
    #     # so stash some information about it instead.
    #     if activation is F.relu or isinstance(activation, torch.nn.ReLU):
    #         self.activation_relu_or_gelu = 1
    #     elif activation is F.gelu or isinstance(activation, torch.nn.GELU):
    #         self.activation_relu_or_gelu = 2
    #     else:
    #         self.activation_relu_or_gelu = 0
    #     self.activation = activation

    # def __setstate__(self, state):
    #     super(TransformerEncoderLayer, self).__setstate__(state)
    #     if not hasattr(self, 'activation'):
    #         self.activation = F.relu


    def forward(self, src: Tensor, src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        assert_padding_type(src_key_padding_mask)

        x = src
        if self.norm_first:
            sa, attention_weight = self._sa_block(self.norm1(x), src_mask, src_key_padding_mask)
            x = x + sa
            x = x + self._ff_block(self.norm2(x))
        else:
            sa, attention_weight = self._sa_block(x, src_mask, src_key_padding_mask)
            x = self.norm1(x + sa)
            x = self.norm2(x + self._ff_block(x))

        return x, attention_weight

    # self-attention block
    def _sa_block(self, x: Tensor, attn_mask: Optional[Tensor],
                   key_padding_mask: Optional[Tensor]) -> Tuple[Tensor, Tensor]:
        x, attention = self.self_attn(x, x, x,
                           attn_mask=attn_mask,
                           key_padding_mask=key_padding_mask,
                           need_weights=True)
        return self.dropout1(x), attention

    # feed forward block
    def _ff_block(self, x: Tensor) -> Tensor:
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout2(x)


class AttentionStoreTransformerEncoder(TransformerEncoder):
    r"""Should be identical to TransformerEncoder, except that it stores the attention weights."""

    def forward(self, src: Tensor, mask: Optional[Tensor] = None, 
                src_key_padding_mask: Optional[Tensor] = None) -> Tuple[Tensor, List[Tensor]]:
        assert_padding_type(src_key_padding_mask)


        output = src
        src_key_padding_mask_for_layers = src_key_padding_mask

        attention_layers = []
        for mod in self.layers:
            output, attention = mod(output, src_mask=mask, src_key_padding_mask=src_key_padding_mask_for_layers)
            attention_layers.append(attention)            

        if self.norm is not None:
            output = self.norm(output)

        return output, attention_layers


            
class AttentionInjectLayer(TransformerEncoderLayer):
    """Attention layer which let you inject a second matrix along the K seq dimension."""
    def forward(self, src: Tensor, inject: Tensor, src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None) -> Tensor:
        assert_padding_type(src_key_padding_mask)

        x = src
        x_inject = torch.cat((src, inject))
        if self.norm_first:
            sa = self._sa_block(self.norm1(x), self.norm1(x_inject), src_mask, src_key_padding_mask)
            x = x + sa
            x = x + self._ff_block(self.norm2(x))
        else:
            sa = self._sa_block(x, x_inject, src_mask, src_key_padding_mask)
            x = self.norm1(x + sa)
            x = self.norm2(x + self._ff_block(x))

        return x

    def _sa_block(self, x: Tensor, x_inject: Tensor, attn_mask: Optional[Tensor],
                   key_padding_mask: Optional[Tensor]) -> Tensor:
        x, _ = self.self_attn(x, x_inject, x_inject,  # Q, K, V
                           attn_mask=attn_mask,
                           key_padding_mask=key_padding_mask)
        return self.dropout1(x)

    def _ff_block(self, x: Tensor) -> Tensor:
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout2(x)


class AttentionStoreEmbeddingsTransformerEncoder(TransformerEncoder):
    """Transformer which store and return all embeddings - No need of special attention layer."""

    def forward(self, src: Tensor, mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None) -> Tuple[Tensor, List[Tensor]]:
        assert_padding_type(src_key_padding_mask)
        assert not isinstance(self.layers[0], AttentionInjectLayer)

        output = src
        src_key_padding_mask_for_layers = src_key_padding_mask

        embedding_layers = [output.detach().clone()]
        for mod in self.layers:
            output = mod(output, src_mask=mask, src_key_padding_mask=src_key_padding_mask_for_layers)
            embedding_layers.append(output.detach().clone())

        if self.norm is not None:
            output = self.norm(output)

        return output, embedding_layers


class AttentionInjectEmbeddingsTransformerEncoder(TransformerEncoder):
    """Transformer which let you inject input from one self encoder to a second one along K, V dimension.
    Need of an Attention Inject layers."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert isinstance(self.layers[0], AttentionInjectLayer)
    
    def forward(self, src: Tensor, embeddings: list[Tensor],
                mask: Optional[Tensor] = None, 
                src_key_padding_mask: Optional[Tensor] = None) -> Tensor:
        assert_padding_type(src_key_padding_mask)

        output = src
        src_key_padding_mask_for_layers = src_key_padding_mask

        for mod, embedding_inject in zip(self.layers, embeddings):
            output = mod(output, inject=embedding_inject, src_mask=mask,
                          src_key_padding_mask=src_key_padding_mask_for_layers)

        if self.norm is not None:
            output = self.norm(output)

        return output


class SymetricInjectLayer(TransformerEncoderLayer):
    """Attention layer, containing self attention (one or two layers)
    And can concatenate output of another layer into either any or all K, Q, V matrices.
    """
    def __init__(self, d_model: int, nhead: int, dropout: float=0.1,
                second_attention: bool=False, batch_first: bool=False,
                device=None, dtype=None, zero_projection: bool=True,
                norm_twice: bool=False, **kwargs) -> None:
        super().__init__(d_model, nhead, dropout=dropout, batch_first=batch_first,
                          device=device, dtype=dtype, **kwargs)

        self.second_attention = second_attention
        self.norm_twice = norm_twice
        if second_attention:
            self._self_attn2 = MultiheadAttention(d_model, nhead, dropout=dropout,
                                                batch_first=batch_first, device=device, dtype=dtype)           
            if zero_projection:
                torch.nn.init.zeros_(self.self_attn2.in_proj_weight)
                torch.nn.init.zeros_(self.self_attn2.out_proj.weight)

    @property
    def self_attn2(self):
        return self._self_attn2 if self.second_attention else self.self_attn

    def pre_forward(self, src: Tensor, src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None) -> Tensor:
        assert_padding_type(src_key_padding_mask)

        if not self.second_attention:
            return src
        
        num_tokens = len(src)
        first_padding_mask = src_key_padding_mask[:, :num_tokens] if src_key_padding_mask is not None else None
        sa = self._sa_block(src, src, src_mask, first_padding_mask, self.self_attn)

        if self.norm_twice:
            x = self.norm1(src + sa)
            return self.norm2(x + self._ff_block(x))
        else:
            return src + sa

    def forward(self, x: Tensor, inject: Tensor, src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None) -> Tensor:
        assert_padding_type(src_key_padding_mask)        

        x_inject = torch.cat((x, inject))
        sa = self._sa_block(x, x_inject, src_mask, src_key_padding_mask, self.self_attn2)

        x = self.norm1(x + sa)
        return self.norm2(x + self._ff_block(x))

    def _sa_block(self, x: Tensor, x_inject: Tensor, attn_mask: Optional[Tensor],
                   key_padding_mask: Optional[Tensor], atention_func: Callable) -> Tensor:
        x, _ = atention_func(x, x_inject, x_inject,  # Q, K, V
                                attn_mask=attn_mask,
                                key_padding_mask=key_padding_mask)
        return self.dropout1(x)

    def _ff_block(self, x: Tensor) -> Tensor:
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout2(x)


def _mse(x: torch.Tensor, y: torch.Tensor) ->float:
    return ((x - y) ** 2).mean().item()

class DoubleInjectTransformerEncoder(TransformerEncoder):
    """Running the same transformer twice, while injecting K, Q, V matrices from one inference to anoter."""
    
    def forward(self, actor1: Tensor, actor2: Tensor, mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None) -> tuple[Tensor, Tensor]:
        assert_padding_type(src_key_padding_mask)
        assert isinstance(self.layers[0], SymetricInjectLayer)

        x1, x2 = actor1, actor2
        for layer in self.layers:
            y1 = layer.pre_forward(x1, src_mask=mask, src_key_padding_mask=src_key_padding_mask)
            y2 = layer.pre_forward(x2, src_mask=mask, src_key_padding_mask=src_key_padding_mask)

            x1 = layer(y1, y2, src_mask=mask, src_key_padding_mask=src_key_padding_mask)
            x2 = layer(y2, y1, src_mask=mask, src_key_padding_mask=src_key_padding_mask)
            # print(f'mse: {(_mse(x1, x2)):.4f}')


        return x1, x2



############
### OFIR ###

from typing import Any, Callable, Optional, Union
import torch.nn.functional as F


class TransformerEncoderLayerWithAttn(TransformerEncoderLayer):

    def __init__(
        self,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.attn_weight_lst = []

    def forward(
        self,
        src: Tensor,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        is_causal: bool = False,
    ) -> Tensor:
        src_key_padding_mask = F._canonical_mask(
            mask=src_key_padding_mask,
            mask_name="src_key_padding_mask",
            other_type=F._none_or_dtype(src_mask),
            other_name="src_mask",
            target_type=src.dtype,
        )

        src_mask = F._canonical_mask(
            mask=src_mask,
            mask_name="src_mask",
            other_type=None,
            other_name="",
            target_type=src.dtype,
            check_other=False,
        )

        is_fastpath_enabled = torch.backends.mha.get_fastpath_enabled()

        why_not_sparsity_fast_path = ""
        if not is_fastpath_enabled:
            why_not_sparsity_fast_path = (
                "torch.backends.mha.get_fastpath_enabled() was not True"
            )
        elif not src.dim() == 3:
            why_not_sparsity_fast_path = (
                f"input not batched; expected src.dim() of 3 but got {src.dim()}"
            )
        elif self.training:
            why_not_sparsity_fast_path = "training is enabled"
        elif not self.self_attn.batch_first:
            why_not_sparsity_fast_path = "self_attn.batch_first was not True"
        elif self.self_attn.in_proj_bias is None:
            why_not_sparsity_fast_path = "self_attn was passed bias=False"
        elif not self.self_attn._qkv_same_embed_dim:
            why_not_sparsity_fast_path = "self_attn._qkv_same_embed_dim was not True"
        elif not self.activation_relu_or_gelu:
            why_not_sparsity_fast_path = "activation_relu_or_gelu was not True"
        elif not (self.norm1.eps == self.norm2.eps):
            why_not_sparsity_fast_path = "norm1.eps is not equal to norm2.eps"
        elif src.is_nested and (
            src_key_padding_mask is not None or src_mask is not None
        ):
            why_not_sparsity_fast_path = "neither src_key_padding_mask nor src_mask are not supported with NestedTensor input"
        elif self.self_attn.num_heads % 2 == 1:
            why_not_sparsity_fast_path = "num_head is odd"
        elif torch.is_autocast_enabled():
            why_not_sparsity_fast_path = "autocast is enabled"
        elif any(
            len(getattr(m, "_forward_hooks", {}))
            + len(getattr(m, "_forward_pre_hooks", {}))
            for m in self.modules()
        ):
            why_not_sparsity_fast_path = "forward pre-/hooks are attached to the module"
        if not why_not_sparsity_fast_path:
            tensor_args = (
                src,
                self.self_attn.in_proj_weight,
                self.self_attn.in_proj_bias,
                self.self_attn.out_proj.weight,
                self.self_attn.out_proj.bias,
                self.norm1.weight,
                self.norm1.bias,
                self.norm2.weight,
                self.norm2.bias,
                self.linear1.weight,
                self.linear1.bias,
                self.linear2.weight,
                self.linear2.bias,
            )

            # We have to use list comprehensions below because TorchScript does not support
            # generator expressions.
            _supported_device_type = [
                "cpu",
                "cuda",
                torch.utils.backend_registration._privateuse1_backend_name,
            ]
            if torch.overrides.has_torch_function(tensor_args):
                why_not_sparsity_fast_path = "some Tensor argument has_torch_function"
            elif not all(
                (x.device.type in _supported_device_type) for x in tensor_args
            ):
                why_not_sparsity_fast_path = (
                    "some Tensor argument's device is neither one of "
                    f"{_supported_device_type}"
                )
            elif torch.is_grad_enabled() and any(x.requires_grad for x in tensor_args):
                why_not_sparsity_fast_path = (
                    "grad is enabled and at least one of query or the "
                    "input/output projection weights or biases requires_grad"
                )

            if not why_not_sparsity_fast_path:
                merged_mask, mask_type = self.self_attn.merge_masks(
                    src_mask, src_key_padding_mask, src
                )
                return torch._transformer_encoder_layer_fwd(
                    src,
                    self.self_attn.embed_dim,
                    self.self_attn.num_heads,
                    self.self_attn.in_proj_weight,
                    self.self_attn.in_proj_bias,
                    self.self_attn.out_proj.weight,
                    self.self_attn.out_proj.bias,
                    self.activation_relu_or_gelu == 2,
                    self.norm_first,
                    self.norm1.eps,
                    self.norm1.weight,
                    self.norm1.bias,
                    self.norm2.weight,
                    self.norm2.bias,
                    self.linear1.weight,
                    self.linear1.bias,
                    self.linear2.weight,
                    self.linear2.bias,
                    merged_mask,
                    mask_type,
                )

        # see Fig. 1 of https://arxiv.org/pdf/2002.04745v1.pdf
        x = src
        if self.norm_first:
            x = x + self._sa_block(
                self.norm1(x), src_mask, src_key_padding_mask, is_causal=is_causal
            )
            x = x + self._ff_block(self.norm2(x))
        else:
            attn, attn_weights = self._sa_block(x, src_mask, src_key_padding_mask, is_causal=is_causal)
            x = self.norm1(x + attn)
            x = self.norm2(x + self._ff_block(x))
        if src_key_padding_mask.sum() == 0:
            self.attn_weight_lst.append(attn_weights)
        return x

    # self-attention block
    def _sa_block(
        self,
        x: Tensor,
        attn_mask: Optional[Tensor],
        key_padding_mask: Optional[Tensor],
        is_causal: bool = False,
    ) -> Tensor:
        x, attn_weights = self.self_attn(
            x,
            x,
            x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            is_causal=is_causal,
        )
        return self.dropout1(x), attn_weights
