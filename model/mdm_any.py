"""
Additional more complex MDM models.

Every model here is an implementation of some MDM base model, adding extra features on top of it.
"""

import os
import clip
from pathlib import Path

import einops
import matplotlib.pyplot as plt
import numpy as np
import torch
from einops import rearrange
from sklearn.decomposition import PCA
from torch import Tensor, nn

from data_loaders.normalizers import HumanMlNormalizer
from model.attention_decoder import (
    NestedAttentionTransformerDecoder,
    NestedAttentionTransformerDecoderLayer,
)
from model.mdm_base import MdmBase, MdmEncoderBase, MdmDecoderBase, MdmAttentionStorDecoderBase
from model.BERT.BERT_encoder import BERT
from model.text_encoders.models import MaskedTextEncoder
from .transformer_attention import TransformerEncoderLayerWithAttn
from model.attend_excite_utils import attend_and_excite_optimize
from utils.plot_utils import denormalize_motion
from model.attention_plot_utils import AttentionPlot

NUM_HEADS = 4  # This is not yet a param, thus have to be 4 for backward compatability..

HEIGHT_RAW_INDEX = 3
ROOT_SKELETON_INDEX = 0
HANDS_SKELTON_INDEX = (20, 21)
FEET_SKELTON_INDEX = (10, 11)


class MdmEncoder(MdmEncoderBase):
    """MDM model generating only one character"""

    def forward(self, x: Tensor, timesteps, prompt: str, mask: Tensor | None, uncond: bool = False, **_):
        """
        x: [batch_size, njoints, nfeats, max_frames], denoted x_t in the paper
        timesteps: [batch_size] (int)
        """
        xseq1 = self._create_sequence_from_motion(x, timesteps, prompt, uncond)

        frame_mask = self._create_mask(x.shape[0], x.device, mask)

        output = self.transformer_encoder(xseq1, src_key_padding_mask=frame_mask)  # [seqlen, bs, d]

        return self.output_process(output[1:])

def get_size_mb(obj, seen=None):
    """Recursively compute size of all tensors inside an object."""
    if seen is None:
        seen = set()

    # Avoid infinite loops on shared refs
    if id(obj) in seen:
        return 0
    seen.add(id(obj))

    # Case 1: It's a tensor
    if torch.is_tensor(obj):
        return obj.nelement() * obj.element_size() / 1024**2

    # Case 2: It's a module (torch.nn.Module)
    if isinstance(obj, torch.nn.Module):
        total = 0
        for name, param in obj.named_parameters(recurse=False):
            total += get_size_mb(param, seen)
            if param.grad is not None:
                total += get_size_mb(param.grad, seen)
        for name, buf in obj.named_buffers(recurse=False):
            total += get_size_mb(buf, seen)
        # recurse into submodules
        for child in obj.children():
            total += get_size_mb(child, seen)
        return total

    # Case 3: It's a container (list, tuple, dict, etc.)
    if isinstance(obj, dict):
        return sum(get_size_mb(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple, set)):
        return sum(get_size_mb(v, seen) for v in obj)

    return 0

class MdmDecoder(MdmDecoderBase):
    """MDM model generating only one character"""

    def forward(
        self,
        x: Tensor,
        timesteps,
        prompt: str | list[str],
        mask: Tensor | None,
        uncond: bool = False,
        **_,
    ):
        """
        x: [batch_size, njoints, nfeats, max_frames], denoted x_t in the paper
        timesteps: [batch_size] (int)
        """
        xseq = self._create_sequence_from_motion(x, timesteps, prompt, uncond)

        batch_size = x.shape[0]
        prompt = prompt if not uncond else [''] * batch_size

        text_embedding, text_mask = self._cross_text_embedding(prompt, timesteps, self.ca_add_time_to_text, uncond)
        frames_mask = self._create_mask(x.shape[0], x.device, mask, self.sa_concat_clip)

        output = self.transformer_decoder(
            tgt=xseq,
            memory=text_embedding,
            memory_key_padding_mask=text_mask,
            tgt_key_padding_mask=frames_mask,
        )

        if self.sa_concat_clip:
            output = output[1:]

        return self.output_process(output)


class MdmAttentionStorDecoder(MdmAttentionStorDecoderBase):
    """MDM model using my own attention function getting attention matrices out during inference."""

    def _manipulate_attention(self, frames: int, prompt: str) -> Tensor:
        """Create an attention mask preventing certain actions at certain times."""
        mask = torch.zeros(frames, len(prompt.split(' ')) + 2, dtype=bool)
        mask[:60, 4] = 1
        mask[100:, 10] = 1

        return mask.cuda()

    def _store_attention_matrices(
        self, attention: list[Tensor], diffusion_step: int, prompt: str, name: str = 'attention'
    ):
        store_path = Path('attention')
        # labels = prompt.split(' ')
        labels = self._get_text_model_tokens(prompt)

        if not self.remove_cls and 'nested' not in name:
            attention = [att[0, :, 1:-1] for att in attention]  # remove the first and last token (CLS and EOS)
        else:
            attention = [att[0] for att in attention]
            labels = ['cls'] + labels + ['eos']

        # if not attention[0].shape[-1] == len(labels):
        #     return
        assert attention[0].shape[-1] == len(
            labels
        ), 'Something is weird, probably a typo in your prompt.. remove this assert and labels wont be correct'

        # plt figure with 12 images
        _, axes = plt.subplots(2, 6, figsize=(12, 8))  # 4 rows, 3 columns

        for i, att in enumerate(attention):
            # duplicate any dimension 10 times
            extended_attention = einops.repeat(att.detach().cpu().numpy(), 'time tokens -> time (tokens c)', c=10)
            ax = axes[int(i / 6), i % 6]

            ax.imshow(extended_attention)
            # ax.xticks(range(0, 10 * len(labels), 10), labels, rotation=45)
            # Set custom x labels every 10 ticks
            ax.set_xticks(np.arange(0, 10 * len(labels), 10))  # Tick positions
            ax.set_xticklabels(labels, rotation=45)  # Tick labels

            ax.set_yticks(range(0, 121, 20))  # Tick positions
            ax.set_yticklabels(np.arange(7))  # Tick labels

            # ax.yticks(range(0, 121, 20), np.arange(7))
            ax.legend()

        plt.savefig(store_path / f'{name}_t{diffusion_step}.png')

    def _save_average_attention(self, attention: list[Tensor]):
        if self.attentions_avg is None:
            self.attentions_avg = [torch.zeros_like(att) for att in attention]

        for i, att in enumerate(attention):
            self.attentions_avg[i] += att[0]


    def _attend_and_excite(
        self,
        x: Tensor,
        prompt: str,
        **ae_kwargs,
    ) -> Tensor:
        # assert isinstance(prompt, str), 'Prompt must be a string for applying attention optimization.'

        tokens = self._get_text_model_tokens(prompt[0])

        return attend_and_excite_optimize(
            x,
            self.transformer_decoder,
            tokens,
            remove_cls=self.remove_cls,
            **ae_kwargs,
        )


    def forward(
        self,
        x: Tensor,
        timesteps,
        prompt: str | list[str],
        mask: Tensor | None,
        uncond: bool = False,
        attend_excite_token: str = '',
        plot_signal: str = '',
        ae_layer: int = 4,
        ae_steps: int = 3,
        ae_step_size: float = 0.005,
        apply_ae_steps: int = 47,
        ae_loss_method: str = 'single',
        second_token: str = '',
        middle_frames: int = 0,
        **_,
    ):
        """
        x: [batch_size, njoints, nfeats, max_frames], denoted x_t in the paper
        timesteps: [batch_size] (int)
        """
        xseq = self._create_sequence_from_motion(x, timesteps, prompt, uncond)

        if uncond:
            prompt = [''] * len(prompt) if isinstance(prompt, list) else ''

        bert_embedding, _ = self._cross_text_embedding(prompt, timesteps, self.ca_add_time_to_text, uncond)
        frames_mask = self._create_mask(x.shape[0], x.device, mask, self.sa_concat_clip)

        debug_memory = None
        debug = -1

        if attend_excite_token != '':
            assert 0 <= ae_layer <= self.num_layers, f'AE layer must be between 0 and {self.num_layers}'
            if not uncond and timesteps[0] > apply_ae_steps:
                xseq = self._attend_and_excite(
                    xseq,
                    prompt,
                    token=attend_excite_token,
                    bert_embedding=bert_embedding,
                    frames_mask=frames_mask,
                    step_size=ae_step_size,
                    ae_layer=ae_layer,
                    ae_steps=ae_steps,
                    ae_loss_method=ae_loss_method,
                    second_token=second_token,
                    middle_frames=middle_frames,
                )
    
        output, attention, middle_outputs = self.transformer_decoder(
            tgt=xseq,
            memory=bert_embedding,
            memory_key_padding_mask=None,
            tgt_key_padding_mask=frames_mask,
            debug=debug if not uncond else -1,
            debug_condition=debug_memory,
            average_attn_weights=True,
        )

        if self.sa_concat_clip:
            output = output[1:]

        res = self.output_process(output)

        if plot_signal != '' and not uncond and (timesteps[0] > 45 or timesteps[0] == 0):
            layer_index = int(plot_signal) if plot_signal.isdigit() else -1
            token_plot = plot_signal if layer_index == -1 else ''

            self.attention_plot._plot_signal_with_attention(
                res.detach(),
                attention.detach().cpu(),
                timestep=timesteps[0],
                signal_names=('hands',),
                prompt=prompt,
                token=token_plot,
                layer_index=layer_index,
                selected_layers=(3, 4, 5),
            )

        return res


class NestedAttentionMdm(MdmAttentionStorDecoderBase):
    """MDM model generating only one character"""

    def __init__(self, latent_dim=1024, ff_size=2048, dropout=0.1, num_layers=8, **kwargs):
        super().__init__(latent_dim=latent_dim, dropout=dropout, ff_size=ff_size, num_layers=num_layers, **kwargs)
        self.attentions_avg = None
        self.nested_avg = None

        decoder_layer = NestedAttentionTransformerDecoderLayer(
            d_model=latent_dim, nhead=NUM_HEADS, dim_feedforward=ff_size, dropout=dropout, activation='gelu'
        )

        self.transformer_decoder = NestedAttentionTransformerDecoder(decoder_layer, num_layers=num_layers)

    def _assert_indexes_correct(self, nested_indexes: list[int], prompt: str):
        """Make sure the prompt indexes in str space points to actual BERT embedding tokens"""
        ids = self._get_text_model_tokens(prompt)
        assert all(prompt.split(' ')[i] == ids[i] for i in nested_indexes), 'Prompt indexes do not match BERT tokens'

    def forward(
        self,
        x: Tensor,
        timesteps,
        prompt: str | list[str],
        mask: Tensor | None,
        uncond: bool = False,
        nested_prompts: tuple[str] = (),
        nested_indexes: tuple[int] = (),
        nested_scales: tuple[float] = (),
        store_attention: bool = False,
        **_,
    ):
        """
        x: [batch_size, njoints, nfeats, max_frames], denoted x_t in the paper
        timesteps: [batch_size] (int)
        """
        assert (
            isinstance(prompt, str) or len(nested_scales) == 0 or all(s == -1 for s in nested_scales)
        ), 'Nested attention is not implemented for batch dimension yet.'
        # self._assert_indexes_correct(nested_indexes, prompt)

        xseq = self._create_sequence_from_motion(x, timesteps, prompt, uncond)
        if uncond:  #  or all(s == -1 for s in nested_scales):
            prompt = ''
            nested_prompts, nested_indexes, nested_scales = (), (), ()

        bert_embedding, text_mask = self._cross_bert_embedding(prompt, timesteps, self.ca_add_time_to_text, uncond)
        frames_mask = self._create_mask(x.shape[0], x.device, mask, self.sa_concat_clip)

        nested_prompts = tuple(p for s, p in zip(nested_scales, nested_prompts) if s != -1)
        nested_embeddings = tuple(
            self._cross_bert_embedding(p, timesteps, self.ca_add_time_to_text)[0][1:-1] for p in nested_prompts
        )

        nested_scales = tuple(s for s in nested_scales if s != -1)
        nested_indexes = tuple(
            index if self.remove_cls else index + 1 for s, index in zip(nested_scales, nested_indexes) if s != -1
        )

        memory_mask = None
        # memory_mask = self._manipulate_attention(x.shape[-1], prompt) if not uncond else None

        output, attention = self.transformer_decoder(
            tgt=xseq,
            memory=bert_embedding,
            memory_key_padding_mask=text_mask,
            memory_mask=memory_mask,
            tgt_key_padding_mask=frames_mask,
            nested_prompt=nested_embeddings,
            nested_index=nested_indexes,
            nested_scale=nested_scales,
        )

        if store_attention and timesteps[0] % 10 == 0 and not uncond:
            assert isinstance(prompt, str), 'Storing attention with batch dimension is not implemented yet...'
            nested = len(nested_prompts) > 0
            or_att = [att[0] if nested else att for att in attention]
            # self._store_attention_matrices(or_att, timesteps[0], prompt)

            self._save_average_attention(or_att)

            if nested:
                nested_attention = [att[1] for att in attention]
                if self.nested_avg is None:
                    self.nested_avg = [torch.zeros_like(att) for att in nested_attention]

                for i, att in enumerate(nested_attention):
                    self.nested_avg[i] += att

            if timesteps[0] == 0:
                self._store_attention_matrices(self.attentions_avg, timesteps[0], prompt, name='average')
                self._store_attention_matrices(self.nested_avg, timesteps[0], nested_prompts[0], name='avg_nested')

        if self.sa_concat_clip:
            output = output[1:]

        return self.output_process(output)


# class MdmEncoder(MdmBase):
#     def __init__(self,
#                  latent_dim=1024,
#                  diffusion=None,
#                  ff_size=2048,
#                  data_rep='rot6d',
#                  dropout=0.1,
#                  input_features=263,
#                  num_layers=8,
#                  cls_only: bool=False,
#                  text_model: str='distilbert',
#                  attn_weights: bool=False,
#                  text_first=False,
#                  **kwargs):
#         """Implementing Hybrid Attention MDM"""
#         super().__init__(latent_dim=latent_dim, diffusion=diffusion,data_rep=data_rep,
#                         dropout=dropout, input_features=input_features, **kwargs)

#         self.data_rep = data_rep
#         self.njoints = input_features
#         self.nfeats = 1
#         self.input_features = input_features

#         self.ret_attn_weights = attn_weights
#         trans_encoder_layer_cls = TransformerEncoderLayerWithAttn if self.ret_attn_weights else nn.TransformerEncoderLayer

#         encoder_layer = trans_encoder_layer_cls(
#             d_model=latent_dim,
#             nhead=NUM_HEADS,
#             dim_feedforward=ff_size,
#             dropout=dropout,
#             activation='gelu'
#         )

#         self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
#         self.text_model = MaskedTextEncoder(text_model, latent_dim=latent_dim, cls_only=cls_only)
#         self.text_first = text_first

#     def forward(self,
#                 x: Tensor,
#                 timesteps,
#                 prompt: str,
#                 mask: Tensor | None,
#                 uncond: bool = False,
#                 **_):
#         """
#         x: [batch_size, njoints, nfeats, max_frames], denoted x_t in the paper
#         timesteps: [batch_size] (int)
#         """
#         _, _, _, frames = x.shape
#         xseq1, text_mask = self._create_sequence_from_motion(x, timesteps, prompt, uncond)
#         text_mask = text_mask.permute(1, 2, 0)[..., None, :] # adjust mask shape to [bs, 1, 1, seqlen]
#         if mask is None:
#             mask = torch.ones(text_mask.shape[:-1]+(frames,), dtype=torch.bool, device=x.device)

#         mask_ = [text_mask, mask.to(text_mask)] if self.text_first else [mask.to(text_mask), text_mask]        
#         mask = torch.cat(mask_, -1)
#         frame_mask = self._create_mask(x.shape[0], x.device, mask, step=False)

#         output = self.transformer_encoder(xseq1, src_key_padding_mask=frame_mask)  # [seqlen, bs, d]

#         if self.ret_attn_weights and not uncond:
#             for i, layer in enumerate(self.transformer_encoder.layers):
#                 attn_weights = layer.attn_weight_lst[-1]
#                 print(i, len(layer.attn_weight_lst))
#                 os.makedirs(f'attention_weights/{prompt}', exist_ok=True)
#                 np.save(f'attention_weights/{prompt}/t{timesteps[0]}_l{i}.npy', attn_weights.detach().cpu().numpy())

#         return self.output_process(output[-frames:]) if self.text_first else self.output_process(output[:frames])

#     def _create_sequence_from_motion(
#         self,
#         x: Tensor,
#         timesteps,
#         prompt: str | list[str],
#         uncond: bool = False,
#     ) -> Tensor:
#         x = self.input_process(x)

#         text_embeds, text_mask = self._embedd_time_and_text(timesteps, prompt, uncond)
#         x = torch.cat((text_embeds, x), dim=0) if self.text_first else torch.cat((x, text_embeds), dim=0)

#         x_pe = self.sequence_pos_encoder(x)

#         return x_pe, text_mask

#     def _embedd_time_and_text(self, timesteps: Tensor, prompt: str | list[str], uncond: bool = False) -> Tensor:
#         time_embedding = self.embed_timestep(timesteps)  # [1, bs, d]
#         text_embeds, attn_mask = self.text_model(prompt)
#         text_embeds = text_embeds.permute(1, 0, 2)  # [bs, seqlen, d] -> [seqlen, bs, d]
#         attn_mask = attn_mask.permute(1, 0, 2)      # [bs, seqlen, d] -> [seqlen, bs, d]

#         cond_mask = self._get_mask_cond(text_embeds, force_mask=uncond)
#         cond_mask = cond_mask * attn_mask

#         embedding = time_embedding + text_embeds
#         return embedding, cond_mask

#     def _get_mask_cond(self, cond: Tensor, force_mask=False):
#         _, bs, _ = cond.shape
#         if self.training and self.cond_mask_prob > 0 and not force_mask:
#             mask = torch.bernoulli(torch.ones(bs, device=cond.device) * self.cond_mask_prob).view(1, bs, 1)
#             mask = 1. - mask
#         elif force_mask:
#             mask = torch.zeros(1, bs, 1, device=cond.device)
#         else:
#             mask = torch.ones(1, bs, 1, device=cond.device)
#         return mask # [1, bs, 1]


class MdmFluxEncoder(MdmEncoderBase):
    """MDM Encoder using Bert and Flux attention."""

    BERT_LATENT_DIM = 768
    BERT_MODEL = Path('distilbert/distilbert-base-uncased')

    def __init__(
        self,
        latent_dim: int = 1024,
        sa_concat_clip: bool = False,
        remove_bert_cls: bool = False,
        **kwargs,
    ):
        assert not sa_concat_clip, 'MdmFluxEncoder does not support sa_concat_clip'
        super().__init__(latent_dim=latent_dim, sa_concat_clip=sa_concat_clip, **kwargs)

        print('Loading BERT...')
        self.remove_cls = remove_bert_cls
        self.bert_model = BERT(self.BERT_MODEL)
        self.embed_text_bert = nn.Linear(self.BERT_LATENT_DIM, latent_dim)

    def _cross_bert_embedding(
        self, prompt: str | list[str], timesteps: Tensor, add_time: bool, uncond: bool = False
    ) -> tuple[Tensor, Tensor]:
        """Encode text using Bert model, equivalent to *_cross_cond - meaning only Bert is passing in CA."""
        bert_encoding, text_mask = self.bert_model(prompt)
        bert_embedding = self.embed_text_bert(self._mask_cond(bert_encoding))
        bert_embedding = einops.rearrange(bert_embedding, 'batch text latent -> text batch latent')

        text_mask = ~text_mask
        # mask: True means no token there, we invert since the meaning of mask for transformer is inverted
        # https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html

        if add_time:
            time_embedding = self.embed_timestep(timesteps)  # [1, bs, d]
            bert_embedding += time_embedding

        if self.remove_cls and not uncond:
            bert_embedding = bert_embedding[1:-1]
            text_mask = text_mask[:, 1:-1]

        return bert_embedding, text_mask

    def _create_flux_mask(self, mask: Tensor | None, bert_mask: Tensor) -> Tensor | None:
        if mask is None:
            return None

        mask = einops.rearrange(mask, 'batch 1 1 frames-> batch frames')
        res_mask = torch.cat([mask, bert_mask], dim=1)
        # if step:
        #     step_mask = torch.zeros((batch, 1), dtype=torch.bool, device=mask.device)
        #     mask = torch.cat([step_mask, mask], dim=1)  # b x seqlen + 1

        return res_mask

    def forward(self, x: Tensor, timesteps, prompt: str, mask: Tensor | None, uncond: bool = False, **_):
        """
        x: [batch_size, njoints, nfeats, max_frames], denoted x_t in the paper
        timesteps: [batch_size] (int)
        """
        xseq = self._create_sequence_from_motion(x, timesteps, '', uncond)
        num_frames, batch_size, _ = xseq.shape

        batch_size = x.shape[0]
        prompt = prompt if not uncond else [''] * batch_size

        bert_embedding, bert_mask = self._cross_bert_embedding(prompt, timesteps, False, uncond)
        frames_mask = self._create_flux_mask(mask, bert_mask)
        xseq2 = torch.cat([xseq, bert_embedding])

        output = self.transformer_encoder(
            xseq2,
            src_key_padding_mask=frames_mask,
        )

        output = output[:num_frames]

        return self.output_process(output)
