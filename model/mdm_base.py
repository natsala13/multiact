"""
Base classes for the MDM models.

BaseMDM should be the simple copy of the MDM class.
Then all other MDM inherit from it and implement additional functionality.

The goal is to have a simple base class that can be used to train and generate
from the MDM models.

The base class should be able to handle the following:
- Training
- Generation
"""

import abc
from pathlib import Path

import clip
import einops
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor, nn

from data_loaders.tensors import collate
from model.attention_decoder import (
    AttentionStoreTransformerDecoder,
    AttentionStoreTransformerDecoderLayer,
)
from model.BERT.BERT_encoder import BERT
from model.mdm import InputProcess, OutputProcess, PositionalEncoding, TimestepEmbedder
from model.rotation2xyz import Rotation2xyz
from model.text_encoders.models import MaskedTextEncoder
from model.attention_plot_utils import AttentionPlot


CLIP_VERSION = 'ViT-B/32'
NUM_HEADS = 4  # This is not yet a param, thus have to be 4 for backward compatability..


class MdmBase(nn.Module, abc.ABC):
    """
    Base class implementing exact MDM model, with simpler code.
    """

    CLIP_DIM = 512
    T5_SMALL_DIM = 512
    COND_MAK_PROB = 0.1

    def __init__(
        self,
        latent_dim: int = 1024,
        diffusion: nn.Module | None = None,
        data_rep: str = 'rot6d',
        dropout: float = 0.1,
        input_features: int = 263,
        sa_concat_clip: bool = True,
        text_encoder_type: str = 'bert',
        **_,
    ):
        """
        Base class for all MDM models.

        sa_concat_clip: bool - concatenate clip embedding to motion before SA.
        sa_add_time_to_text: bool - To be added - for now set to sa_concat_clip.
        """
        super().__init__()

        self.dataset = 'interhuman'
        self.pose_rep = 'xyz'
        self.data_rep = data_rep
        self.diffusion = diffusion
        self.cond_mask_prob = self.COND_MAK_PROB
        self.sa_concat_clip = sa_concat_clip
        self.sa_add_time_to_text = sa_concat_clip

        self.sequence_pos_encoder = PositionalEncoding(latent_dim, dropout)
        self.embed_timestep = TimestepEmbedder(latent_dim, self.sequence_pos_encoder)

        self.input_features = input_features
        self.input_process = InputProcess(data_rep, input_features, latent_dim)
        self.output_process = OutputProcess(data_rep, input_features, latent_dim, input_features, 1)

        self.text_encoder_type = text_encoder_type.lower()
        self.clip_model = self.embed_text = None
        if sa_concat_clip:
            self.clip_model = self._load_and_freeze_clip(CLIP_VERSION)
            # Clip embedding - keeping the same name for retro compatability...
            self.embed_text_clip = nn.Linear(self.CLIP_DIM, latent_dim)

        self.rot2xyz = Rotation2xyz(device='cpu', dataset='interhuman')

    def parameters_wo_clip(self):
        """All parameters except the clip model."""
        return [p for name, p in self.named_parameters() if not name.startswith('clip_model.')]

    @staticmethod
    def _load_and_freeze_clip(clip_version):
        print('Loading CLIP...')
        clip_model, _ = clip.load(clip_version, device='cpu', jit=False)  # Must set jit=False for training

        # Freeze CLIP weights
        clip_model.eval()
        for p in clip_model.parameters():
            p.requires_grad = False

        return clip_model

    def _mask_cond(self, cond: Tensor, force_mask=False):
        _, bs, _ = cond.shape
        if force_mask:
            return torch.zeros_like(cond)

        # What happens here? does this feature apply??
        if self.training and self.cond_mask_prob > 0.0:
            mask = torch.bernoulli(torch.ones(bs, device=cond.device) * self.cond_mask_prob).view(
                bs, 1
            )  # 1-> use null_cond, 0-> use real cond
            return cond * (1.0 - mask)

        return cond

    def _encode_text_with_clip(self, raw_text) -> Tensor:
        assert self.clip_model, 'Clip model is not loaded.'

        device = next(self.parameters()).device
        max_text_len = 20 if self.dataset in ['humanml', 'kit'] else None  # Specific hardcoding for humanml dataset
        if max_text_len is not None:
            default_context_length = 77
            context_length = max_text_len + 2  # start_token + 20 + end_token
            assert context_length < default_context_length
            # [bs, context_length] # if n_tokens > context_length -> will truncate
            texts = clip.tokenize(raw_text, context_length=context_length, truncate=True).to(device)
            zero_pad = torch.zeros(
                [texts.shape[0], default_context_length - context_length], dtype=texts.dtype, device=texts.device
            )
            texts = torch.cat([texts, zero_pad], dim=1)
        else:
            texts = clip.tokenize(raw_text, truncate=True).to(
                device
            )  # [bs, context_length] # if n_tokens > 77 -> will truncate
        return self.clip_model.encode_text(texts).float().unsqueeze(0)

    def _apply(self, fn, recurse=True):
        """example: model.to(device) - will call _apply on all modules in the model."""
        self.rot2xyz.smpl_model._apply(fn)  # pylint: disable=protected-access
        return super()._apply(fn, recurse)

    def train(self, *args, **kwargs):
        super().train(*args, **kwargs)
        self.rot2xyz.smpl_model.train(*args, **kwargs)

    def _embedd_time_and_text(self, timesteps: Tensor, prompt: str | list[str], uncond: bool = False) -> Tensor:
        """Equivalent to arch cls_tcond_* meaning as SA condition we take both time and Clip(text)"""

        time_embedding = self.embed_timestep(timesteps)  # [1, bs, d]

        assert (
            self.embed_text and self.clip_model
        ), 'Clip model is called but embed_text is not defined. - Should not happen!'
        clip_encoding = self._encode_text_with_clip(prompt)
        text_embedding = self.embed_text(self._mask_cond(clip_encoding, force_mask=uncond))

        embedding = time_embedding + text_embedding

        return embedding

    def _create_sequence_from_motion(
        self, x: Tensor, timesteps, prompt: str | list[str], uncond: bool = False
    ) -> Tensor:
        x = self.input_process(x)

        if self.sa_concat_clip:
            # adding the timestep embed
            embeddings = self._embedd_time_and_text(timesteps, prompt, uncond)
            x = torch.cat((embeddings, x), dim=0)  # [seqlen+1, bs, d]

        x_pe = self.sequence_pos_encoder(x)

        return x_pe

    def _create_mask(self, batch: int, device: torch.device, mask: Tensor | None, step: bool = True) -> Tensor | None:
        if mask is None:
            return None

        mask = torch.logical_not(mask.squeeze(1).squeeze(1)).to(device)

        if step:
            step_mask = torch.zeros((batch, 1), dtype=torch.bool, device=device)
            mask = torch.cat([step_mask, mask], dim=1)  # b x seqlen + 1

        return mask

    @staticmethod
    def _save_attention_matrices(attention, timestemp: int):
        if timestemp % 10 != 0:
            return

        print(f'Saving Attention figure at timestep {timestemp}')
        for i, att in enumerate(attention):
            # np.save(f'attention/attention_t{timestemp}_l{i}.npy', att[0].detach().cpu().numpy())
            plt.imshow(att[0].detach().cpu().numpy())
            plt.savefig(f'attention/attention_t{timestemp}_l{i}.png')

    def _create_args_for_generation(self, batch: dict) -> tuple[int, int, dict]:
        batch_size = len(batch['text'])
        n_frames = batch['motion_lens'][0]

        collate_args = [
            {'inp': torch.zeros(n_frames), 'text': batch['text'][0], 'tokens': None, 'lengths': n_frames}
        ] * batch_size
        _, model_kwargs = collate(collate_args)
        device = next(self.parameters()).device
        model_kwargs['y'] = {
            key: val.to(device) if torch.is_tensor(val) else val for key, val in model_kwargs['y'].items()
        }

        return batch_size, n_frames, model_kwargs

    def forward_test(self, batch: dict, **_) -> Tensor:
        """I'm not sure when is this function needed.. some MDM residue..."""
        assert self.diffusion is not None
        batch_size, n_frames, model_kwargs = self._create_args_for_generation(batch)

        sample = self.diffusion.p_sample_loop(
            self,
            (batch_size, self.input_features, 1, n_frames),
            clip_denoised=False,
            model_kwargs=model_kwargs,
            skip_timesteps=0,  # 0 is the default value - i.e. don't skip any step
            init_image=None,
            progress=False,
            dump_steps=None,
            noise=None,
            const_noise=False,
        )
        return sample.permute(0, 3, 1, 2)


class MdmEncoderBase(MdmBase):
    """MDM model using Transformer Encoder."""

    def __init__(
        self,
        latent_dim=1024,
        diffusion=None,
        ff_size=2048,
        data_rep='rot6d',
        dropout=0.1,
        input_features=263,
        num_layers=8,
        num_heads=NUM_HEADS,
        **kwargs,
    ):
        super().__init__(
            latent_dim=latent_dim,
            diffusion=diffusion,
            data_rep=data_rep,
            dropout=dropout,
            input_features=input_features,
            **kwargs,
        )

        self.data_rep = data_rep
        self.njoints = input_features
        self.nfeats = 1
        self.input_features = input_features

        transformer_encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim, nhead=num_heads, dim_feedforward=ff_size, dropout=dropout, activation='gelu'
        )

        self.transformer_encoder = nn.TransformerEncoder(transformer_encoder_layer, num_layers=num_layers)


class MdmDecoderBase(MdmBase):
    """MDM model generating only one character"""

    BERT_LATENT_DIM = 768
    BERT_MODEL = Path('distilbert/distilbert-base-uncased')

    def __init__(
        self,
        latent_dim=1024,
        diffusion=None,
        ff_size=2048,
        data_rep='rot6d',
        dropout=0.1,
        input_features=263,
        num_heads=NUM_HEADS,
        num_layers=8,
        ca_add_time_to_text: bool = False,
        remove_bert_cls: bool = False,
        remove_sep_t5=False,
        text_encoder_type: str = 'bert',
        **kwargs,
    ):
        super().__init__(
            latent_dim=latent_dim,
            diffusion=diffusion,
            data_rep=data_rep,
            dropout=dropout,
            input_features=input_features,
            text_encoder_type=text_encoder_type,
            **kwargs,
        )

        self.data_rep = data_rep
        self.njoints = input_features
        self.nfeats = 1
        self.input_features = input_features
        self.ca_add_time_to_text = ca_add_time_to_text
        self.num_layers = num_layers

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=latent_dim, nhead=num_heads, dim_feedforward=ff_size, dropout=dropout, activation='gelu'
        )

        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.remove_cls = remove_bert_cls

        print(f'Loading Text model {text_encoder_type.upper()}...')
        # self.bert_model = BERT(self.BERT_MODEL)
        # self.embed_text_bert = nn.Linear(self.BERT_LATENT_DIM, latent_dim)

        if text_encoder_type == 'bert':
            self.text_model = BERT(self.BERT_MODEL, remove_bert_cls=remove_bert_cls)
            self.embed_text = nn.Linear(self.BERT_LATENT_DIM, latent_dim)
        elif text_encoder_type.startswith('t5'):
            self.text_model = MaskedTextEncoder(text_encoder_type, latent_dim=latent_dim, remove_sep_t5=remove_sep_t5)
            self.embed_text = nn.Linear(latent_dim, latent_dim)
        print(f'Text encoder size: {sum(p.numel() for p in self.text_model.parameters())}')

    def _cross_text_embedding(
        self, prompt: str | list[str], timesteps: Tensor, add_time: bool, uncond: bool = False
    ) -> tuple[Tensor, Tensor]:
        """Encode text using text model, equivalent to *_cross_cond - meaning only text is passing in CA."""
        encoding, text_mask = self.text_model(prompt)
        embedding = self.embed_text(self._mask_cond(encoding))
        embedding = einops.rearrange(embedding, 'batch text latent -> text batch latent')

        text_mask = ~text_mask
        # mask: True means no token there, we invert since the meaning of mask for transformer is inverted
        # https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html

        if add_time:
            time_embedding = self.embed_timestep(timesteps)  # [1, bs, d]
            embedding += time_embedding

        if self.remove_cls and not uncond:
            embedding = embedding[1:-1]
            text_mask = text_mask[:, 1:-1]

        return embedding, text_mask


class MdmAttentionStorDecoderBase(MdmDecoderBase):
    """MDM model using my own attention function getting attention matrices out during inference."""

    def __init__(
        self,
        latent_dim=1024,
        ff_size=2048,
        dropout=0.1,
        num_layers=8,
        **kwargs,
    ):
        super().__init__(latent_dim=latent_dim, dropout=dropout, ff_size=ff_size, num_layers=num_layers, **kwargs)
        decoder_layer = AttentionStoreTransformerDecoderLayer(
            d_model=latent_dim, nhead=NUM_HEADS, dim_feedforward=ff_size, dropout=dropout, activation='gelu'
        )

        self.transformer_decoder = AttentionStoreTransformerDecoder(decoder_layer, num_layers=num_layers)
        self._stored_heights = []
        self._timesteps = []
        self._conditions = []
        self.step_outputs = {}
        self.attentions_avg = None

        self.attention_plot = AttentionPlot(self.text_model, num_layers=num_layers, remove_cls=self.remove_cls)

    def _get_text_model_tokens(self, prompt: str) -> list[str]:
        """Make sure the prompt indexes in str space points to actual BERT embedding tokens"""
        tokens = self.text_model.tokenizer(prompt)
        labels = self.text_model.tokenizer.convert_ids_to_tokens(tokens['input_ids'])

        return labels
