import re

import torch
from torch import Tensor
import numpy as np

from model.mdm import MDM
from model.mdm_base import MdmBase
from model.mdm_any import (
    MdmEncoder,
    MdmDecoder,
    MdmEncoder,
    MdmAttentionStorDecoder,
    NestedAttentionMdm,
    MdmFluxEncoder,
)
from diffusion import gaussian_diffusion as gd
from diffusion.respace import SpacedDiffusion, space_timesteps
from utils.parser_util import get_cond_mode


def _retroactive_adapt_params(state_dict: dict[str, Tensor], model: MdmBase) -> dict[str, Tensor]:
    """Retroactively change the keys of a state dict to match the current model's parameters."""
    # if not any('embed_text.' in key for key in state_dict):
    #     # This is a new version's model which does not needs any fix.
    #     return state_dict
    
    if model.text_encoder_type.startswith('t5'):
        return state_dict
    if 'embed_text.weight' in state_dict and state_dict['embed_text.weight'].shape[-1] == MdmBase.CLIP_DIM:
        # In old Encoder models, only one embedding layer existing called embed_text which referes to Clip embedding.
        state_dict = {re.sub(r'embed_text\.', 'embed_text_clip.', key): value for key, value in state_dict.items()}
    # else:
    #     # In old Decoder models, embed_text refers to Bert embedding.
    #     state_dict = {re.sub(r'embed_text\.', 'embed_text_bert.', key): value for key, value in state_dict.items()}

    state_dict = {re.sub(r'embed_text_bert\.', 'embed_text.', key): value for key, value in state_dict.items()}
    state_dict = {re.sub(r'bert_model\.', 'text_model.', key): value for key, value in state_dict.items()}

    state_dict = {re.sub(r'seqTransEncoder\.', 'transformer_encoder.', key): value for key, value in state_dict.items()}
    state_dict = {re.sub(r'seqTransDecoder\.', 'transformer_decoder.', key): value for key, value in state_dict.items()}

    return state_dict

def load_model_wo_clip(model, state_dict):
    # assert ((state_dict['sequence_pos_encoder.pe'][:model.sequence_pos_encoder.pe.shape[0]] - model.sequence_pos_encoder.pe) ** 2).sum() < 1e-4  # TEST
    # assert (state_dict['embed_timestep.sequence_pos_encoder.pe'][:model.embed_timestep.sequence_pos_encoder.pe.shape[0]] == model.embed_timestep.sequence_pos_encoder.pe).all()  # TEST
    del state_dict['sequence_pos_encoder.pe']  # no need to load it (fixed), and causes size mismatch for older models
    del state_dict['embed_timestep.sequence_pos_encoder.pe']  # no need to load it (fixed), and causes size mismatch for older models

    state_dict = _retroactive_adapt_params(state_dict, model)

    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    assert len(unexpected_keys) == 0
    # assert all([k.startswith('clip_model.') or 'sequence_pos_encoder' in k for k in missing_keys])


def create_model_from_args(args, data):
    return create_model(
        args.arch,
        args.latent_dim,
        args.ff_size,
        args.layers,
        args.emb_trans_dec,
        input_features=args.input_features,
        second_attention=args.second_attention,
        zero_projection=not args.rand_init_sa2,
        norm_twice=args.norm_twice,
        remove_bert_cls=args.remove_bert_cls,
        text_encoder_type=args.text_encoder_type,
        dataset_name=args.dataset,
    )

def create_model(
        arch: str,
        latent_dim: int,
        ff_size: int,
        num_layers: int,
        emb_trans_dec: str,
        text_encoder_type: str,
        attn_weights: bool = False,
        text_first: bool = False,
        input_features: int = 263,
        dataset_name: str = 'humanml',
        **kwargs
    ):
    model_args = {'diffusion': None,  # Used only for `forward_test` to be removed.
                   'latent_dim': latent_dim,
                   'ff_size': ff_size,
                   'num_layers':num_layers}
    
    sa_concat_clip = emb_trans_dec and 'cls_tcond' in emb_trans_dec
    ca_add_time_to_text = not emb_trans_dec or 'cross_tcond' in emb_trans_dec
    if arch == 'trans_enc':
        assert text_encoder_type == 'clip', f'text encoder for {arch} only supports clip for now..'
        model = MdmEncoder(input_features=263, data_rep='hml_vec', **model_args)
    elif arch == 'trans_enc_v2':
        model = MdmEncoder(
            input_features=263,
            data_rep='hml_vec', 
            sa_concat_clip=sa_concat_clip,
            ca_add_time_to_text=ca_add_time_to_text,
            text_model=text_encoder_type,
            attn_weights=attn_weights,
            text_first=text_first,
            **model_args,
            **kwargs,
        )
    elif arch == 'trans_dec':
        assert text_encoder_type in ['bert', 't5-base', 't5-small', 't5-efficient-tiny', 't5-efficient-mini'], f'text encoder for {arch} only supports bert for now..'
        model = MdmDecoder(
            input_features=input_features,
            data_rep='hml_vec' if dataset_name == 'humanml' else dataset_name,
            sa_concat_clip=sa_concat_clip,
            ca_add_time_to_text=ca_add_time_to_text,
            text_encoder_type=text_encoder_type,
            **model_args,
            **kwargs,
        )
    elif arch == 'store_attention':
        model = MdmAttentionStorDecoder(
            input_features=263,
            data_rep='hml_vec',
            sa_concat_clip=sa_concat_clip,
            ca_add_time_to_text=ca_add_time_to_text,
            text_encoder_type=text_encoder_type,
            **model_args,
            **kwargs,
        )
    elif arch == 'nested':
        model = NestedAttentionMdm(
            input_features=263,
            data_rep='hml_vec', 
            sa_concat_clip=sa_concat_clip,
            ca_add_time_to_text=ca_add_time_to_text,
            # remove_cls=args.remove_bert_cls,
            **model_args,
            **kwargs,
        )
    elif arch == 'flux':
        model = MdmFluxEncoder(
            input_features=263,
            data_rep='hml_vec',
            **model_args,
            **kwargs,
        )
    else:
        raise NotImplementedError(f'Unknown model architecture: {arch}')

    return model


def get_model_args(args, data):

    # default args
    clip_version = 'ViT-B/32'
    action_emb = 'tensor'
    cond_mode = get_cond_mode(args)
    if data and hasattr(data.dataset, 'num_actions'):
        num_actions = data.dataset.num_actions
    else:
        num_actions = 1

    # SMPL defaults
    data_rep = 'rot6d'
    njoints = 25
    nfeats = 6

    if args.dataset == 'humanml':
        data_rep = 'hml_vec'
        njoints = 263
        nfeats = 1
    elif args.dataset == 'kit':
        data_rep = 'hml_vec'
        njoints = 251
        nfeats = 1
    return {'modeltype': '', 'njoints': njoints, 'nfeats': nfeats, 'num_actions': num_actions,
            'translation': True, 'pose_rep': 'rot6d', 'glob': True, 'glob_rot': True,
            'latent_dim': args.latent_dim, 'ff_size': args.ff_size, 'num_layers': args.layers, 'num_heads': 4,
            'dropout': 0.1, 'activation': "gelu", 'data_rep': data_rep, 'cond_mode': cond_mode,
            'cond_mask_prob': args.cond_mask_prob, 'action_emb': action_emb, 'arch': args.arch,
            'emb_trans_dec': args.emb_trans_dec, 'clip_version': clip_version, 'dataset': args.dataset,
            'emb_before_mask': args.emb_before_mask, 'text_encoder_type': args.text_encoder_type,
            'pos_embed_max_len': args.pos_embed_max_len, 'mask_frames': args.mask_frames,'window_size': args.window_size}


def create_gaussian_diffusion_with_args(args):
    return create_gaussian_diffusion(
        args.diffusion_steps,
        args.noise_schedule,
        args.sigma_small,
        args.lambda_vel,
        args.lambda_rcxyz,
        args.lambda_fc
    )


def create_gaussian_diffusion(
        diffusion_steps: int,
        noise_schedule: str = 'cosine',
        sigma_small: bool = True,
        lambda_vel: float = 0.0,
        lambda_rcxyz: float = 0.0,
        lambda_fc: float = 0.0,
        ):
    # default params
    predict_xstart = True  # we always predict x_start (a.k.a. x0), that's our deal!
    scale_beta = 1.  # no scaling
    timestep_respacing = ''  # can be used for ddim sampling, we don't use it.
    learn_sigma = False
    rescale_timesteps = False

    betas = gd.get_named_beta_schedule(noise_schedule, diffusion_steps, scale_beta)
    loss_type = gd.LossType.MSE

    if not timestep_respacing:
        timestep_respacing = [diffusion_steps]

    return SpacedDiffusion(
        use_timesteps=space_timesteps(diffusion_steps, timestep_respacing),
        betas=betas,
        model_mean_type=(
            gd.ModelMeanType.EPSILON if not predict_xstart else gd.ModelMeanType.START_X
        ),
        model_var_type=(
            (
                gd.ModelVarType.FIXED_LARGE
                if not sigma_small
                else gd.ModelVarType.FIXED_SMALL
            )
            if not learn_sigma
            else gd.ModelVarType.LEARNED_RANGE
        ),
        loss_type=loss_type,
        rescale_timesteps=rescale_timesteps,
        lambda_vel=lambda_vel,
        lambda_rcxyz=lambda_rcxyz,
        lambda_fc=lambda_fc,
    )

def load_saved_model(model, model_path, use_avg: bool=False):  # use_avg_model
    state_dict = torch.load(model_path, map_location='cpu')
    # Use average model when possible
    if use_avg and 'model_avg' in state_dict.keys():
    # if use_avg_model:
        print('loading avg model')
        state_dict = state_dict['model_avg']
    else:
        if 'model' in state_dict:
            print('loading model without avg')
            state_dict = state_dict['model']
        else:
            print('checkpoint has no avg model, loading as usual.')
    load_model_wo_clip(model, state_dict)
    return model

class CosineWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, max_iters, warmup=0, verbose=False):
        self.warmup = warmup
        self.max_num_iters = max_iters
        super().__init__(optimizer)

    def get_lr(self):
        lr_factor = self.get_lr_factor(epoch=self.last_epoch)
        return [base_lr * lr_factor for base_lr in self.base_lrs]

    def get_lr_factor(self, epoch):
        lr_factor = 0.5 * (1 + np.cos(np.pi * epoch / self.max_num_iters))
        if self.warmup > 0 and epoch <= self.warmup:
            lr_factor *= (epoch+1) * 1.0 / self.warmup
        return lr_factor
    
