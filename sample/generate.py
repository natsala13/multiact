# This code is based on https://github.com/openai/guided-diffusion
"""
Generate a large batch of image samples from a model and save them as a large
numpy array. This can be used to produce samples for FID evaluation.
"""
import os
import shutil

import torch
from torch import Tensor
import numpy as np
import matplotlib.pyplot as plt

from utils import dist_util
from utils.fixseed import fixseed
from utils.parser_util import generate_args
from utils.model_util import create_model, load_saved_model, load_model_wo_clip, create_gaussian_diffusion_with_args
from utils import dist_util
from model.cfg_sampler import ClassifierFreeSampleModel
from data_loaders.get_data import get_dataset_loader
from data_loaders.humanml.scripts.motion_process import recover_from_ric
from data_loaders.humanml.utils.plot_script import plot_3d_motion
from data_loaders.tensors import collate
from moviepy.editor import clips_array
from data_loaders.normalizers import HumanMlNormalizer
import data_loaders.humanml.utils.paramUtil as paramUtil
from utils.plot_utils import denormalize_motion

def nested_condition(
    nested_index: int,
    nested_index2: int,
    nested_prompt: str,
    nested_prompt2: str,
    nested_scale: float,
    nested_scale2: float,
    **kwargs 
) -> dict:
    return {
        # 'nested_indexes': [i for i in [nested_index, nested_index2] if i != -1],
        # 'nested_prompts': [p for p in [nested_prompt, nested_prompt2] if p != ''],
        # 'nested_scales': [s for s in [nested_scale, nested_scale2] if s != -1],
        'nested_indexes': [nested_index, nested_index2],
        'nested_prompts': [nested_prompt, nested_prompt2],
        'nested_scales': [nested_scale, nested_scale2],
        **kwargs
    }


def create_condition(
        prompt: str,
        mask: Tensor | None,
        scale: float,
        **kwargs
    ):
    return {
        'prompt': prompt,
        'mask': mask,
        'scale': scale,
        'y': {},
        **(nested_condition(**kwargs) if 'nested_index' in kwargs else {})
    }
        

def generate_motion(
        model,
        diffusion,
        short_cond: dict,
        n_frames: int,
        batch_size: int,
        init_image: Tensor | None = None,
        noise: Tensor | None = None,
        **kwargs
    ) -> Tensor:
    print(f'Generating motion using {type(model)} and {type(diffusion)}, for {n_frames} frames')
    # with torch.no_grad():
    sample = diffusion.p_sample_loop(
        model,
        (batch_size, model.njoints, model.nfeats, n_frames),  # BUG FIX
        clip_denoised=False,
        model_kwargs={**short_cond, **kwargs},
        skip_timesteps=0,  # 0 is the default value - i.e. don't skip any step
        init_image=init_image,
        progress=True,
        dump_steps=None,
        noise=noise,
        const_noise=False,
    )

    return sample


def main(args=None):
    if args is None:
        # args is None unless this method is called from another function (e.g. during training)
        args = generate_args()

    fixseed(args.seed)
    dist_util.setup_dist(args.device)

    fps = 12.5 if args.dataset == 'kit' else 20
    max_frames = 196 if args.dataset in ['kit', 'humanml'] else 300
    n_frames = min(max_frames, int(args.motion_length*fps)) if args.motion_length is not None else max_frames
    
    out_path = args.output_dir
    if out_path == '':
        prompt = args.text_prompt.replace(' ', '_').replace('.', '')
        model_name = args.model_path.stem.replace('model', '').replace('.pt', '')
        out_path = args.model_path.parent / f'{prompt}_s{args.seed}'

    # this block must be called BEFORE the dataset is loaded
    if args.text_prompt != '':
        texts = [args.text_prompt]
        args.num_samples = 1
    elif args.input_text != '':
        assert os.path.exists(args.input_text)
        with open(args.input_text, 'r') as fr:
            texts = fr.readlines()
        texts = [s.replace('\n', '') for s in texts]
        args.num_samples = len(texts)
    elif args.action_name:
        action_text = [args.action_name]
        args.num_samples = 1
    elif args.action_file != '':
        assert os.path.exists(args.action_file)
        with open(args.action_file, 'r') as fr:
            action_text = fr.readlines()
        action_text = [s.replace('\n', '') for s in action_text]
        args.num_samples = len(action_text)

    assert args.num_samples <= args.batch_size, \
        f'Please either increase batch_size({args.batch_size}) or reduce num_samples({args.num_samples})'
    # So why do we need this check? In order to protect GPU from a memory overload in the following line.
    # If your GPU can handle batch size larger then default, you can specify it through --batch_size flag.
    # If it doesn't, and you still want to sample more prompts, run this script with different seeds
    # (specify through the --seed flag)
    args.batch_size = args.num_samples  # Sampling a single batch from the testset, with exactly args.num_samples

    print('Loading dataset...')
    # data = load_dataset(args, max_frames, n_frames)
    # data = None
    total_num_samples = args.num_samples * args.num_repetitions

    print("Creating model and diffusion...")
    model = create_model(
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
                attn_weights=args.attn_weights,
                text_first=args.text_first,
                remove_sep_t5=args.remove_sep_t5,
                dataset_name=args.dataset,
            )
    diffusion = create_gaussian_diffusion_with_args(args)
    normalizer = HumanMlNormalizer()
    normalizer.cuda()

    print(f"Loading checkpoints from [{args.model_path}]...")
    load_saved_model(model, args.model_path, use_avg=args.use_ema)

    if args.guidance_param != 1:
        model = ClassifierFreeSampleModel(model, args.diffusion_steps, debug=args.debug)   # wrapping model with the classifier-free sampler
    model.to(dist_util.dev())
    model.eval()  # disable random masking

    is_using_data = not any([args.input_text, args.text_prompt, args.action_file, args.action_name])
    if is_using_data:
        data = load_dataset(args, max_frames, n_frames)
        iterator = iter(data)  # TODO: Im not sure whats happening here but worst case load data in here.
        _, model_kwargs = next(iterator)
    else:
        collate_args = [{'inp': torch.zeros(n_frames), 'tokens': None, 'lengths': n_frames}] * args.num_samples
        is_t2m = any([args.input_text, args.text_prompt])
        if is_t2m:
            # t2m
            collate_args = [dict(arg, text=txt) for arg, txt in zip(collate_args, texts)]
        else:
            # a2m
            action = data.dataset.action_name_to_action(action_text)
            collate_args = [dict(arg, action=one_action, action_text=one_action_text) for
                            arg, one_action, one_action_text in zip(collate_args, action, action_text)]
        _, model_kwargs = collate(collate_args)

    all_motions = []
    all_lengths = []
    all_text = []

    for rep_i in range(args.num_repetitions):
        print(f'### Sampling [repetitions #{rep_i}]')

        short_cond = create_condition(
            args.text_prompt,
            None,
            args.guidance_param,
            nested_prompt=args.nested_prompt,
            nested_prompt2=args.nested_prompt2,
            nested_index=args.nested_index,
            nested_index2=args.nested_index2,
            nested_scale=args.nested_scale,
            nested_scale2=args.nested_scale2,
            store_attention=args.store_attention,
        )
        sample = generate_motion(model, diffusion, short_cond, n_frames, args.batch_size, debug=args.debug)
        plt.close()
        
        # np.save(f'attention/squat_height.npy', sample.cpu().numpy()[0, 3, 0, :])

        sample, n_joints, xyz_features = denormalize_motion(sample, normalizer, args.batch_size, n_frames, model.data_rep)
        
        rot2xyz_pose_rep = model.pose_rep  # 'xyz' if model.data_rep in ['xyz', 'hml_vec', 'interhuman', 'interhuman solo', 'interhuman any']  else model.data_rep
        rot2xyz_mask = None if rot2xyz_pose_rep == 'xyz' else model_kwargs['y']['mask'].reshape(args.batch_size, n_frames).bool()
        assert model is not None
        sample = model.rot2xyz(x=sample, mask=rot2xyz_mask, pose_rep=rot2xyz_pose_rep, glob=True, translation=True,
                               jointstype='smpl', vertstrans=True, betas=None, beta=0, glob_rot=None,
                               get_rotations_back=False)

        if args.unconstrained:
            all_text += ['unconstrained'] * args.num_samples
        else:
            text_key = 'text' if 'text' in model_kwargs['y'] else 'action_text'
            all_text += model_kwargs['y'][text_key]

        all_motions.append(sample.detach().cpu().numpy())
        all_lengths.append(model_kwargs['y']['lengths'].cpu().numpy())

        print(f"created {len(all_motions) * args.batch_size} samples")


    all_motions = np.concatenate(all_motions, axis=0)
    all_motions = all_motions[:total_num_samples]  # [bs, njoints, 6, seqlen]
    all_text = all_text[:total_num_samples]
    all_lengths = np.concatenate(all_lengths, axis=0)[:total_num_samples]

    os.makedirs(out_path, exist_ok=True)

    print(f"saving visualizations to [{out_path}]...")
    skeleton = paramUtil.kit_kinematic_chain if args.dataset == 'kit' else paramUtil.t2m_kinematic_chain


    for sample_i in range(args.num_samples):
        for rep_i in range(args.num_repetitions):
            caption = all_text[rep_i*args.batch_size + sample_i]
            length = all_lengths[rep_i*args.batch_size + sample_i]
            motion = all_motions[rep_i*args.batch_size + sample_i].transpose(2, 0, 1)  # [:length]
            motion[length:-1] = motion[length-1]  # duplicate the last frame to end of motion, so all motions will be in equal length
            scale = f'{args.nested_scale}_{args.nested_scale2}'

            save_file = f'scale_{scale}_sample_{sample_i}_rep_{rep_i}.mp4'
            if args.debug != -1:
                save_file = f'debug_{args.debug}.mp4'
            animation_save_path = out_path / save_file

            plot_3d_motion(animation_save_path, skeleton, motion, dataset=args.dataset, title=caption, fps=fps)


    abs_path = os.path.abspath(out_path)
    print(f'[Done] Results are at [{abs_path}]')

    return out_path


def save_multiple_samples(out_path, file_templates,  animations, fps, max_frames):
    
    num_samples_in_out_file = 3
    n_samples = animations.shape[0]
    
    for sample_i in range(0,n_samples,num_samples_in_out_file):
        last_sample_i = min(sample_i+num_samples_in_out_file, n_samples)
        all_sample_save_file = file_templates['all'].format(sample_i, last_sample_i-1)
        all_sample_save_path = os.path.join(out_path, all_sample_save_file)
        print(f'saving {os.path.split(out_path)[1]}/{all_sample_save_file}')

        clips = clips_array(animations[sample_i:last_sample_i])
        clips.duration = max_frames/fps
        
        # import time
        # start = time.time()
        clips.write_videofile(all_sample_save_path, fps=fps, threads=4, logger=None)
        # print(f'duration = {time.time()-start}')
        
        for clip in clips.clips: 
            # close internal clips. Does nothing but better use in case one day it will do something
            clip.close()
        clips.close()  # important
 

def construct_template_variables(unconstrained):
    row_file_template = 'sample{:02d}.mp4'
    all_file_template = 'samples_{:02d}_to_{:02d}.mp4'
    if unconstrained:
        sample_file_template = 'row{:02d}_col{:02d}.mp4'
        sample_print_template = '[{} row #{:02d} column #{:02d} | -> {}]'
        row_file_template = row_file_template.replace('sample', 'row')
        row_print_template = '[{} row #{:02d} | all columns | -> {}]'
        all_file_template = all_file_template.replace('samples', 'rows')
        all_print_template = '[rows {:02d} to {:02d} | -> {}]'
    else:
        sample_file_template = 'sample{:02d}_rep{:02d}.mp4'
        sample_print_template = '["{}" ({:02d}) | Rep #{:02d} | -> {}]'
        row_print_template = '[ "{}" ({:02d}) | all repetitions | -> {}]'
        all_print_template = '[samples {:02d} to {:02d} | all repetitions | -> {}]'

    return sample_print_template, row_print_template, all_print_template, \
           sample_file_template, row_file_template, all_file_template


def load_dataset(args, max_frames, n_frames):
    data = get_dataset_loader(name=args.dataset,
                              batch_size=args.batch_size,
                              num_frames=max_frames,
                              split='test',
                              hml_mode='text_only')
    data.fixed_length = n_frames
    return data


def debug_ffmpeg():
    skeleton = paramUtil.t2m_kinematic_chain
    # motion = np.load('../debug_interaction.npy')
    for file in ['mdm', 'intergen']:
        motion = np.load(f'debug/{file}.npy')
        plot_3d_motion_interaction(f'save/debug_{file}.mp4', skeleton, motion, title='debug', fps=20)    

if __name__ == "__main__":
    # debug_ffmpeg()
    main()
