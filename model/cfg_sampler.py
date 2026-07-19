from copy import deepcopy
from utils.misc import wrapped_getattr

import torch
import torch.nn as nn
from torch import Tensor
import numpy as np
import matplotlib.pyplot as plt
from data_loaders.tensors import collate
# A wrapper model for Classifier-free guidance **SAMPLING** only
# https://arxiv.org/abs/2207.12598
class ClassifierFreeSampleModel(nn.Module):

    def __init__(self, model, steps: int = 50, debug: int = -1):
        super().__init__()
        self.model = model  # model is the actual model to run
        self.debug = debug

        assert model.cond_mask_prob > 0, 'Cannot run a guided diffusion on a model that has not been trained with no conditions'

        # pointers to inner model
        # self.rot2xyz = self.model.rot2xyz
        # self.njoints = self.model.njoints
        # self.nfeats = self.model.nfeats
        # self.data_rep = self.model.data_rep
        # self.cond_mode = 'text'
        self.total_steps = steps
        self.all_dists = {}
    
    def _scheduler(self, time: int) -> float:
        return 150 * time / self.total_steps
    
    @staticmethod
    def _normalize(x: Tensor) -> Tensor:
        return x / x.norm()

    def forward(self, x, timesteps, scale: float, **model_kwargs):
        out_uncond = self.model(x, timesteps, uncond=True, **model_kwargs)
        # if timesteps[0] < self.debug:
        #     return out_uncond

        out = self.model(x, timesteps, **model_kwargs)
        
        dist = (out - out_uncond).norm()
        self.all_dists[timesteps[0].item()] = dist.item()

        return out_uncond + (scale * (out - out_uncond))
        # return out_uncond + self._scheduler(timesteps) * self._normalize(out - out_uncond)  # Trying Omer and Shai's method.
    
    def plot_cfg_dist_per_step_graph(self, debug: int = -1):
        plt.plot(list(self.all_dists.keys()), list(self.all_dists.values()))
        plt.title('CFG dist between uncond and cond')
        plt.xlabel('Step')
        plt.ylabel('Distance')
        # plt.xticks(range(self.total_steps, 0, -2))

        if debug != -1:
            plt.axvline(x=debug, color='r', linestyle='--', label='Debug Step')
            plt.legend()
        plt.savefig('debug/cfg_dist_per_step.png')
        plt.close()
    
    def forward_test(self, batch, scale=1.0):
        assert self.model.diffusion != None

        batch_size = len(batch['text'])
        n_frames = batch['motion_lens'][0]

        # batch_size, n_joints, n_features, n_frames = x.shape[0]
        collate_args = [{'inp': torch.zeros(n_frames), 'text': batch['text'][0], 'tokens': None, 'lengths': n_frames}] * batch_size
        _, model_kwargs = collate(collate_args)
        device = next(self.parameters()).device
        model_kwargs['y'] = {key: val.to(device) if torch.is_tensor(val) else val for key, val in model_kwargs['y'].items()}
        if scale != 1.:
            model_kwargs['y']['scale'] = torch.ones(batch_size, device='cuda') * scale

        short_kwargs = {'prompt': model_kwargs['y']['prompt'], 'mask': model_kwargs['y']['mask'], 'scale': scale}

        sample = self.model.diffusion.p_sample_loop(
            self,
            # (args.batch_size, model.njoints, model.nfeats, n_frames),  # BUG FIX - this one caused a mismatch between training and inference
            (batch_size, self.njoints, self.nfeats, n_frames),  # BUG FIX
            clip_denoised=False,
            model_kwargs=short_kwargs,
            skip_timesteps=0,  # 0 is the default value - i.e. don't skip any step
            init_image=None,
            progress=False,
            dump_steps=None,
            noise=None,
            const_noise=False,
        )

        return {'output': sample.permute(0, 3, 1, 2)}

    
    def __getattr__(self, name, default=None):
        # this method is reached only if name is not in self.__dict__.
        return wrapped_getattr(self, name, default=None)
