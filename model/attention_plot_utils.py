from pathlib import Path
from einops import rearrange

import torch
from torch import Tensor
import numpy as np
import matplotlib.pyplot as plt

from utils.plot_utils import denormalize_motion
from data_loaders.normalizers import HumanMlNormalizer


HEIGHT_RAW_INDEX = 3
ROOT_SKELETON_INDEX = (0,)
HANDS_SKELTON_INDEX = (20, 21)
FEET_SKELTON_INDEX = (10, 11)
NECK_SKELETON_INDEX = (9,)
HEAD_SKELETON_INDEX = (15,)

def _end_effectors_signals(x: Tensor, joint_indexes: tuple[int] = (0,), scale: int = 5, plane: str = 'y') -> np.ndarray:
    normalizer = HumanMlNormalizer().cuda()
    norm_sample, _, _ = denormalize_motion(x, normalizer, 1, 120, 'hml_vec')  # 1, 22, 3, 120
    motion = norm_sample  # [0] # Batch xJoints x Features x Time

    joint_loc = motion[:, joint_indexes]

    planes = {'y': [0], 'xz': [1, 2]}
    assert plane in planes.keys(), f'Plane {plane} must be one of {planes.keys()}'
    plane_dims = planes[plane]

    if 0 in joint_indexes:
        joint_radious = joint_loc[:, :, plane_dims]  # extract y of motion.
        if plane == 'y':
            joint_radious = joint_loc[:, :, 1]
        else:
            joint_radious = joint_radious[:, 0]
    else:
        # joint_radious = torch.norm((joint_loc - motion[:, [0]]), dim=2)
        joint_radious = joint_loc[:, :, 1]

    return joint_radious.cpu().numpy() / scale


def extract_all_signals(
    motion: Tensor, signal_names: tuple[str] = ('height', 'hands', 'feet')
) -> tuple[np.ndarray, list[str]]:

    assert signal_names != [], 'Signal names must not be empty'
    assert all(
        signal in ['height', 'hands', 'feet', 'all', 'movement', 'neck', 'head'] for signal in signal_names
    ), 'Signal name must be one of height, hands, feet, movement, all, neck, head'

    signal_data, labels = [], []
    for signal_name in signal_names:
        if signal_name == 'height':
            signal_data.append(_end_effectors_signals(motion, ROOT_SKELETON_INDEX))
            labels += ['height']
        elif signal_name == 'hands':
            signal_data.append(_end_effectors_signals(motion, HANDS_SKELTON_INDEX))
            labels += ['left hand', 'right hand']
        elif signal_name == 'feet':
            signal_data.append(_end_effectors_signals(motion, FEET_SKELTON_INDEX))
            labels += ['left foot', 'right foot']
        elif signal_name == 'movement':
            signal_data.append(_end_effectors_signals(motion, ROOT_SKELETON_INDEX, plane='xz'))
            labels += ['movement']
        elif signal_name == 'all':
            signal_data.append(_end_effectors_signals(motion, (0, 10, 11, 15, 20, 21), scale=1))
            labels += ['root', 'left_foot', 'right_foot', 'neck', 'left_hand', 'right_hand']
        elif signal_name == 'neck':
            signal_data.append(_end_effectors_signals(motion, NECK_SKELETON_INDEX))
            labels += ['neck']
        elif signal_name == 'head':
            signal_data.append(_end_effectors_signals(motion, HEAD_SKELETON_INDEX))
            labels += ['head']

    return np.concatenate(signal_data, axis=1), labels  # [batch, end effectors, time]


class AttentionPlot:
    def __init__(self, bert_model, num_layers: int = 8, remove_cls: bool = False):
        self.text_model = bert_model
        self.num_layers = num_layers
        self.remove_cls = remove_cls

    def _get_text_model_tokens(self, prompt: str) -> list[str]:
        """Make sure the prompt indexes in str space points to actual BERT embedding tokens"""
        tokens = self.text_model.tokenizer(prompt)
        labels = self.text_model.tokenizer.convert_ids_to_tokens(tokens['input_ids'])

        return labels

    def _plot_single_signal(
        self,
        ax: plt.Axes,
        signal_data: np.ndarray,
        labels: list[str],
        attention: Tensor,
        token: str = '',
        tokens: tuple[str] = (),
        layer: int = -1,
        layers: tuple[int] = (),
        batch_idx: int = 0,
        timestep: int = 0,
    ) -> None:
        # Plot signals for this batch
        [ax.plot(signal, alpha=0.5, label=label) for signal, label in zip(signal_data[batch_idx], labels)]

        # Plot attention data if available
        batch_attention = attention[:, batch_idx]
        if token != '':
            token_index = tokens.index(token)
            token_ca = (
                batch_attention[layers, :, token_index]
                if batch_attention.shape[-1] >= token_index
                else batch_attention[layers]
            )
            [ax.plot(layer, label=f'layer {i}') for i, layer in zip(layers, token_ca)]
            ax.set_title(f'Batch {batch_idx} - Signals with C-Attention ({token}) per layer - Step {timestep}')
        elif layer != -1:
            tokens_attention = rearrange(batch_attention[layer], 'time tokens -> tokens time')
            [ax.plot(att, label=word) for att, word in zip(tokens_attention, tokens)]
            ax.set_title(f'Batch {batch_idx} - Signals with C-Attention (layer {layer}) per token - Step {timestep}')
        else:
            ax.set_title(f'Batch {batch_idx} - Signals - Step {timestep}')

        ax.set_ylabel('Normalized Value')
        ax.set_xlabel('Time')
        ax.legend()




    def _plot_all_tokens_layers(
        self,
        signal_data: np.ndarray,
        labels: list[str],
        attention: Tensor,
        tokens: tuple[str] = (),
        token: str = '',
        layer_index: int = -1,
        layers: tuple[int] = (),
        batch_idx: int = 0,
        timestep: int = 0,
    ) -> None:
        num_graphs = len(tokens) if token != '' else len(layers)
        # Plot up to 3 batches in a single row
        num_batches = min(3, signal_data.shape[0])
        _, axes = plt.subplots(num_graphs, num_batches, figsize=(10 * num_batches, 100))

        # Make axes iterable even for single subplot
        if num_batches == 1:
            axes = [axes]

        for batch_idx in range(num_batches):
            if layer_index != -1:
                for layer_idx in layers:
                    ax = axes[layer_idx, batch_idx]
                    self._plot_single_signal(ax, signal_data, labels, attention, token, tokens, layer_idx, layers, batch_idx, timestep)
            elif token != '': 
                for token in tokens:
                    ax = axes[tokens.index(token), batch_idx]
                    self._plot_single_signal(ax, signal_data, labels, attention, token, tokens, layer_index, layers, batch_idx, timestep)
            ax.set_ylabel('Normalized Value')
            ax.set_xlabel('Time')
            ax.legend()


    def _plot_signal_with_attention(
        self,
        motion: Tensor,
        attention: Tensor,
        prompt: str | list[str],
        token: str = '',
        selected_layers: tuple[int] = (5, 6, 7),
        layer_index: int = -1,
        timestep: int = 0,
        signal_names: tuple[str] = ('height', 'hands', 'feet'),
    ):
        """Plot any signal alongside selected attention layers"""
        prompo0 = prompt[0] if isinstance(prompt, list) else prompt
        assert token == '' or token in prompo0.split(' '), 'Token must be in prompt'

        if selected_layers == ():
            selected_layers = list(range(self.num_layers))

        # Extract attention for the specified token from selected layers
        tokens = None
        if token != '' or layer_index != -1:
            # assert isinstance(prompt, str) or len(prompt) == 1, 'Prompt must be a string for looking at specific token index.'
            sentence = prompt[0] if isinstance(prompt, list) else prompt
            tokens = self._get_text_model_tokens(sentence)
            if self.remove_cls:
                tokens = tokens[1:-1]

        signal_data, labels = extract_all_signals(motion, signal_names)

        num_graphs = len(tokens) if token != '' else len(selected_layers)
        # Plot up to 3 batches in a single row
        num_batches = min(3, signal_data.shape[0])
        fig, axes = plt.subplots(num_graphs, num_batches, figsize=(10 * num_batches, 10 * num_graphs))

        # Make axes iterable even for single subplot
        if num_batches == 1:
            axes = [axes]

        for batch_idx in range(num_batches):
            if layer_index != -1:
                for layer_idx in selected_layers:
                    ax = axes[selected_layers.index(layer_idx), batch_idx]
                    self._plot_single_signal(ax, signal_data, labels, attention, token, tokens, layer_idx, selected_layers, batch_idx, timestep)
            elif token != '':
                for token in tokens:
                    ax = axes[tokens.index(token), batch_idx]
                    self._plot_single_signal(ax, signal_data, labels, attention, token, tokens, layer_index, selected_layers, batch_idx, timestep)
            # else:
            #     ax = axes[batch_idx]
            #     self._plot_single_signal(ax, signal_data, labels, attention, token, tokens, layer_index, selected_layers, batch_idx, timestep)
            #     ax.set_ylabel('Normalized Value')
            #     ax.set_xlabel('Time')
            #     ax.legend()

        plt.tight_layout()

        save_path = Path('debug/signal/')
        save_path.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path / f'attn_{timestep}.png')
        plt.close()
