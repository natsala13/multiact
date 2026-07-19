import torch
from torch import Tensor
import torch.nn as nn

# k = torch.tensor([0.1, 0.2, 0.3, 0.5, 0.3, 0.2, 0.1]).unsqueeze(0).unsqueeze(0)
k = torch.tensor([0.15] * 7).unsqueeze(0).unsqueeze(0)
conv = nn.Conv1d(in_channels=1, out_channels=1, kernel_size=7, padding=3, bias=False)
conv.weight.data = k
conv.requires_grad_(False)


def _first_frames_loss(attention: Tensor, token_index: int, ae_layer: int = 4) -> Tensor:
    mean_att = attention[[ae_layer]].mean(dim=0)  # Access layer 1 - [time, tokens]
    token_att = mean_att[..., token_index]  # [time]

    return token_att[..., 40:].mean(dim=-1) - token_att[..., :40].mean(dim=-1)
    # return token_att[:80].mean() - token_att[80:].mean()


def _max_loss(attention: Tensor, token_index: int, ae_layer: int = 4) -> Tensor:
    # mean_att = attention.mean(dim=0)  # Average attention across all layers.
    mean_att = attention[[ae_layer]].mean(dim=0)  # Access layer 1 - [time, tokens]
    token_att = mean_att[..., token_index]  # [time]

    return (1 - token_att.max(dim=-1).values)


def _blurred_max_loss_simple(attention: Tensor, token_index: int, ae_layer: int = 4) -> Tensor:
    # mean_att = attention[[ae_layer]].mean(dim=0)
    mean_att = attention.mean(dim=0)
    token_att = mean_att[..., token_index]  # [time]

    blurred_att = conv.to(device=token_att.device, dtype=token_att.dtype)(token_att[:, None])[:, 0]

    return (1 - blurred_att.max(dim=-1).values)


def _single_token_loss(attention: Tensor, token: int, ae_layer: int = 4) -> Tensor:
    mean_att = attention[[ae_layer]].mean(dim=0)  # Access layer 1 - [time, tokens]
    token_att = mean_att[..., token]  # [time]

    return ((1 - token_att) ** 2).mean(dim=-1)


def _double_token_loss(attention: Tensor, token1: int, token2: int, ae_layer: int = 4) -> Tensor:
    mean_att = attention[[ae_layer]].mean(dim=0)  # Access layer 1 - [time, tokens]
    token1_att = mean_att[..., token1]  # [time]
    token2_att = mean_att[..., token2]  # [time]

    return (1 - token1_att).mean(dim=-1) + (1 - token2_att).mean(dim=-1)


def _triple_token_loss(attention: Tensor, token1: int, token2: int, token3: int, ae_layer: int = 4) -> Tensor:
    mean_att = attention[[ae_layer, ae_layer + 1]].mean(dim=0)  # Access layer 1 - [time, tokens]
    token1_att = mean_att[..., token1]  # [time]
    token2_att = mean_att[..., token2]  # [time]
    token3_att = mean_att[..., token3]  # [time]

    return (1 - token1_att).mean(dim=-1) - (1 - token2_att).mean(dim=-1) - (1 - token3_att).mean(dim=-1)


def _attention_distance_loss(attention: Tensor, token1: int, token2: int, ae_layer: int = 4) -> Tensor:
    mean_att = attention[[ae_layer, ae_layer + 1]].mean(dim=0)  # Access layer 1 - [time, tokens]
    token1_att = mean_att[..., token1]  # [time]
    token2_att = mean_att[..., token2]  # [time]

    return ((token1_att.detach() - token2_att) ** 2).mean(dim=-1)

def _multi_layer_token_loss(attention: Tensor, token1: int, token2: int, ae_layer: int = 4) -> Tensor:
    token1_att = attention[[ae_layer]].mean(dim=0)[..., token1]  # [time]
    token2_att = attention[[6]].mean(dim=0)[..., token2]  # [time]

    return (1 - token1_att).mean(dim=-1) + (1 - token2_att).mean(dim=-1)
    # return (1 - token2_att).mean()

def _multi_layer_single_token_loss(attention: Tensor, token: int, ae_layers: int = (4, 5, 6)) -> Tensor:
    mean_att = attention[ae_layers].mean(dim=0)  # Access layer 1 - [time, tokens]
    token_att = mean_att[..., token]  # [time]

    return ((1 - token_att) ** 2).mean(dim=-1)


def _middle_attention_loss(attention: Tensor, token: int, ae_layers: int = (4, 5, 6), middle_frames: int = 40) -> Tensor:
    mean_att = attention[ae_layers].mean(dim=0)  # Access layer 1 - [time, tokens]
    token_att = mean_att[..., token]  # [time]

    return ((1 - token_att[..., middle_frames:120-middle_frames]) ** 2).mean(dim=-1)


def _optimize_step(
    x: Tensor,
    attention: Tensor,  # [layers, time, tokens]
    token_index: int,
    step_size: float = 0.01,
    ae_layer: int = 4,
    ae_loss_method: str = 'single',
    second_token_index: int = -1,
    middle_frames: int = 0,
) -> tuple[Tensor, Tensor]:
    optimizer = torch.optim.Adam([x], lr=step_size)

    # loss = _double_token_loss(attention, token_index, token_index - 2)
    # loss = _multi_layer_token_loss(attention, token_index, token_index - 2)
    # loss = _triple_token_loss(attention, token_index, token_index - 6, token_index - 2)
    # loss = _single_token_loss(attention, token_index, ae_layer)
    ae_layers = [ae_layer]
    if ae_loss_method == 'double':
        ae_layers.append(ae_layer + 1)
    elif ae_loss_method == 'triple':
        ae_layers.append(ae_layer + 1)
        ae_layers.append(ae_layer -1)

    loss_func = _multi_layer_single_token_loss
    if middle_frames > 0:
        loss_func = _middle_attention_loss

    loss = loss_func(attention, token_index, ae_layers)
    if second_token_index != -1:
        loss += 0.5 * loss_func(attention, second_token_index, ae_layers)

    # loss = _blurred_max_loss_simple(attention, token_index, ae_layer)
    # loss = _max_loss(attention, token_index)
    # loss = _first_frames_loss(attention, token_index)
    # loss = _attention_distance_loss(attention, token_index, token_index + 4)

    optimizer.zero_grad()
    # x.zero_grad()

    # grad = torch.autograd.grad(loss, x, retain_graph=True)[0]
    # x = x - grad * step_size

    [l.backward(inputs=x, retain_graph=True) for l in loss]
    optimizer.step()
    # del optimizer  # maybe create it once and reuse it.
    # import gc
    # gc.collect()

    return x, loss


def attend_and_excite_optimize(
    x: Tensor,
    transformer: nn.Module,
    tokens: list[str],
    token: str,
    bert_embedding: Tensor,
    remove_cls: bool = False,
    frames_mask: Tensor | None = None,
    step_size: float = 0.015,
    ae_layer: int = 4,
    ae_steps: int = 10,
    ae_loss_method: str = 'single',
    second_token: str = '',
    middle_frames: int = 0,
) -> Tensor:
    if remove_cls:
        tokens = tokens[1:-1]
    assert token in tokens, f'Token {token} not found in {tokens}'
    assert ae_loss_method in ['single', 'double', 'triple'], f'AE loss method must be one of: single, double, triple'
    token_index = tokens.index(token)
    second_token_index = -1
    if second_token != '':
        assert second_token in tokens, f'Second token {second_token} not found in {tokens}'
        second_token_index = tokens.index(second_token)

    print(f'Optimizing AE for token - {token} l {ae_layer} n {ae_steps} s {step_size}')
    x.requires_grad_(True)
    transformer.requires_grad_(False)

    for _ in range(ae_steps):
        x = x.detach().clone().requires_grad_(True)
        _, attention, _ = transformer(
            tgt=x,
            memory=bert_embedding,
            tgt_key_padding_mask=frames_mask,
        )
        # attention = attention[:, 0]
        x, loss = _optimize_step(
            x,
            attention,
            token_index,
            step_size=step_size,
            ae_layer=ae_layer,
            ae_loss_method=ae_loss_method,
            second_token_index=second_token_index,
            middle_frames=middle_frames,
        )

        print(f'Loss: {loss.tolist()}')
        # x_opt = x_opt.clone().detach().requires_grad_(True)

    return x
