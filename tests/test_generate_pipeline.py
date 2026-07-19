"""Unit tests for sample/generate.py pipeline functions — no full model needed."""
import pytest
import torch
from torch import Tensor

from sample.generate import create_condition, nested_condition


class TestCreateCondition:
    def test_basic_structure(self):
        cond = create_condition('a person walks', mask=None, scale=2.5)
        assert 'prompt' in cond
        assert 'mask' in cond
        assert 'scale' in cond
        assert 'y' in cond

    def test_prompt_stored_string(self):
        cond = create_condition('hello world', mask=None, scale=1.0)
        assert cond['prompt'] == 'hello world'

    def test_prompt_stored_list(self):
        # The model's forward does prompt[0], so callers should pass a list.
        cond = create_condition(['hello world'], mask=None, scale=1.0)
        assert cond['prompt'] == ['hello world']
        assert cond['prompt'][0] == 'hello world'

    def test_scale_stored(self):
        cond = create_condition('hello', mask=None, scale=3.7)
        assert cond['scale'] == 3.7

    def test_mask_none(self):
        cond = create_condition('hello', mask=None, scale=1.0)
        assert cond['mask'] is None

    def test_mask_tensor(self):
        mask = torch.ones(1, 120, dtype=torch.bool)
        cond = create_condition('hello', mask=mask, scale=1.0)
        assert torch.equal(cond['mask'], mask)

    def test_no_nested_keys_by_default(self):
        cond = create_condition('hello', mask=None, scale=1.0)
        assert 'nested_indexes' not in cond
        assert 'nested_prompts' not in cond

    def test_nested_keys_added_when_nested_index_given(self):
        cond = create_condition(
            'hello',
            mask=None,
            scale=1.0,
            nested_index=2,
            nested_index2=-1,
            nested_prompt='sub prompt',
            nested_prompt2='',
            nested_scale=1.5,
            nested_scale2=-1.0,
        )
        assert 'nested_indexes' in cond
        assert 'nested_prompts' in cond
        assert 'nested_scales' in cond

    def test_y_is_empty_dict(self):
        cond = create_condition('hello', mask=None, scale=1.0)
        assert cond['y'] == {}


class TestNestedCondition:
    def test_structure(self):
        nc = nested_condition(
            nested_index=1,
            nested_index2=-1,
            nested_prompt='foo',
            nested_prompt2='',
            nested_scale=2.0,
            nested_scale2=-1.0,
        )
        assert nc['nested_indexes'] == [1, -1]
        assert nc['nested_prompts'] == ['foo', '']
        assert nc['nested_scales'] == [2.0, -1.0]

    def test_extra_kwargs_forwarded(self):
        nc = nested_condition(
            nested_index=0,
            nested_index2=-1,
            nested_prompt='foo',
            nested_prompt2='',
            nested_scale=1.0,
            nested_scale2=-1.0,
            extra_key='extra_val',
        )
        assert nc['extra_key'] == 'extra_val'
