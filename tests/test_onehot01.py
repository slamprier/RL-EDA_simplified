## input_encoding="onehot01": a known variable is encoded by its one-hot in {0, 1}, an unknown one by zeros; "onehot"
## uses one_hot * 2 - 1 (+-1) for a known variable. Binary: with onehot an unknown variable sits at the midpoint of the
## two known values at the first linear layer; with onehot01 it does not. Ternary: same function class.
## Run from the repository root:  python -m tests.test_onehot01
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.rl_eda_utils import RL_EDA_generator


def _gen(enc, C=2, no_context=False):
    torch.manual_seed(0)
    return RL_EDA_generator((2, 5, 6), 16, 5, numberHiddenLayersG=1, device="cpu", cat_sizes=[C] * 6,
                            activation="relu", input_encoding=enc, no_context=no_context)


def test_encoding_values():
    x = torch.tensor([[[0., 1., 2., 1., 0., 2.]]])
    for C in (2, 3):
        xx = x.clamp(max=C - 1)
        a, b = _gen("onehot", C).encode_onehot(xx), _gen("onehot01", C).encode_onehot(xx)
        assert torch.equal(b, torch.nn.functional.one_hot(xx.long(), C).float())
        assert torch.equal(a, 2 * b - 1)
    print("onehot01 encoding values: OK")


def test_first_layer_midpoint():
    # pre-activation of the first layer for one target variable, context = {variable 0} known = 0 / 1 / unknown
    for enc, midpoint in (("onehot", True), ("onehot01", False)):
        g = _gen(enc)
        with torch.no_grad():
            g.list_input_layer[0].weight.normal_()
        pre = []
        for state in (0, 1, None):
            data = torch.zeros(2, 5, 6)
            mask = torch.zeros(2, 5, 6)
            if state is not None:
                data[..., 0] = state
                mask[..., 0] = 1
            oh = g.encode_onehot(data) * mask.unsqueeze(3)
            x = oh.view(2, 5, -1)
            order = torch.full((2, 5), 3, dtype=torch.long)
            pre.append(g.list_input_layer[0](x, order))
        mid = torch.allclose(pre[2], (pre[0] + pre[1]) / 2, atol=1e-5)
        assert mid == midpoint, (enc, mid)
    print("first layer: unknown = midpoint of the two values with onehot, not with onehot01: OK")


def test_forward_and_no_context():
    torch.manual_seed(1)
    for C in (2, 3):
        x = torch.randint(0, C, (2, 5, 6)).float()
        full = torch.ones(2, 5, 6, 6)
        for enc in ("onehot", "onehot01"):
            p = _gen(enc, C)(x, full)
            assert p.shape[-1] == C and torch.allclose(p.sum(-1), torch.ones(1)), (enc, C)
        # no_context: the input is all zeros whatever the encoding -> same model
        p1, p2 = _gen("onehot", C, True)(x, full), _gen("onehot01", C, True)(x, full)
        assert torch.allclose(p1, p2), C
    print("forward (binary / ternary) and no_context identical under both encodings: OK")


if __name__ == "__main__":
    test_encoding_values()
    test_first_layer_midpoint()
    test_forward_and_no_context()
