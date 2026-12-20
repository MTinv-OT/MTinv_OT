"""The frequency coordinate precedes station position in each 6D point."""

import pytest
import torch

from mt2d_inv import make_weighted_cost_fn


def test_ground_cost_weights_symmetry_and_gradient():
    cost = make_weighted_cost_fn(w_f=2, w_s=3, w_d=[5, 7, 11, 13])
    x = torch.tensor([[[1., 2., 3., 4., 5., 6.]]], requires_grad=True)
    y = torch.cat([torch.zeros_like(x), x.detach()], dim=1)
    weights = x.new_tensor([2, 3, 5, 7, 11, 13])
    distances = cost(x, y)
    assert distances.shape == (1, 1, 2)
    torch.testing.assert_close(distances[0, 0, 0], (weights * x.square()).sum())
    assert distances[0, 0, 1].item() == 0
    torch.testing.assert_close(distances, cost(y, x).transpose(1, 2))
    distances.sum().backward()
    torch.testing.assert_close(x.grad, 2 * weights * x)


def test_point_specific_weights_are_rejected():
    points = torch.zeros(1, 2, 6)
    with pytest.raises(ValueError, match="Per-point"):
        make_weighted_cost_fn(w_d=torch.ones(2, 4))(points, points)
