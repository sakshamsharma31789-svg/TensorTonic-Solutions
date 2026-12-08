import torch

def neuron_backward(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, upstream_gradient: torch.Tensor) -> tuple:
    """
    Returns a tuple of tensors: output, input gradients, weight gradients, bias gradient.
    
    """
    a = torch.sum(weights*inputs) + bias
    y = torch.tanh(a)
    gamma = upstream_gradient*(1-y.square())
    grad_x = gamma*weights
    grad_w = gamma*inputs
    grad_bias = gamma
    return (y,grad_x,grad_w,grad_bias)
    pass
