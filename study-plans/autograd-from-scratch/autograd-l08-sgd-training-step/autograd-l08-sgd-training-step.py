import torch

def sgd_training_step(inputs: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, learning_rate: float) -> tuple:
    """
    Returns old loss, new loss, updated weights, updated bias, weight gradients, and bias gradient.
    """
    pi = torch.tanh( torch.mv(inputs,weights)+bias)
    L = torch.sum((pi-targets)**2)
    delta = 2.0*(pi - targets)*(1.0-pi**2)
    updated_bias = bias - learning_rate*torch.sum(delta)
    weight_grads = torch.mv(inputs.t(),delta)
    bias_grad = torch.sum(delta)
    theta_new = weights - learning_rate*torch.mv(inputs.t(),delta)
    new_prediction = torch.tanh(torch.mv(inputs,theta_new)+updated_bias)
    new_loss = torch.sum((new_prediction-targets)**2)
    return (L, new_loss, theta_new, updated_bias, weight_grads, bias_grad)
    pass
