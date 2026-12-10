import numpy as np

def exp_power_backward(x: float, exponent: float, upstream_gradient: float) -> tuple:
    """
    Returns a tuple of exp output, exp gradient, power output, and power gradient.
    """
    exponent = float(exponent)
    u = float(upstream_gradient)
    yexp = float(np.exp(x))
    gexp = float(u*yexp)
    if exponent == 0.0:
        ypower = 1.0
        gpower = 0.0
    else:
        ypower = float(np.power(x,exponent))
        gpower = float(u*exponent*np.power(x,exponent-1))
    return (yexp,gexp,ypower,gpower)
    pass
