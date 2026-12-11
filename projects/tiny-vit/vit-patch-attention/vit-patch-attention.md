## Attention over patches

In a Vision Transformer, the tokens are patches. One attention step lets every patch look at every other patch, however far apart they are in the image. A convolution, by contrast, only mixes pixels inside its small window.

## Why divide by the square root of d

A dot product of two random vectors of width d grows like the square root of d. Without the division, wide heads would give huge scores, softmax would put almost all weight on one token, and learning would stall.