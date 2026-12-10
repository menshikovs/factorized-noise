"""Analytical gradients versus central finite differences."""

import numpy as np
from factorized_noise import QuaternionNoise, ScalarNoise

point = np.array([0.137, 0.271, 0.419, 1.25])
for noise in (ScalarNoise(7, rank=4), QuaternionNoise(7, rank=2)):
    value, gradient = noise.value_gradient(point)
    h = 1e-6
    numeric = np.array(
        [(noise.sample(point + h * e) - noise.sample(point - h * e)) / (2 * h) for e in np.eye(4)]
    )
    print(
        f"{noise!r}: value {value:+.9f}, max |analytic - finite difference| = {np.abs(gradient - numeric).max():.2e}"
    )

# Batches return gradients with shape (count, dimension).
values, gradients = ScalarNoise(7, 4).value_gradient_batch(
    np.random.default_rng(1).random((1000, 32))
)
print("batch:", values.shape, gradients.shape)
