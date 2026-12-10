"""Basic sampling with the three architectures."""

import numpy as np
from factorized_noise import OctonionNoise, QuaternionNoise, ScalarNoise

point = [0.137, 0.271, 0.419]
scalar = ScalarNoise(seed=42, rank=4)
quaternion = QuaternionNoise(seed=42, rank=2)
octonion = OctonionNoise(seed=42)  # rank one

print("scalar    ", scalar.sample(point))
print("quaternion", quaternion.sample(point))
print("octonion  ", octonion.sample(point))

# Any dimension up to 65 536 works with the same sampler.
high = np.linspace(0.37, 1.65, 128)
print("scalar in 128-D:", scalar.sample(high))

# Points can be lists, tuples or NumPy arrays; invalid input raises ValueError.
try:
    scalar.sample([0.5, float("nan")])
except ValueError as error:
    print("rejected:", error)
