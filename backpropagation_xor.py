# Import library
import numpy as np
import backpropagation as b


# Data XOR bipolar
X = np.array([
    [1, 1],
    [1, -1],
    [-1, 1],
    [-1, -1]
])

t = np.array([
    [-1],
    [1],
    [1],
    [-1]
])

# Model
model = b.Backpropagation(alpha=0.3, epoch=1000, target_error=0.001)
model.fit(X, t)