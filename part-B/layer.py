import numpy as np




class Layer:
    def __init__(self, out_features, activation, rng):
        self.out_features = out_features
        self.activation = activation
        self.rng = rng
        self.weights = None
        self.x = None
        self.z = None
        self.a = None

    def feedforward(self, inputs):
        if self.weights is None:
            in_features = inputs.shape[0]
            w = self.rng.standard_normal((self.out_features, in_features), dtype=np.float32)
            w *= np.sqrt(2 / in_features)    # He initialization
            b = np.zeros((self.out_features, 1), dtype=np.float32)
            self.weights = np.hstack([w, b])

        ones = np.ones((1, inputs.shape[1]), dtype=inputs.dtype)
        self.x = np.vstack([inputs, ones])   # saved for backward

        self.z = self.weights @ self.x
        self.a = self.activation(self.z)
        return self.a

    def backward(self, delta, lr):
        grad = delta @ self.x.T / delta.shape[1]
        upstream = self.weights[:, :-1].T @ delta
        self.weights -= lr * grad
        return upstream