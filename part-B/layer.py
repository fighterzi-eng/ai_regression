import numpy as np




  
class Layer:
    def __init__(self, out_features, activation, rng):
        self.out_features = out_features
        self.activation = activation
        self.rng = rng
        self.weights = None 
        self.z = None

    def feedforward(self, inputs):
        # Build weights on the first pass using inputs.shape[0]
        if self.weights is None:
            in_features = inputs.shape[0]
            w = self.rng.standard_normal((self.out_features, in_features), dtype=np.float32)
            b = np.zeros((self.out_features, 1), dtype=np.float32)
            self.weights = np.hstack([w, b])

        ones = np.ones((1, inputs.shape[1]), dtype=inputs.dtype)
        inputs_with_bias = np.vstack([inputs, ones])

        self.z = self.weights @ inputs_with_bias
        return self.activation(self.z)