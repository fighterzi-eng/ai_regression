import numpy as np
from layer import Layer


def sigmoid(x):
 
  return 1 / (1 + np.exp(-x))

def relu(x):
    return np.maximum(0, x)

def softmax(z, axis=0):
    # Subtract the max along the class axis to prevent exp() overflow
    shifted = z - np.max(z, axis=axis, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=axis, keepdims=True)


class NeuralNetwork:

    def __init__(self, layerSizes, class_num, seed=42):
        self.network = []
       
        self.class_num = class_num
        rng = np.random.default_rng(seed)

        # Build all hidden layers from layerSizes
        for size in layerSizes:
            self.network.append(Layer(size, relu, rng))

        # Append the final output layer with class_num neurons and softmax
        self.network.append(Layer(self.class_num, softmax, rng))
        self.layers = len(self.network)

    def feedforward(self, x):
        enter=x
        for layer in self.network:
            output=layer.feedforward(enter)
            enter=output


        return output

