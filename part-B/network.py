import json
import os

import numpy as np
from layer import Layer


def loss(pred, true):
    log_p = np.log(np.clip(pred, 1e-12, 1.0))
    return -np.sum(true * log_p) / true.shape[1]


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
        for layer in self.network:
            x = layer.feedforward(x)
        return x

    def backward(self, pred, true, lr):
        delta = pred - true
        for i in reversed(range(self.layers)):
            upstream = self.network[i].backward(delta, lr)
            if i > 0:
                delta = upstream * (self.network[i - 1].a > 0)

    def copy_weights(self):
        return [layer.weights.copy() for layer in self.network]

    def set_weights(self, weights):
        if len(weights) != len(self.network):
            raise ValueError("invalid weights: wrong number of layers")
        for layer, w in zip(self.network, weights):
            layer.weights = np.array(w, dtype=np.float32)

    def save_weights(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump([w.tolist() for w in self.copy_weights()], f)

    def load_weights(self, path):
        with open(path, "r") as f:
            self.set_weights(json.load(f))

    # x: (features, N), y: one-hot (classes, N)
    # patience=None disables early stopping and runs all epochs.
    def train(self, batchSize, lr, trainx, trainy, validx, validy, epochs,
              patience, seed=42, save=True):
        rng = np.random.default_rng(seed)
        n = trainx.shape[1]
        trainloss = []
        validloss = []
        best_loss = float("inf")
        best_weights = None
        wait = 0  # epochs since the last improvement

        for epoch in range(epochs):
            order = rng.permutation(n)
            total = 0.0

            for start in range(0, n, batchSize):
                idx = order[start:start + batchSize]
                xb = trainx[:, idx]
                yb = trainy[:, idx]

                pred = self.feedforward(xb)
                total += loss(pred, yb) * len(idx)
                self.backward(pred, yb, lr)

            trainloss.append(total / n)
            cur_loss = loss(self.feedforward(validx), validy)
            validloss.append(cur_loss)

            if cur_loss < best_loss:
                best_loss = cur_loss
                best_weights = self.copy_weights()
                wait = 0
            else:
                wait += 1
                if patience is not None and wait >= patience:
                    print("stopped at epoch", epoch + 1)
                    break

        if save:
            self.save_weights("weights/last.json")

        # Restore the best validation weights only when early stopping is used.
        if patience is not None and best_weights is not None:
            self.set_weights(best_weights)
            if save:
                self.save_weights("weights/best.json")

        return trainloss, validloss