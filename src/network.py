import numpy as np
from src.activations import sigmoid, relu, relu_derivative

class NeuralNetwork:
    """
    2-layer neural network:
    input -> hidden(ReLU) -> output(sigmoid)
    Trained with binary cross-entropy.
    """
    def __init__(self, input_dim: int, hidden_dim: int, lr: float = 0.1, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.lr = lr

        # He init for ReLU-ish hidden layer
        self.W1 = rng.normal(0, 1, size=(input_dim, hidden_dim)) * np.sqrt(2 / input_dim)
        self.b1 = np.zeros((1, hidden_dim))

        # Xavier-ish for output
        self.W2 = rng.normal(0, 1, size=(hidden_dim, 1)) * np.sqrt(2 / hidden_dim)
        self.b2 = np.zeros((1, 1))

        # caches
        self.z1 = None
        self.a1 = None
        self.z2 = None
        self.a2 = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        self.z1 = X @ self.W1 + self.b1
        self.a1 = relu(self.z1)

        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = sigmoid(self.z2)
        return self.a2

    def backward(self, X: np.ndarray, y: np.ndarray) -> None:
        N = X.shape[0]
        y = y.reshape(-1, 1)

        # For BCE + sigmoid output: dL/dz2 = (a2 - y)/N
        dz2 = (self.a2 - y) / N
        dW2 = self.a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = dz2 @ self.W2.T
        dz1 = da1 * relu_derivative(self.z1)
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        probs = self.forward(X)
        return (probs >= threshold).astype(int)

