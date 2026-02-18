import numpy as np
from src.loss import bce_loss

def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.reshape(-1, 1)
    return float(np.mean(y_true == y_pred))

def train(model, X: np.ndarray, y: np.ndarray, epochs: int = 2000):
    history = {"loss": [], "accuracy": []}

    for epoch in range(1, epochs + 1):
        probs = model.forward(X)
        loss = bce_loss(y.reshape(-1, 1), probs)

        preds = (probs >= 0.5).astype(int)
        acc = accuracy(y, preds)

        model.backward(X, y)

        history["loss"].append(loss)
        history["accuracy"].append(acc)

        if epoch % 200 == 0:
            print(f"Epoch {epoch:4d} | loss={loss:.4f} | acc={acc:.3f}")

    return history
