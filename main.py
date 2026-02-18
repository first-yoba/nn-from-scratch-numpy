print("✅ main.py started")
import numpy as np
from src.network import NeuralNetwork
from src.train import train
from src.utils import save_json

def main():
    # XOR dataset
    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ], dtype=float)

    y = np.array([0, 1, 1, 0], dtype=int)

    model = NeuralNetwork(input_dim=2, hidden_dim=4, lr=0.1)

    history = train(model, X, y, epochs=2000)

    preds = model.predict(X).reshape(-1)
    print("\nFinal predictions:")
    for inp, pred in zip(X, preds):
        print(f"{inp.astype(int)} -> {pred}")

    save_json(history, "metrics.json")

if __name__ == "__main__":
    main()
