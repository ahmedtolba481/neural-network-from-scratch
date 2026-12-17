import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits

CLASS_NAMES = [str(i) for i in range(10)]


def run_eda(X, y):
    print("Training images:", len(X))
    print("Image dimensions: 8 x 8")
    print("Shape:", X.shape)
    print("Pixel range:", X.min(), "to", X.max())
    counts = np.bincount(y, minlength=10)
    print("Images per class:", counts)

    with plt.style.context("dark_background"):
        fig, axes = plt.subplots(2, 10, figsize=(12, 4))
        fig.suptitle("Sample digits (top) and average images (bottom)")
        for c in range(10):
            axes[0, c].imshow(X[y == c][0].reshape(8, 8), cmap="gray", vmin=0, vmax=16)
            axes[1, c].imshow(X[y == c].mean(axis=0).reshape(8, 8), cmap="gray", vmin=0, vmax=16)
            axes[0, c].set_title(c)
            axes[0, c].axis("off")
            axes[1, c].axis("off")
        fig.tight_layout()

        plt.figure(figsize=(9, 4))
        bars = plt.bar(CLASS_NAMES, counts, color="#38BDF8")
        plt.bar_label(bars, padding=3)
        plt.ylim(0, counts.max() * 1.15)
        plt.title("Training images per class")
        plt.xlabel("Digit")
        plt.ylabel("Number of images")
        plt.grid(axis="y", alpha=0.2)
        plt.tight_layout()

        plt.figure(figsize=(9, 4))
        plt.hist(X.ravel(), bins=np.arange(18) - 0.5, color="#38BDF8", edgecolor="#0F172A")
        plt.title("Training pixel intensity distribution")
        plt.xlabel("Pixel intensity")
        plt.ylabel("Frequency")
        plt.xticks(range(17))
        plt.grid(axis="y", alpha=0.2)
        plt.tight_layout()
        plt.show()


def clean(X, y):
    bad = np.isnan(X).any(axis=1) | (X.max(axis=1) == X.min(axis=1))
    print("Missing or blank images:", int(bad.sum()))
    X, y = X[~bad], y[~bad]

    _, first = np.unique(X, axis=0, return_index=True)
    print("Duplicate images:", len(X) - len(first))
    first.sort()
    return X[first], y[first]


def load_data(show_eda=True, seed=42):
    """Return X_train, Y_train, X_val, Y_val, X_test, Y_test."""
    digits = load_digits()
    print("Total images:", len(digits.data))
    X, y = clean(digits.data, digits.target)
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []

    for c in range(10):
        order = rng.permutation(np.where(y == c)[0])
        n_train = int(0.70 * len(order))
        n_val = int(0.15 * len(order))
        train.extend(order[:n_train])
        val.extend(order[n_train:n_train + n_val])
        test.extend(order[n_train + n_val:])

    train = rng.permutation(train)
    val = rng.permutation(val)
    test = rng.permutation(test)

    if show_eda:
        run_eda(X[train], y[train])

    X = X / 16.0                  # pixels are 0-16, scale to 0-1
    Y = np.eye(10)[y]             # one-hot labels
    return X[train], Y[train], X[val], Y[val], X[test], Y[test]


if __name__ == "__main__":
    X_train, Y_train, X_val, Y_val, X_test, Y_test = load_data()
    print("Train:", X_train.shape, Y_train.shape)
    print("Val:  ", X_val.shape, Y_val.shape)
    print("Test: ", X_test.shape, Y_test.shape)


class NeuralNetwork:
    def __init__(self, input_size, hidden_layers, output_size, activation="sigmoid"):
        self.input_size = input_size
        self.hidden_layers = hidden_layers
        self.output_size = output_size
        self.activation = activation
        self.z_values = []

        layer_sizes = [input_size] + hidden_layers + [output_size]

        self.weights = []
        self.biases = []

        for i in range(len(layer_sizes) - 1):
            next_layer_size = layer_sizes[i + 1]
            prev_layer_size = layer_sizes[i]

            w = np.random.randn(prev_layer_size, next_layer_size)
            self.weights.append(w)

            b = np.zeros((1, next_layer_size))
            self.biases.append(b)

    def activation_function(self, z):
        if self.activation == "sigmoid":
            return self.sigmoid(z)
        elif self.activation == "relu":
            return self.relu(z)

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def relu(self, z):
        return np.maximum(0, z)

    def softmax(self, z):
        expz = np.exp(z - np.max(z, axis=1, keepdims=True))
        return expz / np.sum(expz, axis=1, keepdims=True)

    def forward(self, X):
        layer_scores = X
        self.z_values = []
        self.activation_values = [X]

        for i in range(len(self.weights)):
            z = np.dot(layer_scores, self.weights[i]) + self.biases[i]
            layer_scores = self.softmax(z) if i == len(self.weights) - 1 else self.activation_function(z)
            self.z_values.append(z)
            self.activation_values.append(layer_scores)

        return layer_scores

    def activation_derivative(self, z, a):
        if self.activation == "sigmoid":
            return a * (1 - a)
        elif self.activation == "relu":
            return (z > 0).astype(float)
            
    def back_propagation(self, Y):
        d_weights = [None] * len(self.weights)
        d_biases = [None] * len(self.weights)
        A_output = self.activation_values[-1]
        dLdZ = (A_output - Y)
        
        for i in reversed(range(len(self.weights))):
            A_previous = self.activation_values[i]
            d_weights[i] = (A_previous.T @ dLdZ) / Y.shape[0]
            d_biases[i] = (np.sum(dLdZ, axis=0, keepdims=True)) / Y.shape[0]
            if i > 0:
                dA_previous = dLdZ @ self.weights[i].T
                Z_previous = self.z_values[i - 1]
                dLdZ = (dA_previous * self.activation_derivative(Z_previous, A_previous))
        return d_weights, d_biases

    def cross_entropy(self, A, Y):
        return -np.sum(Y * np.log(A + 1e-12)) / Y.shape[0]

    def fit(self, X, Y, iterations, learning_rate):
        losses = []
        for it in range(iterations):
            A_output = self.forward(X)
            loss = self.cross_entropy(A_output, Y)
            d_weights, d_biases = self.back_propagation(Y)
            for i in range(len(self.weights)):
                self.weights[i] -= learning_rate * d_weights[i]
                self.biases[i]  -= learning_rate * d_biases[i]
            losses.append(loss)
            if it % 100 == 0:
                print(f"iteration {it}: loss = {loss:.4f}")
        return losses