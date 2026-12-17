import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits

CLASS_NAMES = [str(i) for i in range(10)]


def run_eda(X, y):
    print("Shape:", X.shape)
    print("Pixel range:", X.min(), "to", X.max())
    counts = np.bincount(y, minlength=10)
    print("Images per class:", counts)

    # One sample of each digit (top) and its average image (bottom)
    fig, axes = plt.subplots(2, 10, figsize=(12, 3))
    for c in range(10):
        axes[0, c].imshow(X[y == c][0].reshape(8, 8), cmap="gray")
        axes[1, c].imshow(X[y == c].mean(axis=0).reshape(8, 8), cmap="gray")
        axes[0, c].set_title(c)
        axes[0, c].axis("off")
        axes[1, c].axis("off")

    plt.figure()
    plt.bar(CLASS_NAMES, counts)
    plt.title("Images per class")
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
    X, y = clean(digits.data, digits.target)

    # Shuffle, then split 70% / 15% / 15%
    order = np.random.default_rng(seed).permutation(len(X))
    n_train, n_val = int(0.70 * len(X)), int(0.15 * len(X))
    train = order[:n_train]
    val = order[n_train:n_train + n_val]
    test = order[n_train + n_val:]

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
