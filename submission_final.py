import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd

def extract_random_conv_features_batched(
    X_train,
    X_test,
    num_filters=512,
    patch_size=3,
    grid_sizes=[1, 2, 3],
    batch_size=1000,
    seed=42,
):
    """Extract random convolutional SPP features for train and test sets.

    Args:
        X_train (np.ndarray): Training data with shape (N, 3072) or (N, 3, 32, 32).
        X_test (np.ndarray): Test data with shape (M, 3072) or (M, 3, 32, 32).
        num_filters (int): Number of random linear filters.
        patch_size (int): Spatial size of extracted square patches.
        grid_sizes (list[int]): SPP grid levels; each value must divide output size.
        batch_size (int): Number of samples processed at once.
        seed (int): Random seed used to generate filters.

    Returns:
        tuple[np.ndarray, np.ndarray]:
            - Normalized train features of shape (N, D)
            - Normalized test features of shape (M, D)
    """
    n_train, n_test = X_train.shape[0], X_test.shape[0]

    train_std = np.std(X_train) + 1e-8
    x_train = X_train.astype(np.float32) / train_std
    x_test = X_test.astype(np.float32) / train_std

    # Accept both flattened CIFAR-like input (N, 3072) and image tensors.
    if x_train.ndim == 2 and x_train.shape[1] == 3072:
        x_train = x_train.reshape(n_train, 3, 32, 32)
        x_test = x_test.reshape(n_test, 3, 32, 32)

    # Work in channels-last format for sliding_window_view.
    if x_train.ndim == 4 and x_train.shape[1] == 3:
        x_train = x_train.transpose(0, 2, 3, 1)
        x_test = x_test.transpose(0, 2, 3, 1)

    out_size = 32 - patch_size + 1
    patch_dim = patch_size * patch_size * 3

    rng = np.random.default_rng(seed)
    filters = rng.standard_normal((patch_dim, num_filters), dtype=np.float32)

    valid_grids = [g for g in grid_sizes if out_size % g == 0]
    if not valid_grids:
        raise ValueError(
            f"None of the grid sizes {grid_sizes} cleanly divide the feature map size {out_size}."
        )

    def process_in_batches(x_data):
        n_samples = x_data.shape[0]
        batch_features = []

        for start in range(0, n_samples, batch_size):
            x_batch = x_data[start : start + batch_size]
            batch_n = x_batch.shape[0]

            patches = sliding_window_view(
                x_batch,
                (patch_size, patch_size, 3),
                axis=(1, 2, 3),
            ).reshape(batch_n, out_size, out_size, patch_dim)

            conv = np.maximum(0.0, np.dot(patches, filters))

            # Concatenate SPP pooled features across all valid grid levels.
            pooled_per_level = []
            for grid in valid_grids:
                block_h = out_size // grid
                block_w = out_size // grid
                pooled = (
                    conv.reshape(batch_n, grid, block_h, grid, block_w, num_filters)
                    .max(axis=(2, 4))
                    .reshape(batch_n, -1)
                )
                pooled_per_level.append(pooled)

            batch_features.append(np.hstack(pooled_per_level))

        return np.vstack(batch_features)

    feat_train = process_in_batches(x_train)
    feat_test = process_in_batches(x_test)

    mean_f = np.mean(feat_train, axis=0)
    std_f = np.std(feat_train, axis=0) + 1e-8
    return (feat_train - mean_f) / std_f, (feat_test - mean_f) / std_f


def compute_rbf_kernel(X1, X2, gamma=None):
    """Compute the RBF kernel matrix between two feature sets.

    Args:
        X1 (np.ndarray): First feature matrix with shape (N1, D).
        X2 (np.ndarray): Second feature matrix with shape (N2, D).
        gamma (float | None): Kernel bandwidth. If None, estimated from median
            pairwise squared distance.

    Returns:
        tuple[np.ndarray, float]:
            - RBF kernel matrix of shape (N1, N2)
            - Gamma value used for the computation
    """
    sq_dists = (
        np.sum(X1**2, axis=1).reshape(-1, 1)
        + np.sum(X2**2, axis=1)
        - 2 * np.dot(X1, X2.T)
    )
    sq_dists = np.maximum(sq_dists, 0.0)

    if gamma is None:
        gamma = 1.0 / (np.median(sq_dists) + 1e-8)
    return np.exp(-gamma * sq_dists) + 1.0, gamma


def compute_kernel(X1, X2, gamma=None):
    """Compute the RBF kernel matrix between two feature sets.

    Args:
        X1 (np.ndarray): First feature matrix with shape (N1, D).
        X2 (np.ndarray): Second feature matrix with shape (N2, D).
        gamma (float | None): Kernel bandwidth. If None, estimated from median
            pairwise squared distance.

    Returns:
        tuple[np.ndarray, float]:
            - RBF kernel matrix of shape (N1, N2)
            - Gamma value used for the computation
    """
    K_rbf, g_rbf = compute_rbf_kernel(X1, X2, gamma=gamma)
    return K_rbf, g_rbf


class LeastSquaresSVM:
    def __init__(self, lambda_reg=1.0):
        self.lambda_reg = lambda_reg
        self.alpha = None
        self.y_train = None

    def fit(self, K, y):
        self.y_train = y
        n_samples = K.shape[0]
        # Solve (K + lambda I) alpha = y.
        system = K + self.lambda_reg * np.eye(n_samples)
        self.alpha = np.linalg.solve(system, self.y_train)

    def decision_function(self, K_test):
        return np.dot(K_test, self.alpha)


class MultiClassLSSVM:
    def __init__(self, n_classes=10, lambda_reg=1.0):
        self.n_classes = n_classes
        self.lambda_reg = lambda_reg
        self.models = [LeastSquaresSVM(lambda_reg=lambda_reg) for _ in range(n_classes)]

    def fit(self, K, y):
        for cls in range(self.n_classes):
            y_binary = np.where(y == cls, 1.0, -1.0)
            self.models[cls].fit(K, y_binary)

    def predict(self, K_test):
        scores = np.zeros((K_test.shape[0], self.n_classes))
        for cls in range(self.n_classes):
            scores[:, cls] = self.models[cls].decision_function(K_test)
        return np.argmax(scores, axis=1)

    def predict_logits(self, K_test, prob=False):
        scores = np.zeros((K_test.shape[0], self.n_classes))
        for cls in range(self.n_classes):
            scores[:, cls] = self.models[cls].decision_function(K_test)

        if prob:
            exp_scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))
            return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        return scores

def read_features_csv(file_path):
    """Read an image-feature CSV file into a dense 2D array.

    Args:
        file_path (str): Path to the CSV file.

    Returns:
        np.ndarray: Feature matrix of shape (N, D), after dropping empty columns.
    """
    df = pd.read_csv(file_path, header=None)
    df.dropna(axis="columns", inplace=True)
    x = df.to_numpy()
    return x.reshape(x.shape[0], -1)


def read_labels_csv(file_path="data/Ytr.csv"):
    """Read labels from the competition train-label CSV format.

    Args:
        file_path (str): Path to the labels CSV file.

    Returns:
        np.ndarray: Integer labels of shape (N,).
    """
    y_df = pd.read_csv(file_path, header=None)
    y_df.drop(columns=[0], inplace=True)
    return y_df[1:].to_numpy(dtype=int).flatten()


def main():
    # Configuration.
    output_path = "Yte_pred_1.csv"
    seeds = [42, 123, 2024, 4242, 1337]
    n_classes = 10
    reg_lambda = 0.1
    num_filters = 1024
    patch_size = 3
    grid_sizes = [1, 2, 5]

    x_train = read_features_csv("data/Xtr.csv")
    y_train = read_labels_csv("data/Ytr.csv")
    x_test = read_features_csv("data/Xte.csv")

    x_train = x_train.reshape(x_train.shape[0], 3, 32, 32)
    x_test = x_test.reshape(x_test.shape[0], 3, 32, 32)

    # Horizontal flip augmentation doubles train set while preserving labels.
    x_train_hflip = np.flip(x_train, axis=3)
    x_train = np.concatenate([x_train, x_train_hflip], axis=0)
    y_train = np.concatenate([y_train, y_train], axis=0)

    print(f"Training samples: {x_train.shape[0]}, Test samples: {x_test.shape[0]}")

    logits = np.zeros((x_test.shape[0], n_classes), dtype=np.float32)

    for seed in seeds:
        x_train_feat, x_test_feat = extract_random_conv_features_batched(
            x_train,
            x_test,
            num_filters=num_filters,
            patch_size=patch_size,
            grid_sizes=grid_sizes,
            seed=seed,
        )

        k_train, train_gamma = compute_kernel(
            x_train_feat,
            x_train_feat,
            gamma=None,
        )
        k_test, _ = compute_kernel(
            x_test_feat,
            x_train_feat,
            gamma=train_gamma,
        )

        svm = MultiClassLSSVM(n_classes=n_classes, lambda_reg=reg_lambda)
        svm.fit(k_train, y_train)
        logits += svm.predict_logits(k_test)

    predictions = np.argmax(logits, axis=1)
    submission = pd.DataFrame({"Prediction": predictions})
    submission.index += 1
    submission.to_csv(output_path, index_label="Id")


if __name__ == "__main__":
    main()
    
