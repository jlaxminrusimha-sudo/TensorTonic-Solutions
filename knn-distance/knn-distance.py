import numpy as np

def knn_distance(X_train: list, X_test: list, k: int) -> np.ndarray:
    """
    Returns a NumPy array with shape (n_test, k).
    """
    train = np.asarray(X_train, dtype=np.float64)
    test = np.asarray(X_test, dtype=np.float64)

    # Reshape 1D scalar collections of shape (n,) into shape (n, 1)
    if train.ndim == 1:
        train = train.reshape(-1, 1)
    if test.ndim == 1:
        test = test.reshape(-1, 1)

    n_train = train.shape[0]
    n_test = test.shape[0]

    # Squared Euclidean distances via broadcasting: (n_test, n_train)
    sq_dists = np.sum((test[:, None, :] - train[None, :, :]) ** 2, axis=-1)

    # Stable sort preserves ascending index order on ties
    sorted_indices = np.argsort(sq_dists, axis=1, kind="mergesort")

    num_valid = min(k, n_train)
    top_indices = sorted_indices[:, :num_valid].astype(np.int64)

    if k > n_train:
        padding = np.full((n_test, k - n_train), -1, dtype=np.int64)
        return np.hstack((top_indices, padding))

    return top_indices
    
    pass