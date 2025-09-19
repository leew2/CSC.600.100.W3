from sklearn.datasets import load_breast_cancer as breast_cancer
import numpy as np

def PreprocessHandler():
    X, y = load_data()
    return X, y

# Getters -----------------------------------------------------
def load_data():
    data = breast_cancer()
    X, y = data.data, data.target
    return X, y

def get_feature_names():
    data = breast_cancer()
    return data.feature_names

def get_target_names():
    data = breast_cancer()
    return data.target_names
# Getters -----------------------------------------------------

# Preprocessing Functions ------------------------------------
def check_missing_values(X):
    pass

def normalize_data(X):
    X_min = X.min(axis=0)
    X_max = X.max(axis=0)
    X_norm = (X - X_min) / (X_max - X_min)
    return X_norm

def standardize_data(X):
    X_mean = X.mean(axis=0)
    X_std = X.std(axis=0)
    X_stdized = (X - X_mean) / X_std
    return X_stdized

def encode_labels(y):
    classes = np.unique(y)
    class_to_index = {cls: idx for idx, cls in enumerate(classes)}
    y_encoded = np.array([class_to_index[label] for label in y])
    return y_encoded
# Preprocessing Functions ------------------------------------


# Utility Functions -----------------------------------------
def split_data(X, y, test_size=0.2, random_state=None):
    if random_state is not None:
        np.random.seed(random_state)
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    split_idx = int(X.shape[0] * (1 - test_size))
    train_indices, test_indices = indices[:split_idx], indices[split_idx:]
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]
# Utility Functions -----------------------------------------

