"""Principal-component compression of the emulator's target.

The targets y (one row per cosmology, one column per entry of the flattened (species, z, k) table)
are written as
    y = mean + sum_i c_i w_i,
with w_i the leading right singular vectors of the centred training set. The network then learns
only the few coefficients c_i, standardised to unit variance. The decomposition is computed once,
from the Gram matrix of at most max_samples training rows (the tables have ~10^5 columns, so the
rows are the small side); choosing the number of components only truncates it.
"""

import numpy as np


class PCA:
    def __init__(self, mean, components, scale, explained):
        self.mean, self.components, self.scale, self.explained = mean, components, scale, explained

    @classmethod
    def truncate(cls, decomposition, n_components):
        mean, singular, vt, u = decomposition
        coefficients = u[:, :n_components] * singular[:n_components]       # of the rows the PCA was fitted on
        return cls(mean, vt[:n_components], coefficients.std(axis=0),
                   singular[:n_components] ** 2 / np.sum(singular**2))

    @classmethod
    def fit(cls, y_train, n_components, max_samples=None):
        return cls.truncate(decompose(y_train, n_components, max_samples), n_components)

    def encode(self, y, chunk=1024):
        """Standardised coefficients of each row of y (in chunks, for large tables)."""
        return np.concatenate([(y[i:i + chunk] - self.mean) @ self.components.T / self.scale
                               for i in range(0, len(y), chunk)])

    def decode(self, coefficients):
        """y from standardised coefficients (numpy or jax arrays)."""
        return self.mean + (coefficients * self.scale) @ self.components

    def arrays(self):
        return dict(mean=self.mean, components=self.components, scale=self.scale)


def decompose(y_train, n_max, max_samples=None):
    """Mean, the n_max leading singular values, right singular vectors (n_max, n_entries) and left
    singular vectors of the centred training rows (at most max_samples of them, the first ones)."""
    rows = y_train if max_samples is None else y_train[:max_samples]
    mean = rows.mean(axis=0)
    centred = rows - mean
    gram = centred @ centred.T                                      # (n_rows, n_rows)
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1][:n_max]
    singular = np.sqrt(np.maximum(values[order], 0.0))
    kept = singular > 1e-10 * singular.max()                         # fewer rows than components: no empty ones
    order, singular = order[kept], singular[kept]
    u = vectors[:, order]
    vt = (u.T @ centred) / singular[:, None]
    return mean, np.concatenate([singular, np.sqrt(np.maximum(np.sort(values)[::-1][n_max:], 0.0))]), vt, u


def choose_components(y_train, y_validation, tolerance, n_max, max_samples):
    """Smallest number of components whose largest compression error on the validation set is below
    tolerance (one decomposition, truncated at increasing n)."""
    decomposition = decompose(y_train, n_max, max_samples)
    for n in range(1, n_max + 1):
        pca = PCA.truncate(decomposition, n)
        error = np.max(np.abs(pca.decode(pca.encode(y_validation)) - y_validation))
        if error < tolerance:
            return pca, error
    return pca, error
