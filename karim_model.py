import numpy as np


class KarimLinearRegression:
    """Custom Linear Regression trained via Mini-Batch Gradient Descent."""

    def __init__(
        self,
        learning_rate: float = 0.05,
        n_iters: int = 300,
        batch_size: int = 1024,
        l2_reg: float = 0.0,
        random_state: int = 42,
    ):
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.batch_size = batch_size
        self.l2_reg = l2_reg
        self.random_state = random_state

        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.loss_history_: list[float] = []

    def _compute_loss(self, X: np.ndarray, y: np.ndarray) -> float:
        y_pred = self.predict(X)
        mse = 0.5 * np.mean((y_pred - y) ** 2)
        reg = 0.5 * self.l2_reg * np.sum(self.coef_ ** 2) / len(y)
        return float(mse + reg)

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()

        n_samples, n_features = X.shape
        rng = np.random.default_rng(self.random_state)

        self.coef_ = np.zeros(n_features, dtype=np.float64)
        self.intercept_ = float(np.mean(y))
        self.loss_history_ = [self._compute_loss(X, y)]

        for _ in range(self.n_iters):
            indices = rng.permutation(n_samples)
            X_shuffled = X[indices]
            y_shuffled = y[indices]

            effective_batch = min(self.batch_size, n_samples)
            for start in range(0, n_samples, effective_batch):
                end = start + effective_batch
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]
                m = len(y_batch)

                y_pred = X_batch @ self.coef_ + self.intercept_
                error = y_pred - y_batch

                grad_w = (X_batch.T @ error) / m + (self.l2_reg / n_samples) * self.coef_
                grad_b = float(np.mean(error))

                self.coef_ -= self.learning_rate * grad_w
                self.intercept_ -= self.learning_rate * grad_b

            self.loss_history_.append(self._compute_loss(X, y))

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        X = np.asarray(X, dtype=np.float64)
        return X @ self.coef_ + self.intercept_

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Returns coefficient of determination R^2."""
        y = np.asarray(y, dtype=np.float64).ravel()
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        if ss_tot == 0:
            return 0.0
        return float(1.0 - (ss_res / ss_tot))