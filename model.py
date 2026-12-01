
import os
import glob
import numpy as np

from scipy.sparse import load_npz


class LinearRegression:

    def __init__(
        self,
        learning_rate=0.00001,
        epochs=20
    ):

        self.learning_rate = learning_rate
        self.epochs = epochs

        self.weights = None
        self.bias = 0.0

        self.loss_history = []


    def fit(self, X_dir, y_path):

        y = np.load(y_path).astype(np.float32)

        files = glob.glob(
            os.path.join(X_dir, "X_*.npz")
        )

        files.sort(
            key=lambda path: int(
                os.path.basename(path)
                .replace("X_", "")
                .replace(".npz", "")
            )
        )

        if not files:
            raise FileNotFoundError(
                f"No X files found in {X_dir}"
            )

        # Check feature dimensions
        first_batch = load_npz(files[0])

        n_features = first_batch.shape[1]

        self.weights = np.zeros(
            n_features,
            dtype=np.float32
        )

        self.bias = 0.0

        print("Training samples:", len(y))
        print("Number of features:", n_features)
        print("Number of batches:", len(files))

        # Training
        for epoch in range(self.epochs):

            epoch_loss = 0.0
            samples_seen = 0

            for file_path in files:

                start = int(
                    os.path.basename(file_path)
                    .replace("X_", "")
                    .replace(".npz", "")
                )

                X_batch = load_npz(file_path).tocsr()

                end = start + X_batch.shape[0]

                if end > len(y):
                    raise ValueError(
                        "Feature batch exceeds target length"
                    )

                y_batch = y[start:end]

                if len(y_batch) != X_batch.shape[0]:
                    raise ValueError(
                        "X and y batch sizes do not match"
                    )

                order = np.random.permutation(
                    X_batch.shape[0]
                )

                X_batch = X_batch[order]
                y_batch = y_batch[order]

                batch_size = len(y_batch)

                y_pred = (
                    X_batch @ self.weights
                    + self.bias
                )

                error = y_pred - y_batch

                dw = np.asarray(
                    X_batch.T @ error
                ).reshape(-1) / batch_size

                db = np.mean(error)

                self.weights -= (
                    self.learning_rate * dw
                )

                self.bias -= (
                    self.learning_rate * db
                )

                loss = np.mean(error ** 2)

                epoch_loss += loss * batch_size
                samples_seen += batch_size

                del X_batch

            epoch_loss /= samples_seen

            self.loss_history.append(epoch_loss)

            print(
                f"Epoch {epoch + 1}/{self.epochs} "
                f"- MSE: {epoch_loss:.6f}"
            )


    def predict(self, X):

        return (
            X @ self.weights
            + self.bias
        )


    def save(self, path):

        np.savez(
            path,
            weights=self.weights,
            bias=self.bias
        )

        print("Model saved:", path)
