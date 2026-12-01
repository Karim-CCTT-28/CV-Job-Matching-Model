
from model import LinearRegression


model = LinearRegression(
    learning_rate=0.00001,
    epochs=20
)


model.fit(
    X_dir="ModelData/Train",
    y_path="ModelData/Train/y_train.npy"
)


model.save("model_weights.npz")
