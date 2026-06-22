from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR


@dataclass(frozen=True)
class BenchmarkModelResult:
    name: str
    predictions: np.ndarray


def _stack_tab_wave_tabular(data):
    return np.hstack([data.feature_tabular_train, data.feature_wave_train_flat])


def _smoke_subset(X_train, y_train, max_rows: int = 200):
    if X_train.shape[0] <= max_rows:
        return X_train, y_train
    return X_train[:max_rows], y_train[:max_rows]


def run_random_forest(data, random_state: int = 42, smoke_test: bool = False) -> np.ndarray:
    X_train = np.hstack([data.X_tabular_train, data.X_wave_train_flat])
    X_test = np.hstack([data.X_tabular_test, data.X_wave_test_flat])
    if smoke_test:
        X_train, y_train = _smoke_subset(X_train, data.y_train, max_rows=128)
    else:
        y_train = data.y_train
    model = RandomForestRegressor(
        n_estimators=30 if smoke_test else 500,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model.predict(X_test).astype("float32")


def run_xgboost(data, random_state: int = 42, smoke_test: bool = False) -> np.ndarray:
    xgb_module = importlib.import_module("xgboost")
    XGBRegressor = getattr(xgb_module, "XGBRegressor")
    X_train = np.hstack([data.X_tabular_train, data.X_wave_train_flat])
    X_test = np.hstack([data.X_tabular_test, data.X_wave_test_flat])
    if smoke_test:
        X_train, y_train = _smoke_subset(X_train, data.y_train, max_rows=128)
    else:
        y_train = data.y_train
    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=30 if smoke_test else 600,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.0,
        reg_lambda=1.0,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model.predict(X_test).astype("float32")


def run_lightgbm(data, random_state: int = 42, smoke_test: bool = False) -> np.ndarray:
    lgbm_module = importlib.import_module("lightgbm")
    LGBMRegressor = getattr(lgbm_module, "LGBMRegressor")
    X_train = np.hstack([data.X_tabular_train, data.X_wave_train_flat])
    X_test = np.hstack([data.X_tabular_test, data.X_wave_test_flat])
    if smoke_test:
        X_train, y_train = _smoke_subset(X_train, data.y_train, max_rows=128)
    else:
        y_train = data.y_train
    model = LGBMRegressor(
        n_estimators=30 if smoke_test else 800,
        learning_rate=0.03,
        num_leaves=64,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model.predict(X_test).astype("float32")


def run_svr(data, random_state: int = 42, smoke_test: bool = False) -> np.ndarray:
    X_train = np.hstack([data.X_tabular_train, data.X_wave_train_flat])
    X_test = np.hstack([data.X_tabular_test, data.X_wave_test_flat])
    if smoke_test:
        X_train, y_train = _smoke_subset(X_train, data.y_train, max_rows=32)
    else:
        y_train = data.y_train
    model = SVR(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale")
    model.fit(X_train, y_train)
    return model.predict(X_test).astype("float32")


def run_mlp(data, random_state: int = 42, smoke_test: bool = False) -> np.ndarray:
    X_train = np.hstack([data.X_tabular_train, data.X_wave_train_flat])
    X_test = np.hstack([data.X_tabular_test, data.X_wave_test_flat])
    if smoke_test:
        X_train, y_train = _smoke_subset(X_train, data.y_train, max_rows=32)
    else:
        y_train = data.y_train
    model = MLPRegressor(
        hidden_layer_sizes=(64, 32) if smoke_test else (256, 128, 64),
        activation="relu",
        alpha=1e-4,
        batch_size=64,
        learning_rate_init=1e-3,
        max_iter=40 if smoke_test else 400,
        random_state=random_state,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
    )
    model.fit(X_train, y_train)
    return model.predict(X_test).astype("float32")


def _build_wave_cnn(keras_module, layers_module, timesteps: int):
    Model = getattr(keras_module, "Model")
    Input = getattr(layers_module, "Input")
    Conv1D = getattr(layers_module, "Conv1D")
    BatchNormalization = getattr(layers_module, "BatchNormalization")
    GlobalAveragePooling1D = getattr(layers_module, "GlobalAveragePooling1D")
    Dense = getattr(layers_module, "Dense")
    Dropout = getattr(layers_module, "Dropout")

    inp = Input(shape=(timesteps, 1), name="ppg_input")
    x = Conv1D(64, 15, strides=2, padding="same", activation="relu")(inp)
    x = BatchNormalization()(x)
    x = Conv1D(128, 9, strides=2, padding="same", activation="relu")(x)
    x = BatchNormalization()(x)
    x = Conv1D(256, 7, strides=2, padding="same", activation="relu")(x)
    x = BatchNormalization()(x)
    x = Conv1D(256, 5, strides=2, padding="same", activation="relu")(x)
    x = BatchNormalization()(x)
    x = Conv1D(128, 3, strides=1, padding="same", activation="relu")(x)
    x = BatchNormalization()(x)
    x = GlobalAveragePooling1D()(x)
    x = Dense(256, activation="relu", name="wave_embedding")(x)
    x = Dropout(0.3)(x)
    out = Dense(1, activation="linear", name="glucose_prediction")(x)
    model = Model(inp, out, name="wave_cnn")
    return model


def run_wave_cnn(data, random_state: int = 42, smoke_test: bool = False) -> np.ndarray:
    tf = importlib.import_module("tensorflow")
    keras_module = importlib.import_module("tensorflow.keras")
    layers_module = importlib.import_module("tensorflow.keras.layers")

    tf.keras.utils.set_random_seed(random_state)
    model = _build_wave_cnn(keras_module, layers_module, data.X_wave_train.shape[1])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    epochs = 1 if smoke_test else 10
    model.fit(data.X_wave_train, data.y_train, epochs=epochs, batch_size=64, validation_split=0.2, verbose=0)
    return model.predict(data.X_wave_test, verbose=0).reshape(-1).astype("float32")


def _build_cnn_lstm(keras_module, layers_module, timesteps: int, physio_features: int):
    Model = getattr(keras_module, "Model")
    Input = getattr(layers_module, "Input")
    Conv1D = getattr(layers_module, "Conv1D")
    MaxPooling1D = getattr(layers_module, "MaxPooling1D")
    Flatten = getattr(layers_module, "Flatten")
    Dense = getattr(layers_module, "Dense")
    LSTM = getattr(layers_module, "LSTM")
    concatenate = getattr(layers_module, "concatenate")

    ppg_input = Input(shape=(timesteps, 1), name="ppg_input")
    cnn_out = Conv1D(filters=64, kernel_size=10, activation="relu")(ppg_input)
    cnn_out = MaxPooling1D(pool_size=4)(cnn_out)
    cnn_out = Conv1D(filters=32, kernel_size=10, activation="relu")(cnn_out)
    cnn_out = MaxPooling1D(pool_size=4)(cnn_out)
    cnn_out = Flatten()(cnn_out)
    cnn_out = Dense(64, activation="relu")(cnn_out)

    physio_input = Input(shape=(1, physio_features), name="physio_input")
    lstm_out = LSTM(units=32, activation="relu", return_sequences=False)(physio_input)
    lstm_out = Dense(32, activation="relu")(lstm_out)

    merged = concatenate([cnn_out, lstm_out])
    merged = Dense(32, activation="relu")(merged)
    final_output = Dense(1, activation="linear", name="glucose_prediction")(merged)
    return Model(inputs=[ppg_input, physio_input], outputs=final_output)


def run_cnn_lstm(data, random_state: int = 42, smoke_test: bool = False) -> np.ndarray:
    tf = importlib.import_module("tensorflow")
    keras_module = importlib.import_module("tensorflow.keras")
    layers_module = importlib.import_module("tensorflow.keras.layers")
    tf.keras.utils.set_random_seed(random_state)
    model = _build_cnn_lstm(keras_module, layers_module, data.X_wave_train.shape[1], data.X_tabular_train.shape[1])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    epochs = 1 if smoke_test else 20
    model.fit(
        {"ppg_input": data.X_wave_train, "physio_input": data.X_tabular_train[:, np.newaxis, :]},
        data.y_train,
        epochs=epochs,
        batch_size=64,
        validation_split=0.2,
        verbose=0,
    )
    preds = model.predict(
        {"ppg_input": data.X_wave_test, "physio_input": data.X_tabular_test[:, np.newaxis, :]},
        verbose=0,
    )
    return preds.reshape(-1).astype("float32")


def _build_cnn_attention(keras_module, layers_module, timesteps: int, tabular_dim: int):
    Model = getattr(keras_module, "Model")
    Add = getattr(layers_module, "Add")
    Concatenate = getattr(layers_module, "Concatenate")
    Conv1D = getattr(layers_module, "Conv1D")
    Dense = getattr(layers_module, "Dense")
    GlobalAveragePooling1D = getattr(layers_module, "GlobalAveragePooling1D")
    Input = getattr(layers_module, "Input")
    LayerNormalization = getattr(layers_module, "LayerNormalization")
    MultiHeadAttention = getattr(layers_module, "MultiHeadAttention")

    wave_input = Input(shape=(timesteps, 1), name="wave_input")
    x = Conv1D(32, kernel_size=7, activation="relu", padding="same")(wave_input)
    x = Conv1D(32, kernel_size=5, activation="relu", padding="same")(x)
    attn_out = MultiHeadAttention(num_heads=2, key_dim=16)(x, x)
    x = Add()([x, attn_out])
    x = LayerNormalization()(x)
    wave_vec = GlobalAveragePooling1D()(x)

    tab_input = Input(shape=(tabular_dim,), name="tab_input")
    tab_vec = Dense(32, activation="relu")(tab_input)

    merged = Concatenate()([wave_vec, tab_vec])
    merged = Dense(64, activation="relu")(merged)
    merged = Dense(32, activation="relu")(merged)
    output = Dense(1, activation="linear", name="glucose_output")(merged)
    return Model(inputs=[wave_input, tab_input], outputs=output)


def run_cnn_attention(data, random_state: int = 42, smoke_test: bool = False) -> np.ndarray:
    tf = importlib.import_module("tensorflow")
    keras_module = importlib.import_module("tensorflow.keras")
    layers_module = importlib.import_module("tensorflow.keras.layers")
    tf.keras.utils.set_random_seed(random_state)
    model = _build_cnn_attention(keras_module, layers_module, data.X_wave_train.shape[1], data.X_tabular_train.shape[1])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    epochs = 1 if smoke_test else 20
    model.fit(
        {"wave_input": data.X_wave_train, "tab_input": data.X_tabular_train},
        data.y_train,
        epochs=epochs,
        batch_size=64,
        validation_split=0.2,
        verbose=0,
    )
    preds = model.predict({"wave_input": data.X_wave_test, "tab_input": data.X_tabular_test}, verbose=0)
    return preds.reshape(-1).astype("float32")


def run_xgboost_cnn(data, random_state: int = 42, smoke_test: bool = False) -> np.ndarray:
    tf = importlib.import_module("tensorflow")
    keras_module = importlib.import_module("tensorflow.keras")
    layers_module = importlib.import_module("tensorflow.keras.layers")
    xgb_module = importlib.import_module("xgboost")
    XGBRegressor = getattr(xgb_module, "XGBRegressor")

    tf.keras.utils.set_random_seed(random_state)

    cnn = _build_wave_cnn(keras_module, layers_module, data.X_wave_train.shape[1])
    cnn.compile(optimizer="adam", loss="mse", metrics=["mae"])
    epochs = 1 if smoke_test else 10
    cnn.fit(data.X_wave_train, data.y_train, epochs=epochs, batch_size=64, validation_split=0.2, verbose=0)
    extractor = tf.keras.Model(cnn.input, cnn.get_layer("wave_embedding").output)
    train_embed = extractor.predict(data.X_wave_train, verbose=0)
    test_embed = extractor.predict(data.X_wave_test, verbose=0)
    X_train = np.hstack([data.X_tabular_train, train_embed])
    X_test = np.hstack([data.X_tabular_test, test_embed])
    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=500,
        learning_rate=0.03,
        max_depth=5,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, data.y_train)
    return model.predict(X_test).astype("float32")


def run_gpr(data, random_state: int = 42, smoke_test: bool = False) -> np.ndarray:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
    from sklearn.preprocessing import StandardScaler

    X_train = np.hstack([data.X_tabular_train, data.X_wave_train_flat])
    X_test = np.hstack([data.X_tabular_test, data.X_wave_test_flat])

    if smoke_test:
        max_rows = 64
    else:
        max_rows = 1200
    if X_train.shape[0] > max_rows:
        rng = np.random.default_rng(random_state)
        keep_idx = rng.choice(X_train.shape[0], size=max_rows, replace=False)
        X_train = X_train[keep_idx]
        y_train = data.y_train[keep_idx]
    else:
        y_train = data.y_train

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-6, 1e1))
    model = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=random_state, n_restarts_optimizer=1)
    model.fit(X_train, y_train)
    return model.predict(X_test).astype("float32")
