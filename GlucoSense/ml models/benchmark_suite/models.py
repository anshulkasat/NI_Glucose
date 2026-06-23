from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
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


# ---------------------------------------------------------------------------
# Tree-based models
# ---------------------------------------------------------------------------

def run_random_forest(data, random_state: int = 42, smoke_test: bool = False) -> np.ndarray:
    X_train = np.hstack([data.X_tabular_train, data.X_wave_train_flat])
    X_test = np.hstack([data.X_tabular_test, data.X_wave_test_flat])
    if smoke_test:
        X_train, y_train = _smoke_subset(X_train, data.y_train, max_rows=128)
    else:
        y_train = data.y_train
    model = RandomForestRegressor(
        # FIX #4: added max_depth, min_samples_leaf, min_samples_split to prevent
        # unbounded tree growth and overfitting on ~4 250-row training set.
        n_estimators=30 if smoke_test else 500,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=5,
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

    # FIX #8: early stopping — split off 15 % of training rows as eval set so
    # the model stops as soon as validation rmse stops improving (50-round window).
    # FIX: added reg_alpha=0.1 for L1 regularisation on the high-dimensional
    # waveform-flat feature block.
    n_val = max(1, int(len(X_train) * 0.15))
    X_tr, X_val = X_train[:-n_val], X_train[-n_val:]
    y_tr, y_val = y_train[:-n_val], y_train[-n_val:]

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=30 if smoke_test else 600,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=random_state,
        n_jobs=-1,
        early_stopping_rounds=50,
        eval_metric="rmse",
    )
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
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

    # FIX #7: reduced n_estimators from 800 → 600 (rule of thumb: 1/lr * 20 = 667).
    # FIX #8: added early_stopping via callbacks so training halts as soon as
    # val loss plateaus (50-round window).
    # FIX: num_leaves reduced from 64 → 31; with ~4 250 training rows, 64 leaves
    # risks overfitting (rule of thumb: num_leaves ≤ n_samples / 100 ≈ 42).
    n_val = max(1, int(len(X_train) * 0.15))
    X_tr, X_val = X_train[:-n_val], X_train[-n_val:]
    y_tr, y_val = y_train[:-n_val], y_train[-n_val:]

    callbacks = [lgbm_module.early_stopping(stopping_rounds=50, verbose=False),
                 lgbm_module.log_evaluation(period=-1)]

    model = LGBMRegressor(
        n_estimators=30 if smoke_test else 600,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=25,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=callbacks)
    return model.predict(X_test).astype("float32")


def run_svr(data, random_state: int = 42, smoke_test: bool = False) -> np.ndarray:
    X_train = np.hstack([data.X_tabular_train, data.X_wave_train_flat])
    X_test = np.hstack([data.X_tabular_test, data.X_wave_test_flat])
    if smoke_test:
        X_train, y_train = _smoke_subset(X_train, data.y_train, max_rows=32)
    else:
        y_train = data.y_train

    # FIX #2: StandardScaler is critical — SVR with rbf kernel is highly sensitive
    # to feature scale; unscaled 10 000-sample flat waveform would dominate entirely.
    # FIX: epsilon raised from 0.1 → 3.0 — glucose range is 15–481 mg/dL so a 0.1
    # insensitive tube is meaninglessly tight.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = SVR(kernel="rbf", C=10.0, epsilon=3.0, gamma="scale")
    model.fit(X_train, y_train)
    return model.predict(X_test).astype("float32")


def run_mlp(data, random_state: int = 42, smoke_test: bool = False) -> np.ndarray:
    X_train = np.hstack([data.X_tabular_train, data.X_wave_train_flat])
    X_test = np.hstack([data.X_tabular_test, data.X_wave_test_flat])
    if smoke_test:
        X_train, y_train = _smoke_subset(X_train, data.y_train, max_rows=32)
    else:
        y_train = data.y_train

    # FIX #3: StandardScaler — MLPRegressor (gradient descent) converges far
    # slower and often to worse optima on unscaled inputs.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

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


# ---------------------------------------------------------------------------
# Shared CNN backbone (identical to DeepFusion CNN branch)
# ---------------------------------------------------------------------------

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


def _make_early_stopping(keras_module, patience: int = 10):
    """Return EarlyStopping callback — the correct approach for DL benchmarking.

    Rather than fixing a rigid epoch count, we set a large ceiling (100) and let
    the model stop as soon as val_loss stops improving for `patience` epochs.
    This ensures every DL model trains to its own natural convergence point and
    restores the best weights automatically (equivalent to free model selection).
    """
    EarlyStopping = getattr(keras_module.callbacks, "EarlyStopping")
    return EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
        verbose=0,
    )


# ---------------------------------------------------------------------------
# Deep learning benchmark models
# ---------------------------------------------------------------------------

def run_wave_cnn(data, random_state: int = 42, smoke_test: bool = False, callbacks=None) -> np.ndarray:
    tf = importlib.import_module("tensorflow")
    keras_module = importlib.import_module("tensorflow.keras")
    layers_module = importlib.import_module("tensorflow.keras.layers")

    tf.keras.utils.set_random_seed(random_state)
    model = _build_wave_cnn(keras_module, layers_module, data.X_wave_train.shape[1])
    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae", tf.keras.metrics.RootMeanSquaredError(name="rmse")],
    )

    # FIX #1 (epochs): Set a large ceiling and let EarlyStopping decide when to stop.
    # patience=10 means training halts after 10 consecutive epochs with no val_loss
    # improvement and restores the best weights — identical strategy to main model.
    epochs = 3 if smoke_test else 100
    fit_callbacks = list(callbacks or [])
    if not smoke_test:
        fit_callbacks.append(_make_early_stopping(keras_module, patience=10))
    model.fit(
        data.X_wave_train, data.y_train,
        epochs=epochs,
        batch_size=64,
        validation_split=0.2,
        callbacks=fit_callbacks,
        verbose=0,
    )
    return model.predict(data.X_wave_test, verbose=0).reshape(-1).astype("float32")


def _build_cnn_lstm(keras_module, layers_module, timesteps: int, physio_features: int):
    """CNN (PPG branch) + Dense (tabular branch) fusion model.

    FIX #5: The previous implementation fed tabular features into an LSTM with
    sequence length 1 — `Input(shape=(1, physio_features))`.  An LSTM over a
    single timestep is mathematically equivalent to a Dense layer but carries 4×
    the parameters and introduces misleading architecture labelling.

    Fix: tabular branch now uses a proper Dense stack (matching the DeepFusion
    dense branch design) while the CNN branch retains its sequential structure.
    The model is still a valid 'CNN + learned tabular embedding' architecture and
    is meaningfully different from run_cnn_attention.
    """
    Model = getattr(keras_module, "Model")
    Input = getattr(layers_module, "Input")
    Conv1D = getattr(layers_module, "Conv1D")
    MaxPooling1D = getattr(layers_module, "MaxPooling1D")
    BatchNormalization = getattr(layers_module, "BatchNormalization")
    Dense = getattr(layers_module, "Dense")
    Dropout = getattr(layers_module, "Dropout")
    concatenate = getattr(layers_module, "concatenate")

    # PPG waveform branch — CNN
    ppg_input = Input(shape=(timesteps, 1), name="ppg_input")
    cnn_out = Conv1D(filters=64, kernel_size=10, activation="relu", padding="same")(ppg_input)
    cnn_out = BatchNormalization()(cnn_out)
    cnn_out = MaxPooling1D(pool_size=4)(cnn_out)
    cnn_out = Conv1D(filters=128, kernel_size=10, activation="relu", padding="same")(cnn_out)
    cnn_out = BatchNormalization()(cnn_out)
    cnn_out = MaxPooling1D(pool_size=4)(cnn_out)
    cnn_out = Conv1D(filters=64, kernel_size=5, activation="relu", padding="same")(cnn_out)
    cnn_out = BatchNormalization()(cnn_out)

    # Flatten and project
    from tensorflow.keras.layers import GlobalAveragePooling1D
    cnn_out = GlobalAveragePooling1D()(cnn_out)
    cnn_out = Dense(128, activation="relu")(cnn_out)
    cnn_out = Dropout(0.3)(cnn_out)

    # Tabular branch — Dense stack (replaces the erroneous single-step LSTM)
    physio_input = Input(shape=(physio_features,), name="physio_input")
    tab_out = BatchNormalization()(physio_input)
    tab_out = Dense(64, activation="relu")(tab_out)
    tab_out = Dropout(0.2)(tab_out)
    tab_out = Dense(32, activation="relu")(tab_out)

    # Fusion
    merged = concatenate([cnn_out, tab_out])
    merged = Dense(64, activation="relu")(merged)
    merged = Dropout(0.2)(merged)
    final_output = Dense(1, activation="linear", name="glucose_prediction")(merged)
    return Model(inputs=[ppg_input, physio_input], outputs=final_output, name="cnn_dense_fusion")


def run_cnn_lstm(data, random_state: int = 42, smoke_test: bool = False, callbacks=None) -> np.ndarray:
    tf = importlib.import_module("tensorflow")
    keras_module = importlib.import_module("tensorflow.keras")
    layers_module = importlib.import_module("tensorflow.keras.layers")
    tf.keras.utils.set_random_seed(random_state)
    model = _build_cnn_lstm(
        keras_module, layers_module,
        data.X_wave_train.shape[1],
        data.X_tabular_train.shape[1],
    )
    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae", tf.keras.metrics.RootMeanSquaredError(name="rmse")],
    )

    # FIX #1 (epochs): large ceiling + EarlyStopping(patience=10)
    epochs = 3 if smoke_test else 100
    fit_callbacks = list(callbacks or [])
    if not smoke_test:
        fit_callbacks.append(_make_early_stopping(keras_module, patience=10))
    model.fit(
        # FIX #5: tabular input is now flat (physio_features,) not (1, physio_features)
        {"ppg_input": data.X_wave_train, "physio_input": data.X_tabular_train},
        data.y_train,
        epochs=epochs,
        batch_size=64,
        validation_split=0.2,
        callbacks=fit_callbacks,
        verbose=0,
    )
    preds = model.predict(
        {"ppg_input": data.X_wave_test, "physio_input": data.X_tabular_test},
        verbose=0,
    )
    return preds.reshape(-1).astype("float32")


def _build_cnn_attention(keras_module, layers_module, timesteps: int, tabular_dim: int):
    """CNN + Multi-Head Attention fusion.

    FIX #6: Previous backbone had only 2 Conv1D layers with 32 filters — far too
    shallow to compete with the main DeepFusion model (5 layers, up to 256 filters).
    The backbone now mirrors the main CNN branch: 5 strided Conv1D layers with
    BatchNorm, up to 256 filters.  The attention block sits on top of the encoded
    sequence before GlobalAveragePooling, giving it richer feature maps to attend to.
    """
    Model = getattr(keras_module, "Model")
    Add = getattr(layers_module, "Add")
    Concatenate = getattr(layers_module, "Concatenate")
    Conv1D = getattr(layers_module, "Conv1D")
    BatchNormalization = getattr(layers_module, "BatchNormalization")
    Dense = getattr(layers_module, "Dense")
    Dropout = getattr(layers_module, "Dropout")
    GlobalAveragePooling1D = getattr(layers_module, "GlobalAveragePooling1D")
    Input = getattr(layers_module, "Input")
    LayerNormalization = getattr(layers_module, "LayerNormalization")
    MultiHeadAttention = getattr(layers_module, "MultiHeadAttention")

    # --- Upgraded CNN backbone (5 strided layers, matches DeepFusion CNN branch) ---
    wave_input = Input(shape=(timesteps, 1), name="wave_input")
    x = Conv1D(64, 15, strides=2, padding="same", activation="relu")(wave_input)
    x = BatchNormalization()(x)
    x = Conv1D(128, 9, strides=2, padding="same", activation="relu")(x)
    x = BatchNormalization()(x)
    x = Conv1D(256, 7, strides=2, padding="same", activation="relu")(x)
    x = BatchNormalization()(x)
    x = Conv1D(256, 5, strides=2, padding="same", activation="relu")(x)
    x = BatchNormalization()(x)
    x = Conv1D(128, 3, strides=1, padding="same", activation="relu")(x)
    x = BatchNormalization()(x)

    # --- Multi-Head Attention on top of richer feature maps ---
    # FIX #6: upgraded from num_heads=2/key_dim=16 → num_heads=4/key_dim=32
    attn_out = MultiHeadAttention(num_heads=4, key_dim=32, dropout=0.1)(x, x)
    x = Add()([x, attn_out])
    x = LayerNormalization()(x)
    x = Dropout(0.3)(x)
    wave_vec = GlobalAveragePooling1D()(x)
    wave_vec = Dense(256, activation="relu")(wave_vec)
    wave_vec = Dropout(0.3)(wave_vec)

    # --- Tabular branch ---
    tab_input = Input(shape=(tabular_dim,), name="tab_input")
    tab_vec = BatchNormalization()(tab_input)
    tab_vec = Dense(128, activation="relu")(tab_vec)
    tab_vec = Dropout(0.2)(tab_vec)
    tab_vec = Dense(64, activation="relu")(tab_vec)

    # --- Fusion ---
    merged = Concatenate()([wave_vec, tab_vec])
    merged = Dense(128, activation="relu")(merged)
    merged = Dropout(0.2)(merged)
    merged = Dense(64, activation="relu")(merged)
    output = Dense(1, activation="linear", name="glucose_output")(merged)
    return Model(inputs=[wave_input, tab_input], outputs=output, name="cnn_attention_fusion")


def run_cnn_attention(data, random_state: int = 42, smoke_test: bool = False, callbacks=None) -> np.ndarray:
    tf = importlib.import_module("tensorflow")
    keras_module = importlib.import_module("tensorflow.keras")
    layers_module = importlib.import_module("tensorflow.keras.layers")
    tf.keras.utils.set_random_seed(random_state)
    model = _build_cnn_attention(
        keras_module, layers_module,
        data.X_wave_train.shape[1],
        data.X_tabular_train.shape[1],
    )
    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae", tf.keras.metrics.RootMeanSquaredError(name="rmse")],
    )

    # FIX #1 (epochs): large ceiling + EarlyStopping(patience=10)
    epochs = 3 if smoke_test else 100
    fit_callbacks = list(callbacks or [])
    if not smoke_test:
        fit_callbacks.append(_make_early_stopping(keras_module, patience=10))
    model.fit(
        {"wave_input": data.X_wave_train, "tab_input": data.X_tabular_train},
        data.y_train,
        epochs=epochs,
        batch_size=64,
        validation_split=0.2,
        callbacks=fit_callbacks,
        verbose=0,
    )
    preds = model.predict(
        {"wave_input": data.X_wave_test, "tab_input": data.X_tabular_test},
        verbose=0,
    )
    return preds.reshape(-1).astype("float32")


def run_xgboost_cnn(data, random_state: int = 42, smoke_test: bool = False, callbacks=None) -> np.ndarray:
    tf = importlib.import_module("tensorflow")
    keras_module = importlib.import_module("tensorflow.keras")
    layers_module = importlib.import_module("tensorflow.keras.layers")
    xgb_module = importlib.import_module("xgboost")
    XGBRegressor = getattr(xgb_module, "XGBRegressor")

    tf.keras.utils.set_random_seed(random_state)

    # FIX #10: use Huber loss (delta=10.0) to match the main DeepFusion CNN branch
    # training objective — MSE made the extracted embeddings inconsistent with the
    # loss surface the main model optimises.
    huber_loss = tf.keras.losses.Huber(delta=10.0)
    cnn = _build_wave_cnn(keras_module, layers_module, data.X_wave_train.shape[1])
    cnn.compile(
        optimizer="adam",
        loss=huber_loss,
        metrics=["mae", tf.keras.metrics.RootMeanSquaredError(name="rmse")],
    )

    # FIX #1 (epochs): large ceiling + EarlyStopping(patience=10)
    epochs = 3 if smoke_test else 100
    fit_callbacks = list(callbacks or [])
    if not smoke_test:
        fit_callbacks.append(_make_early_stopping(keras_module, patience=10))
    cnn.fit(
        data.X_wave_train, data.y_train,
        epochs=epochs,
        batch_size=64,
        validation_split=0.2,
        callbacks=fit_callbacks,
        verbose=0,
    )

    extractor = tf.keras.Model(cnn.input, cnn.get_layer("wave_embedding").output)
    train_embed = extractor.predict(data.X_wave_train, verbose=0)
    test_embed = extractor.predict(data.X_wave_test, verbose=0)
    X_train = np.hstack([data.X_tabular_train, train_embed])
    X_test = np.hstack([data.X_tabular_test, test_embed])

    # FIX #8: early stopping on XGBoost stage as well
    n_val = max(1, int(len(X_train) * 0.15))
    X_tr, X_val = X_train[:-n_val], X_train[-n_val:]
    y_tr, y_val = data.y_train[:-n_val], data.y_train[-n_val:]

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=500,
        learning_rate=0.03,
        max_depth=5,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.1,
        random_state=random_state,
        n_jobs=-1,
        early_stopping_rounds=50,
        eval_metric="rmse",
    )
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    return model.predict(X_test).astype("float32")


def run_gpr(data, random_state: int = 42, smoke_test: bool = False) -> np.ndarray:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

    # FIX #9: GPR uses ONLY tabular features — the flat waveform block is 10 000-dim.
    # An RBF kernel in 10 000+ dimensions is mathematically degenerate: all pairwise
    # distances converge to the same value (concentration-of-measure), making the
    # kernel matrix nearly rank-1 and the GP useless.  Tabular features (age, BMI,
    # HR, SpO2, HRV, etc.) are the meaningful signal for GPR.
    X_train = data.X_tabular_train.copy()
    X_test = data.X_tabular_test.copy()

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

    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
        + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-6, 1e1))
    )
    # FIX #11: n_restarts_optimizer raised from 1 → 3 to reduce kernel
    # hyperparameter local-optima sensitivity (still fast on tabular-only input).
    model = GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        random_state=random_state,
        n_restarts_optimizer=3,
    )
    model.fit(X_train, y_train)
    return model.predict(X_test).astype("float32")
