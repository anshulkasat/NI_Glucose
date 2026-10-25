import tensorflow as tf
from tensorflow.keras import layers, Model


def build_cnn_branch(input_shape=(10000, 1), config=None):
    inp = layers.Input(shape=input_shape, name="ppg_input")
    x = layers.Conv1D(64, 15, strides=2, padding="same", activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(128, 9, strides=2, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(256, 7, strides=2, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(256, 5, strides=2, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(128, 3, strides=1, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(config.get("cnn_dropout", 0.3) if config else 0.3)(x)
    return Model(inp, x, name="cnn_branch")


def build_dense_branch(input_dim, config=None):
    inp = layers.Input(shape=(input_dim,), name="tabular_input")
    x = layers.BatchNormalization()(inp)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(config.get("dense_dropout", 0.2) if config else 0.2)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(config.get("dense_dropout", 0.2) if config else 0.2)(x)
    x = layers.Dense(64, activation="relu")(x)
    return Model(inp, x, name="dense_branch")


def build_fusion_model(ppg_input_shape=(10000, 1), tabular_input_dim=32, config=None):
    cnn = build_cnn_branch(ppg_input_shape, config)
    dense = build_dense_branch(tabular_input_dim, config)
    merged = layers.concatenate([cnn.output, dense.output], name="fusion_concat")
    x = layers.Dense(256, activation="relu")(merged)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(config.get("fusion_dropout", 0.3) if config else 0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(config.get("fusion_dropout", 0.2) if config else 0.2)(x)
    out = layers.Dense(1, activation="linear", dtype="float32", name="glucose_prediction")(x)
    return Model(inputs=[cnn.input, dense.input], outputs=out, name="fusion_model")


def compile_model(model, config=None):
    lr = config.get("learning_rate", 1e-3) if config else 1e-3
    beta_1 = config.get("optimizer_beta_1", 0.9) if config else 0.9
    beta_2 = config.get("optimizer_beta_2", 0.999) if config else 0.999
    huber = tf.keras.losses.Huber(delta=config.get("huber_delta", 10.0) if config else 10.0)
    opt = tf.keras.optimizers.Adam(learning_rate=lr, beta_1=beta_1, beta_2=beta_2)
    model.compile(optimizer=opt, loss=huber, metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae"), tf.keras.metrics.RootMeanSquaredError(name="rmse")])
    return model

