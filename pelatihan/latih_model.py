import os, json, argparse
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

UKURAN = 160
KELAS = ["incorrectly_masked_face", "masked_face", "unmasked_face"]
BATCH = 32
EPOCH_TAHAP1 = 5
EPOCH_TAHAP2 = 5
LR_TAHAP1 = 1e-3
LR_TAHAP2 = 1e-5
LAYER_DILATIH = 30


def muat_data(folder, acak):
    return tf.keras.utils.image_dataset_from_directory(
        folder,
        labels="inferred",
        label_mode="categorical",
        class_names=KELAS,
        image_size=(UKURAN, UKURAN),
        batch_size=BATCH,
        shuffle=acak,
        seed=42,
    )


def augmentasi(gambar, label):
    gambar = tf.image.random_flip_left_right(gambar)
    gambar = tf.image.random_brightness(gambar, 0.15 * 255)
    gambar = tf.clip_by_value(gambar, 0.0, 255.0)
    return gambar, label


def praproses(gambar, label):
    return tf.keras.applications.mobilenet_v2.preprocess_input(gambar), label


def bobot_kelas(folder):
    jumlah = [len(os.listdir(os.path.join(folder, k))) for k in KELAS]
    total = sum(jumlah)
    return {i: total / (len(KELAS) * n) for i, n in enumerate(jumlah)}


def bangun_model():
    dasar = tf.keras.applications.MobileNetV2(
        input_shape=(UKURAN, UKURAN, 3), include_top=False, weights="imagenet")
    dasar.trainable = False

    masukan = tf.keras.Input(shape=(UKURAN, UKURAN, 3))
    x = dasar(masukan, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    keluaran = tf.keras.layers.Dense(len(KELAS), activation="softmax")(x)
    return tf.keras.Model(masukan, keluaran), dasar


def main(a):
    train_raw = muat_data(os.path.join(a.data_dir, "train"), True)
    val_raw = muat_data(os.path.join(a.data_dir, "val"), False)
    test_raw = muat_data(os.path.join(a.data_dir, "test"), False)

    train_ds = train_raw.map(augmentasi).map(praproses).prefetch(tf.data.AUTOTUNE)
    val_ds = val_raw.map(praproses).prefetch(tf.data.AUTOTUNE)
    test_ds = test_raw.map(praproses).prefetch(tf.data.AUTOTUNE)

    model, dasar = bangun_model()
    bobot = bobot_kelas(os.path.join(a.data_dir, "train"))
    berhenti = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True)

    # Tahap 1: hanya lapisan atas yang dilatih
    model.compile(optimizer=tf.keras.optimizers.Adam(LR_TAHAP1),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCH_TAHAP1,
              class_weight=bobot, callbacks=[berhenti])

    # Tahap 2: beberapa lapisan akhir ikut dilatih, BatchNorm tetap dibekukan
    dasar.trainable = True
    for layer in dasar.layers[:-LAYER_DILATIH]:
        layer.trainable = False
    for layer in dasar.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(optimizer=tf.keras.optimizers.Adam(LR_TAHAP2),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCH_TAHAP2,
              class_weight=bobot, callbacks=[berhenti])

    # Evaluasi: test set hanya dipakai di sini
    y_true = np.concatenate([np.argmax(y.numpy(), axis=1) for _, y in test_ds])
    y_pred = np.argmax(model.predict(test_ds), axis=1)
    laporan = classification_report(y_true, y_pred, target_names=KELAS, digits=4)
    matriks = confusion_matrix(y_true, y_pred)

    os.makedirs(a.out_dir, exist_ok=True)
    model.save(os.path.join(a.out_dir, "face_mask_model.keras"))
    with open(os.path.join(a.out_dir, "class_names.json"), "w") as f:
        json.dump(KELAS, f)
    with open(os.path.join(a.out_dir, "evaluation_report.txt"), "w") as f:
        f.write(laporan + "\n\nConfusion matrix:\n" + str(matriks) + "\n")
    print(laporan)
    print(matriks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out_dir", required=True)
    main(p.parse_args())