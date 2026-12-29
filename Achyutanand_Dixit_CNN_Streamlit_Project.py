"""
Minor Project: CNN Image Classification (MNIST) + Streamlit Digit Recogniser"""

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from streamlit.runtime import exists as running_in_streamlit


# ============================================================
# PART A: CNN IMAGE CLASSIFICATION
# ============================================================
def run_cnn():
    from tensorflow import keras
    from tensorflow.keras import layers

    keras.utils.set_random_seed(42)

    # 1. Load the data and look at it
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    print("Training images:", x_train.shape)
    print("Test images:", x_test.shape)
    print("Classes:", np.unique(y_train))

    # Show 10 sample images
    plt.figure(figsize=(10, 4))
    for i in range(10):
        plt.subplot(2, 5, i + 1)
        plt.imshow(x_train[i], cmap="gray")
        plt.title(f"Label: {y_train[i]}")
        plt.axis("off")
    plt.savefig("sample_images.png")
    plt.show()

    # 2. Preprocess: scale pixels to 0-1, add channel, one-hot labels
    x_train = x_train.reshape(-1, 28, 28, 1) / 255.0
    x_test = x_test.reshape(-1, 28, 28, 1) / 255.0
    y_train_cat = keras.utils.to_categorical(y_train, 10)
    y_test_cat = keras.utils.to_categorical(y_test, 10)

    # 3. Build the CNN
    model = keras.Sequential([
        keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(10, activation="softmax"),
    ])
    model.summary()
    model.compile(optimizer="adam", loss="categorical_crossentropy",
                  metrics=["accuracy"])

    # Train (10% of training data is kept for validation)
    history = model.fit(x_train, y_train_cat, epochs=5, batch_size=64,
                        validation_split=0.1)

    model.save("mnist_cnn.keras")

    # Accuracy and loss graphs
    for metric in ["accuracy", "loss"]:
        plt.figure()
        plt.plot(history.history[metric], label="Training")
        plt.plot(history.history["val_" + metric], label="Validation")
        plt.title("Training and validation " + metric)
        plt.xlabel("Epoch (starting from 0)")
        plt.ylabel(metric)
        plt.legend()
        plt.savefig(metric + ".png")
        plt.show()

    # 4. Evaluate on test data
    test_loss, test_acc = model.evaluate(x_test, y_test_cat)
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Test loss: {test_loss:.4f}")

    # 5. Correct and incorrect predictions
    y_pred = np.argmax(model.predict(x_test), axis=1)
    show_predictions(x_test, y_test, y_pred,
                     np.where(y_pred == y_test)[0], "correct_predictions.png")
    show_predictions(x_test, y_test, y_pred,
                     np.where(y_pred != y_test)[0], "wrong_predictions.png")


def show_predictions(images, actual, predicted, indexes, filename):
    plt.figure(figsize=(10, 3))
    for n, i in enumerate(indexes[:5]):
        plt.subplot(1, 5, n + 1)
        plt.imshow(images[i].reshape(28, 28), cmap="gray")
        plt.title(f"Actual {actual[i]}, Pred {predicted[i]}")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()


# ============================================================
# PART B: STREAMLIT APP - STUDENT MARKS CALCULATOR
# ============================================================
# PART B: STREAMLIT APP - HANDWRITTEN DIGIT RECOGNISER
def prepare_image(file):
    """Turn an uploaded photo into an MNIST-style 28x28 image."""
    from PIL import Image, ImageOps

    img = ImageOps.exif_transpose(Image.open(file)).convert("L")
    a = np.array(img).astype(float)
    if a.mean() > 127:          # MNIST has white digits on black
        a = 255 - a
    a = a - np.median(a)        # remove the background shade
    a[a < 50] = 0
    if a.max() == 0:
        return None             # blank image

    rows, cols = np.nonzero(a)  # crop around the digit
    a = a[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    digit = Image.fromarray((a / a.max() * 255).astype(np.uint8))
    digit.thumbnail((20, 20))
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(digit, ((28 - digit.width) // 2, (28 - digit.height) // 2))
    return np.array(canvas) / 255.0


def run_app():
    import os
    from tensorflow import keras

    st.title("Handwritten Digit Recogniser")
    st.write("Write one digit (0-9) with a dark pen on plain white paper, "
             "take a close photo and upload it.")

    if not os.path.exists("mnist_cnn.keras"):
        st.error("Model not found. First run: python project.py")
        return

    file = st.file_uploader("Upload image", type=["png", "jpg", "jpeg"])
    if file is None:
        return

    try:
        image = prepare_image(file)
    except OSError:
        st.error("This file is not a valid image.")
        return
    if image is None:
        st.error("No digit found. Try a clearer photo.")
        return

    model = keras.models.load_model("mnist_cnn.keras")
    probs = model.predict(image.reshape(1, 28, 28, 1))[0]

    col1, col2 = st.columns(2)
    col1.image(file, caption="Your image", width=200)
    col2.image(image, caption="What the CNN sees", width=200)
    st.success(f"Predicted digit: {probs.argmax()} "
               f"({probs.max() * 100:.1f}% confidence)")
    st.bar_chart({"Probability": probs})


# ============================================================
# MAIN
# ============================================================
if running_in_streamlit():
    run_app()
else:
    run_cnn()