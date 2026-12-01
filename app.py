from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
import tensorflow as tf
from PIL import Image
import numpy as np
import os


# ==========================================
# FLASK APP
# ==========================================

app = Flask(__name__)


# ==========================================
# SETTINGS
# ==========================================

UPLOAD_FOLDER = "uploads"
MODEL_PATH = "model/skin_model.keras"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ==========================================
# LOAD TRAINED AI MODEL
# ==========================================

print("Loading AI model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("AI model loaded successfully!")


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# ==========================================
# ANALYZE IMAGE
# ==========================================

@app.route(
    "/analyze",
    methods=["POST"]
)
def analyze():

    # Check whether image was uploaded
    if "image" not in request.files:

        return render_template(
            "index.html",
            error="Please select an image."
        )


    image_file = request.files["image"]


    # Check filename
    if image_file.filename == "":

        return render_template(
            "index.html",
            error="Please select an image."
        )


    # ==========================================
    # SAVE UPLOADED IMAGE
    # ==========================================

    filename = secure_filename(
        image_file.filename
    )

    file_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        filename
    )

    image_file.save(
        file_path
    )


    # ==========================================
    # PREPARE IMAGE FOR MODEL
    # ==========================================

    try:

        # Open image
        image = Image.open(
            file_path
        ).convert("RGB")


        # Resize to MobileNetV2 input size
        image = image.resize(
            (160, 160)
        )


        # Convert to NumPy array
        image_array = np.array(
            image,
            dtype=np.float32
        )


        # ==========================================
        # MOBILE NET V2 PREPROCESSING
        # SAME AS TRAINING
        # ==========================================

        image_array = tf.keras.applications.mobilenet_v2.preprocess_input(
            image_array
        )


        # Add batch dimension
        image_array = np.expand_dims(
            image_array,
            axis=0
        )


    except Exception as e:

        return render_template(
            "index.html",
            error=f"Unable to process image: {str(e)}"
        )


    # ==========================================
    # AI PREDICTION
    # ==========================================

    prediction = model.predict(
        image_array,
        verbose=0
    )[0][0]


    # Convert TensorFlow value to Python float
    prediction = float(prediction)


    # ==========================================
    # CLASSIFICATION
    # ==========================================

    # 0 = Benign
    # 1 = Malignant

    if prediction >= 0.5:

        result = "Malignant"

        confidence = prediction * 100

    else:

        result = "Benign"

        confidence = (1 - prediction) * 100


    # ==========================================
    # DISPLAY RESULT
    # ==========================================

    return render_template(
        "index.html",
        result=result,
        confidence=round(
            confidence,
            2
        )
    )


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        debug=True
    )