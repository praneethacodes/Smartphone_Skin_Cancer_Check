# Smartphone Skin Cancer Check

An AI-powered web application that analyzes skin lesion images and provides a preliminary classification as **Benign** or **Malignant** using a deep learning model.

> This application is for AI-based screening and educational purposes only. It is not a medical diagnosis. Professional medical evaluation is required.

## Project Overview

The project uses **MobileNetV2**, a pretrained convolutional neural network, to classify skin lesion images into two categories:

- Benign
- Malignant

The model is trained using skin lesion image data and integrated into a Flask web application.

## Technologies Used

- Python
- TensorFlow / Keras
- MobileNetV2
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Flask
- HTML
- CSS
- Pillow

## Machine Learning Model

The project uses **MobileNetV2 with transfer learning**.

The training process includes:

1. Dataset loading
2. Metadata processing
3. Benign/Malignant filtering
4. Train-validation split
5. Image preprocessing
6. Data augmentation
7. Balanced training
8. Transfer learning using MobileNetV2
9. Fine-tuning
10. Model evaluation

## Model Performance

Validation results:

- **Validation Accuracy:** 83%
- **Malignant Recall:** 77%
- **Macro F1-Score:** 0.76

### Confusion Matrix

```text
                Predicted
              Benign  Malignant

Actual Benign    1599     284
Actual Malignant  101     330