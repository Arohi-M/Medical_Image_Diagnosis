# Medical Image Diagnosis

This project is a CNN-based deep learning model that detects pneumonia from Chest X-ray images using TensorFlow and Keras.

The main aim of this project is to classify a Chest X-ray image as either **Normal** or **Pneumonia**.

---

## Project Overview
This project is developed to detect pneumonia from Chest X-ray images using a Convolutional Neural Network (CNN). The model classifies an X-ray image into one of two categories: Normal or Pneumonia.
---

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy

---

## Dataset

The project uses the Chest X-ray dataset containing two classes:

- NORMAL
- PNEUMONIA

The dataset is not uploaded because it is large in size.

---

## Model

The model is built using a Convolutional Neural Network (CNN).

It contains multiple convolution and pooling layers followed by dense layers for binary classification.

The model is trained using the Adam optimizer and Binary Crossentropy loss function.

---

## How to Run

1. Download or clone this repository.

2. Install all required libraries using:

pip install -r requirements.txt

3. Train the model using:

python -m src.train

4. After training, run the prediction file:

python -m src.predict

5. The output will show whether the Chest X-ray image is **NORMAL** or **PNEUMONIA**.

## Note

The trained model file (`.keras`) and the dataset are not uploaded to GitHub because of their large size.

## Author

Aarohi Mishra

B.Tech CSE (AI & ML)

This project was developed as a mini project for learning CNN and medical image classification.
