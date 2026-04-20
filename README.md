# 🛣️ Road Type Classification System

## 📌 Overview

This project is a deep learning–based image classification system designed to identify different types of road conditions using computer vision. It helps in detecting road categories such as:

* Blocked roads
* Clean roads
* High traffic areas
* Potholes

The system can be integrated into smart transportation, autonomous navigation, and assistive technologies.

---

## 🚀 Features

* Image classification using Convolutional Neural Networks (CNN)
* Real-time prediction support
* Dataset pipeline using TensorFlow
* Image preprocessing and augmentation
* Supports batch processing of images
* Easy integration with APIs (FastAPI ready)

---

## 🧠 Model Architecture

The model is built using TensorFlow/Keras Sequential API and includes:

* Image resizing and normalization
* Data augmentation
* Convolutional layers (Conv2D)
* MaxPooling layers
* Fully connected dense layers
* Softmax output layer for multi-class classification

---

## 🗂️ Project Structure

```
project/
│
├── myData/                 # Dataset directory
│   ├── block/
│   ├── clean/
│   ├── high_traffic/
│   └── pothole/
│
├── model/
│   └── m1.keras            # Trained model
│
├── captured_images/        # Test images
├── main.py                 # Prediction script
├── api.py                  # FastAPI backend
├── Road_type.ipynb         # Training notebook
└── README.md
```

---

## ⚙️ Installation

Install required dependencies:

```bash
pip install tensorflow opencv-python numpy matplotlib fastapi uvicorn pillow
```

Optional:

```bash
pip install cvzone gtts pygame ultralytics
```

---

## 📊 Dataset Loading

```python
import tensorflow as tf

dataset = tf.keras.preprocessing.image_dataset_from_directory(
    "myData",
    shuffle=True,
    image_size=(224, 224),
    batch_size=32
)
```

---

## 🏋️ Model Training

Run the Jupyter Notebook:

```
Road_type.ipynb
```

This includes:

* Data preprocessing
* Model building
* Training and validation
* Saving the model

---

## 🔍 Prediction Example

```python
import cv2
import numpy as np
import tensorflow as tf

MODEL = tf.keras.models.load_model("m1.keras")
CLASS_NAMES = ['block', 'clean', 'high_traffic', 'pothole']

img = cv2.imread("test.jpg")
img = cv2.resize(img, (224, 224))
img_batch = np.expand_dims(img, axis=0)

prediction = MODEL.predict(img_batch)
predicted_class = CLASS_NAMES[np.argmax(prediction[0])]

print("Prediction:", predicted_class)
```

---

## 🌐 API Deployment (FastAPI)

Run the API server:

```bash
uvicorn api:app --reload
```

Test endpoint:

```
http://127.0.0.1:8000/ping
```

---

## 📈 Future Improvements

* Add unknown class detection
* Improve model accuracy with larger dataset
* Deploy to cloud (AWS / Azure)
* Mobile app integration
* Real-time video analysis

---


