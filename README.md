# 🧠 Fake Image Detection System

A deep learning-based application that detects whether an image is **REAL** or **FAKE** using a pre-trained CNN model (EfficientNet).

---

## 🚀 Project Overview

This project uses **transfer learning** with EfficientNet to classify images into:

* ✅ Real Images
* ❌ Fake Images

It includes:

* Model training pipeline
* Image prediction script
* (Optional) Streamlit web app for UI

---

## 🛠️ Tech Stack

* Python 🐍
* TensorFlow / Keras
* EfficientNetB0
* NumPy
* PIL (Python Imaging Library)
* Streamlit (for web app)

---

## 📂 Project Structure

```
fake-image-detector/
│
├── dataset/
│   ├── train/
│   │   ├── real/
│   │   └── fake/
│   ├── valid/
│       ├── real/
│       └── fake/
│
├── train.py        # Model training script
├── predict.py      # Terminal-based prediction
├── app.py          # Streamlit app (optional)
├── model.keras     # Trained model
└── README.md
```

---

## ⚙️ Installation

### 1. Clone the repository

```
git clone https://github.com/Samhita-Puranam06/fake-image-detector.git
cd fake-image-detector
```

### 2. Create virtual environment (optional but recommended)

```
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```
pip install -r requirements.txt
```

---

## 🧠 Model Training

Run the training script:

```
python train.py
```

This will:

* Load dataset
* Train the model in two phases
* Save the trained model as `model.keras`

---

## 🔍 Prediction (Terminal)

Run:

```
python predict.py
```

Then enter image path:

```
Enter image path: sample.jpg
```

Output:

```
✅ This is a REAL image
Confidence: 0.78
```

---

## 🌐 Run Web App (Optional)

```
streamlit run app.py
```

Then open:

```
http://localhost:8501
```

---

## 📊 Model Details

* Base Model: EfficientNetB0 (pre-trained on ImageNet)
* Input Size: 128x128
* Loss Function: Binary Crossentropy
* Optimizer: Adam
* Transfer Learning + Fine-tuning

---

## ⚠️ Limitations

* Model accuracy depends heavily on dataset quality
* Small datasets may lead to lower accuracy (~50–60%)
* Works best on consistent image types (e.g., faces only)

---

## 🚀 Future Improvements

* Improve dataset quality and size
* Add Grad-CAM for explainability
* Deploy as a web application
* Optimize for real-time detection

---

## 🤝 Contributing

Feel free to fork this repo and improve it!

---

## 📜 License

This project is open-source and available under the MIT License.

---

## 👩‍💻 Author

Samhita Puranam

---
