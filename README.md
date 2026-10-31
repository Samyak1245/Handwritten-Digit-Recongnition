# Handwritten Digit Recognizer

A real-time handwritten digit recognition web app built using a **Convolutional Neural Network (CNN)** trained on the **MNIST dataset** (70,000 handwritten digit images).


> **Project:** AIML Summer Internship — Codec Technologies  
> **Author:** Samyak Pusate | YCCE Nagpur, Computer Technology

---

## Demo

Draw any digit (0–9) on the canvas → Click **Predict** → CNN returns digit + confidence + class probabilities in real time.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Model | TensorFlow / Keras (CNN) |
| Backend | Flask (Python) |
| Frontend | HTML, CSS, Vanilla JS |
| Dataset | MNIST (60K train, 10K test) |

---

## CNN Architecture

```
Input (28×28×1)
  → Conv2D(32, 3×3) + BN + ReLU + MaxPool + Dropout(0.25)
  → Conv2D(64, 3×3) + BN + ReLU + MaxPool + Dropout(0.25)
  → Flatten
  → Dense(128) + BN + ReLU + Dropout(0.5)
  → Dense(10, softmax)
```

**Achieved Test Accuracy: ~99.2%**

---

## Project Structure

```
digit-recognizer/
├── train_model.py         # CNN training script
├── app.py                 # Flask backend
├── templates/
│   └── index.html         # Interactive frontend
├── requirements.txt
├── mnist_cnn_model.keras  # Saved model (generated after training)
└── training_history.png   # Accuracy/Loss plots (generated after training)
```

---

## Setup & Run

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/handwritten-digit-recognizer.git
cd handwritten-digit-recognizer
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the model
```bash
python train_model.py
```
This downloads MNIST automatically, trains the CNN (~5 min on CPU), saves `mnist_cnn_model.keras`, and plots training curves.

### 4. Launch the web app
```bash
python app.py
```
Open **http://localhost:5000** in your browser.

---

## How It Works

1. **Preprocessing:** Canvas drawing (280×280) is sent as base64 PNG to Flask backend.
2. **Resize:** Image is inverted (white digit on black → black digit on white for MNIST format) and resized to 28×28.
3. **Inference:** CNN predicts softmax probabilities for all 10 digits.
4. **Response:** Top prediction + confidence + all class probabilities returned as JSON.

---

## Key Concepts Covered

- Convolutional Neural Networks (CNN)
- Batch Normalization & Dropout (regularization)
- MNIST dataset preprocessing
- Model saving & loading (Keras `.keras` format)
- REST API with Flask
- Canvas-based image capture in browser

---

