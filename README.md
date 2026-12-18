# facial-emotion-recognition-cnn
CNN-based facial emotion recognition in Python using TensorFlow/Keras and OpenCV with real-time webcam inference.
# My Machine Learning & Deep Learning Projects

A collection of my projects in Computer Vision and Natural Language Processing (NLP).

---

## 1. Facial Emotion Recognition (CNN + OpenCV)

A deep learning project that classifies facial expressions from grayscale images (`48x48`) using a Convolutional Neural Network (CNN) built with TensorFlow/Keras, with real-time emotion detection via webcam using OpenCV.

### Features
- Data preprocessing and augmentation with `ImageDataGenerator` (rescaling, rotation, shift, zoom, horizontal flip, and 80/20 train/validation split).
- 3-block CNN architecture with `Conv2D`, `BatchNormalization`, `MaxPooling2D`, and `Dropout` layers.
- Training visualization (accuracy and loss curves) and evaluation using a classification report and confusion matrix.
- Model saving and loading (`.h5` format).
- Real-time webcam face detection and emotion prediction using OpenCV Haar Cascades.

### Tech Stack
Python | TensorFlow / Keras | OpenCV | NumPy | Matplotlib & Seaborn | Scikit-learn

### How to Run
```bash
pip install tensorflow opencv-python numpy matplotlib seaborn scikit-learn
python "Facial Emotion Recognition Project.py"
```
*(Press `q` to close the webcam window. Make sure your dataset is inside `data/train` and `data/test`, and a `models/` directory exists at `../models/`.)*

---

## 2. AG News Text Classification (PyTorch)

A text classification notebook built with **PyTorch** and **torchtext** to categorize news articles from the `AG_NEWS` dataset into four classes: **World**, **Sports**, **Business**, and **Sci/Tec**.

### Features
- Tokenization and vocabulary building (`basic_english` tokenizer with `<unk>` handling; vocabulary size: `95,811`).
- Custom PyTorch `TextClassificationModel` using `nn.EmbeddingBag` (`embed_dim=64`) and a linear classification layer.
- Training loop with `CrossEntropyLoss`, `SGD` optimizer, gradient clipping, and best-checkpoint saving (`my_model.pth`).
- Loss and accuracy tracking across epochs with dual-axis plotting.
- Sample inference function to classify new news articles.

### Results
- **Epochs:** 10
- **Batch Size:** 64
- **Test Accuracy:** ~81.6% (`0.8161`)

### Tech Stack
Python 3.10 | PyTorch & torchtext | NumPy & Pandas | Matplotlib & Plotly | tqdm

### How to Run
```bash
pip install "numpy<2" torch torchtext torchdata pandas matplotlib plotly scikit-learn tqdm
```
Then open and run `ClassifyingDocument_1.ipynb` in Jupyter Notebook or Google Colab.
````[cite: 1, 2]

---
