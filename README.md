# 🧠 CIFAR-10 Image Classification with PyTorch

A Deep Learning project that uses a **Convolutional Neural Network (CNN)** built with PyTorch to classify images into 10 different categories from the CIFAR-10 dataset.

The project covers the complete image classification workflow — from data preprocessing and model training to evaluation and predictions on custom images.

<p align="center">

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-Notebook-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-CIFAR--10-green?style=for-the-badge)

</p>

---

## 📌 Project Overview

Image classification is a computer vision task where a machine learning model learns to identify objects in images.

In this project, I built a CNN from scratch using **PyTorch** to classify images from the CIFAR-10 dataset.

The model learns visual features through convolutional and pooling layers and uses fully connected layers to predict the final image category.

### 🎯 Objectives

- Understand the fundamentals of Convolutional Neural Networks.
- Implement a CNN architecture using PyTorch.
- Learn image preprocessing and normalization.
- Train and evaluate an image classification model.
- Test the trained model on custom PNG images.

---

## 📂 Dataset: CIFAR-10

The model is trained on the CIFAR-10 dataset, which contains 60,000 color images divided into 10 categories.

| Dataset split | Images |
|---|---:|
| Training | 50,000 |
| Testing | 10,000 |
| Total | 60,000 |

**Image dimensions:** 32 × 32 pixels  
**Color channels:** RGB (3 channels)  
**Number of classes:** 10

### Dataset Classes

- ✈️ Airplane
- 🚗 Automobile
- 🐦 Bird
- 🐱 Cat
- 🦌 Deer
- 🐶 Dog
- 🐸 Frog
- 🐴 Horse
- 🚢 Ship
- 🚚 Truck

---

## 🏗️ CNN Architecture

I implemented a custom CNN consisting of three convolutional blocks followed by fully connected layers.

### Architecture Overview

| Layer | Configuration | Output Shape |
|---|---|---|
| Input | RGB Image | 3 × 32 × 32 |
| Conv2D | 32 filters, 3 × 3 | 32 × 32 × 32 |
| BatchNorm + ReLU | Activation | 32 × 32 × 32 |
| MaxPool | 2 × 2 | 32 × 16 × 16 |
| Conv2D | 64 filters, 3 × 3 | 64 × 16 × 16 |
| BatchNorm + ReLU | Activation | 64 × 16 × 16 |
| MaxPool | 2 × 2 | 64 × 8 × 8 |
| Conv2D | 128 filters, 3 × 3 | 128 × 8 × 8 |
| BatchNorm + ReLU | Activation | 128 × 8 × 8 |
| MaxPool | 2 × 2 | 128 × 4 × 4 |
| Flatten | 2048 features | 2048 |
| Fully Connected | 256 neurons | 256 |
| Dropout | 0.5 | 256 |
| Output | 10 neurons | 10 |

### Architecture Flow

```text
Input Image (3 × 32 × 32)
          |
     Conv2D (32)
          |
    BatchNorm + ReLU
          |
       MaxPool
          |
     Conv2D (64)
          |
    BatchNorm + ReLU
          |
       MaxPool
          |
    Conv2D (128)
          |
    BatchNorm + ReLU
          |
       MaxPool
          |
       Flatten
          |
    Dense (256)
          |
      Dropout
          |
    Output (10)
          |
   Predicted Class
```

---

## ⚙️ Data Preprocessing

Image preprocessing is an important part of the training pipeline.

I used `torchvision.transforms.v2` to prepare the images.

### Transformations

- Convert images into PyTorch tensors.
- Convert pixel values into floating-point values between 0 and 1.
- Normalize images using CIFAR-10 channel statistics.
- Apply random cropping and horizontal flipping during training.

### Normalization

```python
mean = (0.4914, 0.4822, 0.4465)

std = (0.2470, 0.2435, 0.2616)
```

Normalization helps standardize the input data and supports stable model training.

---

## 🚀 Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Model | Custom CNN |
| Loss Function | CrossEntropyLoss |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 64 |
| Number of Classes | 10 |
| Dropout | 0.5 |
| Execution Environment | Google Colab |

---

## 📊 Model Evaluation

The model is evaluated using:

- Training and validation accuracy
- Training and validation loss
- Test accuracy
- Precision, Recall and F1-score
- Confusion Matrix

### Results

| Metric | Result |
|---|---|
| Training Accuracy | Add your result |
| Validation Accuracy | Add your result |
| Test Accuracy | Add your result |
| Test Loss | Add your result |

> Replace the placeholders with your actual results after training.

---

## 🖼️ Custom Image Prediction

One of the key features of this project is the ability to test the trained model on images outside the CIFAR-10 dataset.

Using Google Colab's file upload functionality, users can upload their own PNG images and see the model's prediction.

### Prediction Workflow

1. Upload a PNG image from your computer.
2. Convert the image into RGB format.
3. Resize it to 32 × 32 pixels.
4. Apply the same normalization used during training.
5. Pass the image through the trained CNN.
6. Display the predicted class and confidence score.

**Example output:**

```text
Uploaded Image: cat.png

Predicted Class: Cat
Confidence: 92.45%
```

*Example output only — replace it with an actual prediction from your model.*

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning framework |
| Torchvision | Dataset loading and image transformations |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Scikit-learn | Model evaluation |
| Google Colab | Development and GPU training |

---

## 📁 Project Structure

```text
CIFAR-10-Image-Classification/
│
├── CIFAR10_Image_Classification.ipynb
├── README.md
└── assets/
    ├── model_architecture.png
    ├── training_accuracy.png
    ├── training_loss.png
    ├── confusion_matrix.png
    └── prediction_example.png
```

*Adjust the filenames to match your actual repository.*

---

## 💻 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

### 2. Navigate to the project directory

```bash
cd YOUR_REPOSITORY
```

### 3. Install dependencies

```bash
pip install torch torchvision numpy matplotlib scikit-learn pillow
```

### 4. Run the notebook

Open the `.ipynb` notebook in Google Colab or Jupyter Notebook and execute the cells sequentially.

---

## 📚 Key Learnings

Through this project, I explored:

- How Convolutional Neural Networks work.
- How filters extract visual features from images.
- The role of MaxPooling in reducing spatial dimensions.
- Why normalization is important in deep learning.
- How to build and train a CNN using PyTorch.
- How to evaluate classification models.
- How to make predictions on custom images.

---

## 🔮 Future Improvements

- Experiment with deeper CNN architectures.
- Implement learning rate scheduling.
- Compare CNN performance with ResNet.
- Improve generalization through data augmentation.
- Experiment with different optimizers and hyperparameters.
- Deploy the trained model using a simple web interface.

---

## 👨‍💻 Author

**Kamran Ahmad Khan**

Computer Science & AI Student | Interested in Deep Learning, Machine Learning and AI Engineering.

- GitHub: [@Kamran-Khan1](https://github.com/Kamran-Khan1)

---

⭐ If you find this project interesting, consider giving the repository a star!

*Built as part of my journey into Deep Learning and Computer Vision.*
