# Pytorch Grad-CAM Visualization 🧠🔍

![Model Output](model-output.png)

An Explainable AI (XAI) project that implements **Gradient-weighted Class Activation Mapping (Grad-CAM)** to visualize and interpret the decision-making process of Convolutional Neural Networks (CNNs).

## 📌 Overview
Deep Learning models are often criticized for being "black boxes." This project breaks that box by generating heatmaps that highlight the specific regions of an image a model focuses on before making a classification. 

While this demo uses a vegetable dataset (Cucumber, Eggplant, Mushroom), the underlying technique is a cornerstone of **Medical AI**, where understanding *why* a model identifies a pathology is just as critical as the identification itself.

## ✨ Features
- **Custom CNN Architecture:** Built from scratch using PyTorch.
- **Grad-CAM Integration:** Hook-based implementation to extract gradients and activations.
- **Interactive Streamlit App:** Upload your own images and see the model's focus in real-time.
- **Advanced Augmentation:** Optimized using the `Albumentations` library for robust training.

## 🛠️ Tech Stack
- **Framework:** PyTorch
- **Deployment:** Streamlit
- **Image Processing:** OpenCV, PIL
- **Data Augmentation:** Albumentations
- **Language:** Python 3.x

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone [https://github.com/Nauman123-coder/Pytorch-GradCAM-Vizualization.git](https://github.com/Nauman123-coder/Pytorch-GradCAM-Vizualization.git)
cd Pytorch-GradCAM-Vizualization
