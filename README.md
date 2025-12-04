<h1 align="center">E-Commerce Multimodal Price Prediction</h1>

<p align="center">
  <img src="https://img.shields.io/github/last-commit/Arka-Dutta-28/ecommerce-product-price-prediction?style=for-the-badge" alt="last commit">
  <img src="https://img.shields.io/badge/Hackathon-Amazon%20ML%20Challenge%202024-orange?style=for-the-badge" alt="Amazon Hackathon">
</p>

<p align="center">
  <i>A multimodal deep learning pipeline combining vision + language models to predict product prices for Amazon ML Hackathon (October 2024).</i>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/ResNet-000000?style=for-the-badge&logo=pytorch&logoColor=white">
  <img src="https://img.shields.io/badge/BERT-FFCC00?style=for-the-badge&logo=bert&logoColor=black">
  <img src="https://img.shields.io/badge/Qwen-5C2D91?style=for-the-badge" alt="Qwen">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white">
</p>

---

### *A complete multimodal ML pipeline using images + textual descriptions to predict product prices*

📦 **Competition:** Amazon ML Hackathon (October 2024)  
🧠 **Modality:** Image + Text  
🔍 **Text Processing:** Qwen LLM summarization + BERT embeddings  
🖼 **Image Processing:** ResNet embeddings  
🔗 **Fusion:** Concatenated embeddings → Fully Connected Neural Network  
🎯 **Task:** Predict product price  

---

# 📑 Table of Contents
- [Hackathon Context](#-hackathon-context)
- [Project Overview](#-project-overview)
- [Multimodal Pipeline Architecture](#-multimodal-pipeline-architecture)
- [Repository Structure](#-repository-structure)
- [Data Preparation](#-data-preparation)
- [Modeling Approach](#-modeling-approach)
- [Training & Loss Functions](#-training--loss-functions)
- [Evaluation](#-evaluation)
- [Tech Stack](#-tech-stack)
- [License](#-license)
- [Acknowledgements](#-acknowledgements)

---

## 🏆 Hackathon Context

This repository contains the solution submitted to the **Amazon ML Hackathon (Oct 2024)**.

The task was to:

> **Predict product prices using a combination of raw text descriptions and product images.**

The dataset contained:

- Noisy, unstructured text  
- Missing or broken images  
- Large variance in categories  
- Sparse or redundant attributes  

A multimodal deep learning approach was essential to leverage both textual semantics and visual appearance.

---

## 📌 Project Overview

The project uses a **four-stage multimodal architecture**:

1️⃣ **Download images & map them to product descriptions + prices**  
2️⃣ **Summarize text using Qwen LLM**  
3️⃣ **Generate embeddings:**  
- **ResNet** for product images  
- **BERT** for summarized text  
4️⃣ **Concatenate embeddings → Fully Connected Neural Network** for final price prediction  

This fusion of **vision + language** allows the model to capture:

- Visual product attributes (style, shape, material)  
- Key textual details (brand, size, features)  
- Cleaned & compressed semantics via LLM summarization  

---

## 🧠 Multimodal Pipeline Architecture

### **1. Data Download & Mapping**
- Downloads image files from URLs  
- Maps each image to its corresponding text and price  

---

### **2. Text Summarization using Qwen**

Raw product descriptions often contain:

- Vendor spam  
- Repeated keywords  
- Emojis, HTML fragments, non-English tokens  

To overcome this, the pipeline uses:

> **Qwen LLM to produce a concise, meaningful summary.**

Summaries dramatically improve text embedding quality.

---

### **3. Embedding Extraction**

#### 🖼 **Image Encoder — ResNet**
- Pretrained ResNet50  
- Outputs a **2048-d embedding**  
- Captures color, texture, patterns, product geometry  

#### 📝 **Text Encoder — BERT**
- Takes Qwen summary as input  
- Outputs a **768-d semantic embedding**  
- Encodes essential product characteristics  

---

### **4. Multimodal Fusion Layer**

Final input vector:

[Image Embedding (2048) || Text Embedding (768)]

This is fed into a **Fully Connected Neural Network**:

FC → ReLU → FC → ReLU → Output (price)

## 📂 Repository Structure

- **src**/ # Model training codebase
  - **main.py** : Main training script for training, validation and prediction generation
  - **model.py** : Multimodal model architecture definition
  - **downloader.py** : Code to download images from URLs
  - **utils.py** : Image transformation and data loading utilities, loss functions
- **requirements.txt** : Python dependencies for the project
- **README.md** : Project documentation
- **LICENSE** : Project license information
- **.gitignore** : Files and directories to ignore in version control



---

## 🧹 Data Preparation

Includes:

- Image downloading with fallback for broken links  
- Text cleanup + normalization  
- Qwen summarization of long descriptions  
- Parallel generation of image and text embeddings  
- Efficient storage of multimodal vectors  

---

## 🤖 Modeling Approach

### **Vision Encoder**
- **ResNet50 pretrained on ImageNet**  
- Outputs 2048-D feature vector  

### **Language Encoder**
- **Qwen** → summarization  
- **BERT-base** → 768-D embedding  

### **Fusion Network**
- Input: 2048 + 768
- Hidden layers: 1024 → 512 → 128
- Activation: ReLU
- Output: 1 (price)


---

## 🧮 Training & Loss Functions

### **Loss:**  
Only **MSELoss** was used during model training.

### **Optimizer:**  
AdamW

### **Regularization:**  
- Dropout  
- Weight decay  

---

## 📈 Evaluation

Hackathon results were evaluated using **Symmetric Mean Absolute Percentage Error (SMAPE)**:

### **📌 SMAPE Formula**
$$
\text{SMAPE} = \frac{100}{N} \sum_{i=1}^{N}
\frac{|y_i - \hat{y}_i|}
{\left(|y_i| + |\hat{y}_i|\right)/2}
$$


### Why SMAPE?
- Robust to large price variance  
- Punishes both overestimation + underestimation  
- Relative error metric ideal for e-commerce datasets  

Visualizations include:

- Predicted vs Actual price curves  
- SMAPE distribution  
- Error grouping by category  

---

## 🛠 Tech Stack

- **Qwen LLM** — text summarization  
- **ResNet50** — image embeddings  
- **BERT** — text embeddings  
- **PyTorch** — model training  
- **pandas / NumPy** — data handling

---

## 📜 License

This project is open-source and available under the **MIT License**.

---

## 🙌 Acknowledgements

- **Amazon ML Challenge Team** for designing the problem  
- **Qwen LLM** for high-quality summarization  
- **PyTorch Vision** for ResNet  
- **HuggingFace BERT** for text embeddings  

---
