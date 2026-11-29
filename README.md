# Image Classification of Clothing Items Using K-Nearest Neighbors

A machine learning project that classifies grayscale clothing images from the **Fashion-MNIST** dataset using the **K-Nearest Neighbors (KNN)** algorithm. The project covers preprocessing, hyperparameter tuning (number of neighbours and distance metric), evaluation, error analysis, and dimensionality reduction with PCA.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/YOUR_REPOSITORY/blob/main/KNN_Fashion_MNIST_Image_Classification.ipynb)

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Key Findings](#key-findings)
- [Repository Structure](#repository-structure)
- [How to Run](#how-to-run)
- [Technologies Used](#technologies-used)
- [Limitations and Future Work](#limitations-and-future-work)
- [References](#references)

---

## Overview

Automatic image classification is widely used in e-commerce product tagging, inventory management and visual search. This project builds a KNN classifier that assigns each 28 × 28 clothing image to one of 10 categories, and studies how the choice of **k**, the **distance metric**, and **PCA** affect its performance.

**Objectives**

- Implement KNN for image classification on a real-life style dataset.
- Tune `k` and the distance metric using a separate validation set.
- Evaluate the final model with accuracy, precision, recall, F1-score and a confusion matrix.
- Analyse misclassified images and test the effect of dimensionality reduction.

---

## Dataset

**[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)** by Zalando Research is loaded directly through `tensorflow.keras.datasets`, so no manual download is needed.

| Property | Value |
|---|---|
| Training images | 60,000 |
| Test images | 10,000 |
| Image size | 28 × 28 pixels, grayscale |
| Features per image (flattened) | 784 |
| Pixel value range | 0 – 255 |
| Classes | 10, perfectly balanced (6,000 training images each) |

**Classes:** T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot.

---

## Methodology

1. **Data loading:** load Fashion-MNIST and inspect the class distribution and pixel range.
2. **Preprocessing:** flatten each image to 784 features and scale the values to [0, 1].
3. **Train/validation split:** stratified 90/10 split of the training data (54,000 / 6,000).
4. **Baseline:** KNN with `k = 5` and Euclidean distance.
5. **Tuning k:** evaluate `k ∈ {1, 3, 5, 7, 9, 11, 15}` on the validation set.
6. **Tuning the metric:** compare Euclidean, Manhattan and Cosine distance at the best `k`.
7. **Final evaluation:** train on all 60,000 training images and test once on the 10,000 test images.
8. **Error analysis:** inspect the confusion matrix and misclassified images.
9. **Dimensionality reduction:** apply PCA (50 components) and re-evaluate KNN.

---

## Results

### Effect of k (Euclidean distance, validation set)

| k | 1 | 3 | 5 | **7** | 9 | 11 | 15 |
|---|---|---|---|---|---|---|---|
| Accuracy (%) | 85.48 | 86.25 | 86.13 | **86.35** | 86.02 | 85.70 | 85.23 |

### Effect of the distance metric (k = 7, validation set)

| Metric | Euclidean | **Manhattan** | Cosine |
|---|---|---|---|
| Accuracy (%) | 86.35 | **86.93** | 85.75 |

### Final model (k = 7, Manhattan distance)

**Test accuracy: 86.29%** (macro-average precision, recall and F1-score: 0.86)

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| T-shirt/top | 0.77 | 0.86 | 0.82 |
| Trouser | 0.99 | 0.97 | 0.98 |
| Pullover | 0.73 | 0.82 | 0.77 |
| Dress | 0.90 | 0.88 | 0.89 |
| Coat | 0.79 | 0.75 | 0.77 |
| Sandal | 0.99 | 0.89 | 0.94 |
| Shirt | 0.66 | 0.58 | 0.62 |
| Sneaker | 0.90 | 0.96 | 0.93 |
| Bag | 0.97 | 0.95 | 0.96 |
| Ankle boot | 0.92 | 0.97 | 0.95 |

### Effect of PCA (test set)

| Model | Features | Test accuracy |
|---|---|---|
| KNN on raw pixels | 784 | 86.29% |
| KNN on PCA output | 50 | 86.09% |

PCA with 50 components retains 86.27% of the variance.

---

## Key Findings

- **Best configuration:** `k = 7` with Manhattan distance. The differences between the tested settings are small (about 1 percentage point), so KNN is fairly stable on this dataset.
- **Strongest classes:** Trouser, Bag, Ankle boot, Sandal and Sneaker (F1 ≥ 0.93), which have distinctive shapes.
- **Weakest class:** Shirt (F1 = 0.62), often confused with T-shirt/top, Pullover and Coat.
- **Error pattern:** almost all mistakes occur within two groups, upper-body garments and footwear. Garments are almost never confused with shoes.
- **PCA:** reducing the features from 784 to 50 (about 16 times fewer) cost only 0.20 percentage points of accuracy.

---

## Repository Structure

```
.
├── KNN_Fashion_MNIST_Image_Classification.ipynb   # Complete code with outputs
├── README.md                                      # Project documentation
└── requirements.txt                               # Python dependencies (optional)
```

---

## How to Run

### Option 1: Google Colab (recommended)

1. Click the **Open In Colab** badge at the top of this page.
2. Use the default **CPU** runtime (a GPU is not needed for scikit-learn KNN).
3. Select **Runtime → Run all**.

### Option 2: Locally

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
pip install numpy matplotlib seaborn scikit-learn tensorflow jupyter
jupyter notebook KNN_Fashion_MNIST_Image_Classification.ipynb
```

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3 | Programming language |
| Google Colab | Cloud notebook environment |
| NumPy | Array operations |
| Matplotlib, Seaborn | Plots and the confusion matrix |
| scikit-learn | KNN, PCA, train/validation split, evaluation metrics |
| TensorFlow / Keras | Loading the Fashion-MNIST dataset |

---

## Limitations and Future Work

**Limitations**

- KNN stores the whole training set and compares every query with all stored samples, so prediction is slow on large datasets.
- It compares raw pixels, so it has no understanding of shape, position or fine details such as collars and buttons.

**Future work**

- Convolutional Neural Networks, which typically reach about 92–93% on this dataset.
- Combining KNN with learned feature representations.
- Approximate nearest-neighbour search for faster prediction.

---

## References

1. H. Xiao, K. Rasul and R. Vollgraf, "Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms," arXiv:1708.07747, 2017.
2. T. Cover and P. Hart, "Nearest neighbor pattern classification," *IEEE Transactions on Information Theory*, vol. 13, no. 1, pp. 21–27, 1967.
3. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

---

## Author

**Aritra Chakraborty**
B.Tech, Computer Science and Engineering
