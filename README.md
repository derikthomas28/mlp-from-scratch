# Multilayer Perceptron from Scratch

A complete implementation of a Multilayer Perceptron (MLP) neural network from scratch using only NumPy. This project demonstrates forward propagation, backpropagation, and gradient descent for binary classification.

## 🎯 Project Overview

This implementation includes:
- **Forward Propagation**: Complete forward pass with weight-bias computations
- **Backpropagation**: Gradient computation using the chain rule
- **Gradient Descent**: Weight and bias updates for optimization
- **Activation Functions**: Sigmoid (output layer) and ReLU (hidden layers)
- **Loss Function**: Binary cross-entropy for binary classification
- **Dataset**: Heart Disease dataset for binary classification

## 📁 Project Structure

```
deep-learning/
├── mlp.py              # Core MLP implementation
├── data_loader.py      # Data loading and preprocessing
├── train_model.py      # Training script with visualization
├── test_mlp.py         # Verification tests
├── requirements.txt    # Dependencies
└── README.md          # This file
```

## 🔧 Installation

1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## 🚀 Usage

### Train the Model

Run the main training script:
```bash
python train_model.py
```

This will:
- Load and preprocess the Heart Disease dataset
- Train the MLP
- Display training progress and accuracy
- Generate visualization plots:
  - `loss_curve.png`: Training loss over epochs
  - `confusion_matrix.png`: Model performance visualization

### Verify Implementation

Run the test suite to verify mathematical correctness:
```bash
python test_mlp.py
```

## 🧠 MLP Architecture

```
Input Layer (13 features)
    ↓
Hidden Layer 1 (16 neurons, ReLU activation)
    ↓
Hidden Layer 2 (8 neurons, ReLU activation)
    ↓
Output Layer (1 neuron, Sigmoid activation)
```

## 📊 Mathematical Formulation

### Forward Propagation

For each layer l:
```
Z[l] = W[l] · A[l-1] + b[l]
A[l] = activation(Z[l])
```

### Backpropagation

Using chain rule to compute gradients:

**Output Layer:**
```
dZ[L] = A[L] - Y  (for binary cross-entropy + sigmoid)
```

**Hidden Layers:**
```
dZ[l] = (W[l+1]ᵀ · dZ[l+1]) ⊙ ReLU'(Z[l])
```

**Gradients:**
```
dW[l] = (1/m) · A[l-1]ᵀ · dZ[l]
db[l] = (1/m) · Σ(dZ[l])
```

## 🔍 Key Features

- **ReLU**: Used in hidden layers for fast computation.
- **Sigmoid**: Used in output layer for probability [0, 1].
- **Binary Cross-Entropy**: Standard loss for binary classification.
- **He Initialization**: Optimized for ReLU activation.

## 📝 Dataset Information

### Heart Disease Dataset
- **Source**: UCI Machine Learning Repository
- **Target**: Binary (0 = no disease, 1 = disease)
- **Task**: Predict presence of heart disease

---

**Author**: Nightwing  
**Date**: February 2026
