"""
Main training script for the MLP model.
Demonstrates training on the Heart Disease dataset with visualization.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import sys

from mlp import MLP
from data_loader import load_heart_disease_data, preprocess_data


def plot_loss_curve(loss_history, save_path='loss_curve.png'):
    """
    Plot and save the training loss curve.
    
    Args:
        loss_history (list): List of loss values over epochs
        save_path (str): Path to save the plot
    """
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history, linewidth=2, color='#2E86AB')
    plt.title('Training Loss Over Epochs', fontsize=16, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Binary Cross-Entropy Loss', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Loss curve saved to: {save_path}")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, save_path='confusion_matrix.png'):
    """
    Plot and save confusion matrix.
    
    Args:
        y_true (np.ndarray): True labels
        y_pred (np.ndarray): Predicted labels
        save_path (str): Path to save the plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap='Blues', aspect='auto')
    
    # Add colorbar
    plt.colorbar(im, ax=ax)
    
    # Labels and ticks
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['No Disease', 'Disease'])
    ax.set_yticklabels(['No Disease', 'Disease'])
    
    # Add text annotations
    for i in range(2):
        for j in range(2):
            text = ax.text(j, i, str(cm[i, j]),
                          ha="center", va="center", color="black", fontsize=20, fontweight='bold')
    
    ax.set_title('Confusion Matrix', fontsize=16, fontweight='bold')
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Confusion matrix saved to: {save_path}")
    plt.close()


def main():
    """
    Main training pipeline.
    """
    print("=" * 70)
    print("MULTILAYER PERCEPTRON TRAINING - HEART DISEASE PREDICTION")
    print("=" * 70)
    
    # Load and preprocess data
    print("\n[1/5] Loading and preprocessing data...")
    df = load_heart_disease_data()
    X_train, X_test, y_train, y_test = preprocess_data(df)
    
    # Initialize MLP
    print("\n[2/5] Initializing MLP...")
    input_size = X_train.shape[1]
    mlp = MLP(
        input_size=input_size,
        hidden_sizes=[16, 8],
        output_size=1,
        learning_rate=0.01,
        random_seed=42
    )
    
    # Train the model
    print("\n[3/5] Training MLP...")
    print("-" * 70)
    loss_history = mlp.train(
        X_train, y_train,
        epochs=1000,
        verbose=True,
        print_every=100
    )
    print("-" * 70)
    
    # Evaluate on training set
    print("\n[4/5] Evaluating model...")
    train_accuracy = mlp.evaluate(X_train, y_train)
    print(f"\n  Training Accuracy: {train_accuracy:.4f} ({train_accuracy * 100:.2f}%)")
    
    # Evaluate on test set
    test_accuracy = mlp.evaluate(X_test, y_test)
    print(f"  Test Accuracy:     {test_accuracy:.4f} ({test_accuracy * 100:.2f}%)")
    
    # Detailed evaluation metrics
    y_pred_test = mlp.predict(X_test)
    print("\n  Classification Report (Test Set):")
    print("-" * 70)
    print(classification_report(y_test, y_pred_test, target_names=['No Disease', 'Disease']))
    
    # Generate visualizations
    print("\n[5/5] Generating visualizations...")
    plot_loss_curve(loss_history, save_path='loss_curve.png')
    plot_confusion_matrix(y_test, y_pred_test, save_path='confusion_matrix.png')
    
    # Summary
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)
    print(f"\nFinal Results:")
    print(f"  • Training Accuracy: {train_accuracy * 100:.2f}%")
    print(f"  • Test Accuracy:     {test_accuracy * 100:.2f}%")
    print(f"  • Final Loss:        {loss_history[-1]:.4f}")
    print(f"\nGenerated files:")
    print(f"  • loss_curve.png")
    print(f"  • confusion_matrix.png")
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
