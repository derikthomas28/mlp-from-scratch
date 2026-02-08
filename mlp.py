"""
Multilayer Perceptron (MLP) implementation from scratch.
Includes forward propagation, backpropagation, and gradient descent.
"""

import numpy as np


class MLP:
    """
    Multilayer Perceptron Neural Network.
    
    Architecture: Input -> Hidden Layer 1 -> Hidden Layer 2 -> Output
    """
    
    def __init__(self, input_size, hidden_sizes=[16, 8], output_size=1, learning_rate=0.01, random_seed=42):
        """
        Initialize the MLP with random weights and biases.
        
        Args:
            input_size (int): Number of input features
            hidden_sizes (list): List of hidden layer sizes
            output_size (int): Number of output neurons (1 for binary classification)
            learning_rate (float): Learning rate for gradient descent
            random_seed (int): Random seed for reproducibility
        """
        np.random.seed(random_seed)
        
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size
        self.learning_rate = learning_rate
        
        # Initialize weights and biases
        self.weights = []
        self.biases = []
        
        # Build layer sizes: [input] + hidden_sizes + [output]
        layer_sizes = [input_size] + hidden_sizes + [output_size]
        
        # Initialize weights using He initialization (good for ReLU)
        for i in range(len(layer_sizes) - 1):
            # He initialization: scale by sqrt(2 / n_in)
            w = np.random.randn(layer_sizes[i], layer_sizes[i + 1]) * np.sqrt(2.0 / layer_sizes[i])
            b = np.zeros((1, layer_sizes[i + 1]))
            
            self.weights.append(w)
            self.biases.append(b)
        
        print(f"MLP initialized with architecture: {layer_sizes}")
        print(f"Learning rate: {learning_rate}")
        
        # Storage for intermediate values (used in backpropagation)
        self.activations = []  # Output of each layer (after activation)
        self.z_values = []     # Pre-activation values (before activation)
    
    def sigmoid(self, z):
        """
        Sigmoid activation function: σ(z) = 1 / (1 + e^(-z))
        
        Args:
            z (np.ndarray): Input values
        
        Returns:
            np.ndarray: Activated values
        """
        # Clip to prevent overflow
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def sigmoid_derivative(self, a):
        """
        Derivative of sigmoid: σ'(z) = σ(z) * (1 - σ(z))
        
        Args:
            a (np.ndarray): Activated values (output of sigmoid)
        
        Returns:
            np.ndarray: Derivative values
        """
        return a * (1 - a)
    
    def relu(self, z):
        """
        ReLU activation function: ReLU(z) = max(0, z)
        
        Args:
            z (np.ndarray): Input values
        
        Returns:
            np.ndarray: Activated values
        """
        return np.maximum(0, z)
    
    def relu_derivative(self, z):
        """
        Derivative of ReLU: ReLU'(z) = 1 if z > 0, else 0
        
        Args:
            z (np.ndarray): Pre-activation values
        
        Returns:
            np.ndarray: Derivative values
        """
        return (z > 0).astype(float)
    
    def binary_cross_entropy(self, y_true, y_pred):
        """
        Binary cross-entropy loss function.
        
        Loss = -1/m * Σ[y*log(ŷ) + (1-y)*log(1-ŷ)]
        
        Args:
            y_true (np.ndarray): True labels
            y_pred (np.ndarray): Predicted probabilities
        
        Returns:
            float: Loss value
        """
        m = y_true.shape[0]
        # Add small epsilon to prevent log(0)
        epsilon = 1e-8
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        
        loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        return loss
    
    def forward_propagation(self, X):
        """
        Perform forward propagation through the network.
        
        For each layer: Z = W * X + b, A = activation(Z)
        
        Args:
            X (np.ndarray): Input data of shape (m, input_size)
        
        Returns:
            np.ndarray: Output predictions of shape (m, output_size)
        """
        # Clear previous values
        self.activations = [X]  # First activation is the input
        self.z_values = []
        
        current_activation = X
        
        # Forward pass through all layers
        for i in range(len(self.weights)):
            # Linear transformation: Z = X * W + b
            z = np.dot(current_activation, self.weights[i]) + self.biases[i]
            self.z_values.append(z)
            
            # Apply activation function
            if i < len(self.weights) - 1:
                # Hidden layers: use ReLU
                a = self.relu(z)
            else:
                # Output layer: use sigmoid for binary classification
                a = self.sigmoid(z)
            
            self.activations.append(a)
            current_activation = a
        
        return current_activation
    
    def backpropagation(self, X, y_true):
        """
        Perform backpropagation to compute gradients.
        
        Uses chain rule to compute gradients for weights and biases.
        
        Args:
            X (np.ndarray): Input data
            y_true (np.ndarray): True labels
        
        Returns:
            tuple: (weight_gradients, bias_gradients)
        """
        m = X.shape[0]  # Number of samples
        
        # Storage for gradients
        weight_gradients = [None] * len(self.weights)
        bias_gradients = [None] * len(self.biases)
        
        # Compute output layer error
        # For binary cross-entropy + sigmoid: dL/dz = a - y
        y_pred = self.activations[-1]
        delta = y_pred - y_true
        
        # Backpropagate through layers (from output to input)
        for i in reversed(range(len(self.weights))):
            # Compute gradients for current layer
            # dL/dW = (1/m) * A_prev^T * delta
            # dL/db = (1/m) * sum(delta)
            
            weight_gradients[i] = (1 / m) * np.dot(self.activations[i].T, delta)
            bias_gradients[i] = (1 / m) * np.sum(delta, axis=0, keepdims=True)
            
            # Propagate error to previous layer (if not at input layer)
            if i > 0:
                # delta_prev = delta * W^T * f'(z_prev)
                delta = np.dot(delta, self.weights[i].T)
                # Multiply by derivative of activation function
                delta = delta * self.relu_derivative(self.z_values[i - 1])
        
        return weight_gradients, bias_gradients
    
    def update_weights(self, weight_gradients, bias_gradients):
        """
        Update weights and biases using gradient descent.
        
        W = W - α * dW
        b = b - α * db
        
        Args:
            weight_gradients (list): Gradients for weights
            bias_gradients (list): Gradients for biases
        """
        for i in range(len(self.weights)):
            self.weights[i] -= self.learning_rate * weight_gradients[i]
            self.biases[i] -= self.learning_rate * bias_gradients[i]
    
    def train(self, X_train, y_train, epochs=1000, verbose=True, print_every=100):
        """
        Train the MLP using gradient descent.
        
        Args:
            X_train (np.ndarray): Training data
            y_train (np.ndarray): Training labels
            epochs (int): Number of training epochs
            verbose (bool): Whether to print progress
            print_every (int): Print loss every N epochs
        
        Returns:
            list: Loss history
        """
        loss_history = []
        
        for epoch in range(epochs):
            # Forward propagation
            y_pred = self.forward_propagation(X_train)
            
            # Compute loss
            loss = self.binary_cross_entropy(y_train, y_pred)
            loss_history.append(loss)
            
            # Backpropagation
            weight_gradients, bias_gradients = self.backpropagation(X_train, y_train)
            
            # Update weights using gradient descent
            self.update_weights(weight_gradients, bias_gradients)
            
            # Print progress
            if verbose and (epoch + 1) % print_every == 0:
                train_acc = self.evaluate(X_train, y_train)
                print(f"Epoch {epoch + 1}/{epochs} - Loss: {loss:.4f} - Accuracy: {train_acc:.4f}")
        
        return loss_history
    
    def predict(self, X):
        """
        Make predictions on new data.
        
        Args:
            X (np.ndarray): Input data
        
        Returns:
            np.ndarray: Binary predictions (0 or 1)
        """
        y_pred_prob = self.forward_propagation(X)
        return (y_pred_prob >= 0.5).astype(int)
    
    def predict_proba(self, X):
        """
        Get probability predictions.
        
        Args:
            X (np.ndarray): Input data
        
        Returns:
            np.ndarray: Probability predictions
        """
        return self.forward_propagation(X)
    
    def evaluate(self, X, y_true):
        """
        Evaluate model accuracy.
        
        Args:
            X (np.ndarray): Input data
            y_true (np.ndarray): True labels
        
        Returns:
            float: Accuracy score
        """
        y_pred = self.predict(X)
        accuracy = np.mean(y_pred == y_true)
        return accuracy


if __name__ == "__main__":
    # Simple test
    print("Testing MLP implementation...")
    
    # Create dummy data
    np.random.seed(42)
    X = np.random.randn(100, 5)
    y = (X[:, 0] + X[:, 1] > 0).astype(int).reshape(-1, 1)
    
    # Create and train MLP
    mlp = MLP(input_size=5, hidden_sizes=[8, 4], output_size=1, learning_rate=0.1)
    loss_history = mlp.train(X, y, epochs=500, print_every=100)
    
    # Evaluate
    accuracy = mlp.evaluate(X, y)
    print(f"\nFinal accuracy: {accuracy:.4f}")
    print("✓ MLP implementation test successful!")
