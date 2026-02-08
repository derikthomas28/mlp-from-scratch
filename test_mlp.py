"""
Test suite for verifying MLP implementation correctness.
Includes gradient checking and mathematical verification.
"""

import numpy as np
from mlp import MLP


def numerical_gradient(mlp, X, y, param_type, layer_idx, i, j, epsilon=1e-5):
    """
    Compute numerical gradient using finite differences.
    
    Args:
        mlp: MLP instance
        X: Input data
        y: True labels
        param_type: 'weight' or 'bias'
        layer_idx: Index of the layer
        i, j: Indices of the parameter
        epsilon: Small value for finite difference
    
    Returns:
        float: Numerical gradient
    """
    # Get original parameter value
    if param_type == 'weight':
        original_value = mlp.weights[layer_idx][i, j]
    else:
        original_value = mlp.biases[layer_idx][0, j]
    
    # Compute f(x + epsilon)
    if param_type == 'weight':
        mlp.weights[layer_idx][i, j] = original_value + epsilon
    else:
        mlp.biases[layer_idx][0, j] = original_value + epsilon
    
    y_pred_plus = mlp.forward_propagation(X)
    loss_plus = mlp.binary_cross_entropy(y, y_pred_plus)
    
    # Compute f(x - epsilon)
    if param_type == 'weight':
        mlp.weights[layer_idx][i, j] = original_value - epsilon
    else:
        mlp.biases[layer_idx][0, j] = original_value - epsilon
    
    y_pred_minus = mlp.forward_propagation(X)
    loss_minus = mlp.binary_cross_entropy(y, y_pred_minus)
    
    # Restore original value
    if param_type == 'weight':
        mlp.weights[layer_idx][i, j] = original_value
    else:
        mlp.biases[layer_idx][0, j] = original_value
    
    # Compute numerical gradient
    numerical_grad = (loss_plus - loss_minus) / (2 * epsilon)
    
    return numerical_grad


def test_gradient_checking():
    """
    Test backpropagation gradients against numerical gradients.
    """
    print("\n" + "=" * 70)
    print("TEST 1: Gradient Checking")
    print("=" * 70)
    
    # Create small test dataset
    np.random.seed(42)
    X = np.random.randn(10, 3)
    y = (X[:, 0] + X[:, 1] > 0).astype(int).reshape(-1, 1)
    
    # Create small MLP
    mlp = MLP(input_size=3, hidden_sizes=[4, 2], output_size=1, learning_rate=0.01)
    
    # Forward and backward pass
    mlp.forward_propagation(X)
    weight_grads, bias_grads = mlp.backpropagation(X, y)
    
    # Check a few random gradients
    print("\nChecking random weight gradients...")
    max_diff = 0
    num_checks = 5
    
    for _ in range(num_checks):
        layer_idx = np.random.randint(0, len(mlp.weights))
        i = np.random.randint(0, mlp.weights[layer_idx].shape[0])
        j = np.random.randint(0, mlp.weights[layer_idx].shape[1])
        
        numerical_grad = numerical_gradient(mlp, X, y, 'weight', layer_idx, i, j)
        analytical_grad = weight_grads[layer_idx][i, j]
        
        diff = abs(numerical_grad - analytical_grad)
        max_diff = max(max_diff, diff)
        
        print(f"  Layer {layer_idx}, W[{i},{j}]: "
              f"Numerical={numerical_grad:.6f}, "
              f"Analytical={analytical_grad:.6f}, "
              f"Diff={diff:.2e}")
    
    # Check bias gradients
    print("\nChecking random bias gradients...")
    for _ in range(num_checks):
        layer_idx = np.random.randint(0, len(mlp.biases))
        j = np.random.randint(0, mlp.biases[layer_idx].shape[1])
        i = 0  # Bias has shape (1, n)
        
        numerical_grad = numerical_gradient(mlp, X, y, 'bias', layer_idx, i, j)
        analytical_grad = bias_grads[layer_idx][0, j]
        
        diff = abs(numerical_grad - analytical_grad)
        max_diff = max(max_diff, diff)
        
        print(f"  Layer {layer_idx}, b[{j}]: "
              f"Numerical={numerical_grad:.6f}, "
              f"Analytical={analytical_grad:.6f}, "
              f"Diff={diff:.2e}")
    
    print(f"\n  Maximum gradient difference: {max_diff:.2e}")
    
    if max_diff < 1e-5:
        print("  ✓ PASSED: Gradients are correct!")
        return True
    else:
        print("  ✗ FAILED: Gradients have significant errors!")
        return False


def test_shape_verification():
    """
    Test that all weight matrices and gradients have correct shapes.
    """
    print("\n" + "=" * 70)
    print("TEST 2: Shape Verification")
    print("=" * 70)
    
    # Create test data
    np.random.seed(42)
    X = np.random.randn(20, 5)
    y = np.random.randint(0, 2, (20, 1))
    
    # Create MLP
    mlp = MLP(input_size=5, hidden_sizes=[8, 4], output_size=1)
    
    # Expected shapes
    expected_shapes = [
        (5, 8),   # Input to hidden1
        (8, 4),   # Hidden1 to hidden2
        (4, 1)    # Hidden2 to output
    ]
    
    print("\nWeight shapes:")
    all_correct = True
    for i, (w, expected) in enumerate(zip(mlp.weights, expected_shapes)):
        correct = w.shape == expected
        status = "✓" if correct else "✗"
        print(f"  {status} Layer {i}: {w.shape} (expected {expected})")
        all_correct = all_correct and correct
    
    # Test forward propagation shapes
    y_pred = mlp.forward_propagation(X)
    print(f"\nForward propagation output shape: {y_pred.shape} (expected (20, 1))")
    all_correct = all_correct and (y_pred.shape == (20, 1))
    
    # Test backpropagation shapes
    weight_grads, bias_grads = mlp.backpropagation(X, y)
    
    print("\nGradient shapes:")
    for i, (wg, w) in enumerate(zip(weight_grads, mlp.weights)):
        correct = wg.shape == w.shape
        status = "✓" if correct else "✗"
        print(f"  {status} Weight gradient {i}: {wg.shape} (expected {w.shape})")
        all_correct = all_correct and correct
    
    if all_correct:
        print("\n  ✓ PASSED: All shapes are correct!")
        return True
    else:
        print("\n  ✗ FAILED: Some shapes are incorrect!")
        return False


def test_forward_pass_sanity():
    """
    Test that forward pass produces valid outputs.
    """
    print("\n" + "=" * 70)
    print("TEST 3: Forward Pass Sanity Check")
    print("=" * 70)
    
    # Create test data
    np.random.seed(42)
    X = np.random.randn(50, 10)
    
    # Create MLP
    mlp = MLP(input_size=10, hidden_sizes=[16, 8], output_size=1)
    
    # Forward pass
    y_pred = mlp.forward_propagation(X)
    
    print(f"\nOutput statistics:")
    print(f"  Min value: {y_pred.min():.4f}")
    print(f"  Max value: {y_pred.max():.4f}")
    print(f"  Mean value: {y_pred.mean():.4f}")
    
    # Check that outputs are in valid range [0, 1] for sigmoid
    valid_range = np.all((y_pred >= 0) & (y_pred <= 1))
    no_nans = not np.any(np.isnan(y_pred))
    no_infs = not np.any(np.isinf(y_pred))
    
    print(f"\nValidation:")
    print(f"  {'✓' if valid_range else '✗'} Outputs in range [0, 1]")
    print(f"  {'✓' if no_nans else '✗'} No NaN values")
    print(f"  {'✓' if no_infs else '✗'} No Inf values")
    
    all_passed = valid_range and no_nans and no_infs
    
    if all_passed:
        print("\n  ✓ PASSED: Forward pass is valid!")
        return True
    else:
        print("\n  ✗ FAILED: Forward pass has issues!")
        return False


def test_training_convergence():
    """
    Test that the model can learn a simple pattern.
    """
    print("\n" + "=" * 70)
    print("TEST 4: Training Convergence")
    print("=" * 70)
    
    # Create simple linearly separable data
    np.random.seed(42)
    n_samples = 200
    X = np.random.randn(n_samples, 2)
    y = (X[:, 0] + X[:, 1] > 0).astype(int).reshape(-1, 1)
    
    # Create and train MLP
    mlp = MLP(input_size=2, hidden_sizes=[8, 4], output_size=1, learning_rate=0.1)
    
    print("\nTraining on simple linearly separable data...")
    loss_history = mlp.train(X, y, epochs=500, verbose=True, print_every=100)
    
    # Check convergence
    initial_loss = loss_history[0]
    final_loss = loss_history[-1]
    loss_reduction = (initial_loss - final_loss) / initial_loss
    
    final_accuracy = mlp.evaluate(X, y)
    
    print(f"\nResults:")
    print(f"  Initial loss: {initial_loss:.4f}")
    print(f"  Final loss: {final_loss:.4f}")
    print(f"  Loss reduction: {loss_reduction * 100:.2f}%")
    print(f"  Final accuracy: {final_accuracy * 100:.2f}%")
    
    # Criteria for passing
    loss_decreased = final_loss < initial_loss
    good_accuracy = final_accuracy > 0.8
    
    print(f"\nValidation:")
    print(f"  {'✓' if loss_decreased else '✗'} Loss decreased")
    print(f"  {'✓' if good_accuracy else '✗'} Accuracy > 80%")
    
    if loss_decreased and good_accuracy:
        print("\n  ✓ PASSED: Model converges successfully!")
        return True
    else:
        print("\n  ✗ FAILED: Model did not converge properly!")
        return False


def main():
    """
    Run all tests.
    """
    print("\n" + "=" * 70)
    print("MLP IMPLEMENTATION VERIFICATION TESTS")
    print("=" * 70)
    
    tests = [
        test_shape_verification,
        test_forward_pass_sanity,
        test_gradient_checking,
        test_training_convergence
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"\n  ✗ ERROR: {e}")
            results.append(False)
    
    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    passed = sum(results)
    total = len(results)
    print(f"\nPassed: {passed}/{total} tests")
    
    if all(results):
        print("\n✓ ALL TESTS PASSED! MLP implementation is correct.")
    else:
        print("\n✗ SOME TESTS FAILED! Please review the implementation.")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
