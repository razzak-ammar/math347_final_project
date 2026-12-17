# Constant-step FISTA from Beck and Teboulle (2009), Section 4.
import numpy as np


def soft_threshold(values, threshold):
    magnitude = np.maximum(np.abs(values) - threshold, 0)
    return np.sign(values) * magnitude


def fista(design_matrix, observed_signal, regularization, initial_changes,
          max_iterations=5000):
    # Precompute the terms in the least-squares gradient.
    gram_matrix = design_matrix.T @ design_matrix
    data_product = design_matrix.T @ observed_signal

    # The largest eigenvalue gives the gradient's Lipschitz constant.
    lipschitz_constant = np.linalg.eigvalsh(gram_matrix)[-1]
    if lipschitz_constant <= 0:
        return np.zeros_like(initial_changes)

    step_length = 1 / lipschitz_constant
    changes = initial_changes.copy()
    extrapolated_changes = changes.copy()
    momentum = 1.0

    for iteration in range(max_iterations):
        gradient = gram_matrix @ extrapolated_changes - data_product
        gradient_step = extrapolated_changes - step_length * gradient

        # Apply the L1 proximal operator.
        threshold = regularization * step_length
        new_changes = soft_threshold(gradient_step, threshold)

        # Use the previous iterate to accelerate the next update.
        new_momentum = (1 + np.sqrt(1 + 4 * momentum**2)) / 2
        weight = (momentum - 1) / new_momentum
        extrapolated_changes = new_changes + weight * (new_changes - changes)

        changes = new_changes
        momentum = new_momentum

    return changes
