# Scalar L-BFGS adaptation based on Nocedal (1980).
# Two-loop recursion: Nocedal and Wright (2006), Algorithm 7.4.

# NOTE: Projection and Armijo backtracking handle the bounds, not full L-BFGS-B.

import numpy as np


def lbfgs_direction(gradient, curvature_history):
    # Apply the inverse-Hessian approximation using stored curvature pairs.
    working_gradient = gradient
    coefficients = []

    for position_change, gradient_change in reversed(curvature_history):
        inverse_curvature = 1 / (position_change * gradient_change)
        coefficient = inverse_curvature * position_change * working_gradient
        coefficients.append(coefficient)
        working_gradient -= coefficient * gradient_change

    if curvature_history:
        position_change, gradient_change = curvature_history[-1]
        working_gradient *= position_change / gradient_change

    for index in range(len(curvature_history)):
        position_change, gradient_change = curvature_history[index]
        coefficient = coefficients[len(coefficients) - 1 - index]
        inverse_curvature = 1 / (position_change * gradient_change)
        correction = inverse_curvature * gradient_change * working_gradient
        working_gradient += position_change * (coefficient - correction)

    return -working_gradient


def lbfgs(
    value_and_gradient,
    initial_alpha,
    bounds,
    memory_size=5,
    max_iterations=60,
    tolerance=1e-6,
):
    lower_bound, upper_bound = bounds
    alpha = float(np.clip(initial_alpha, lower_bound, upper_bound))
    value, gradient = value_and_gradient(alpha)
    curvature_history = []

    for iteration in range(max_iterations):
        # Check stationarity, including possible solutions at the bounds.
        projected_alpha = np.clip(alpha - gradient, lower_bound, upper_bound)
        if abs(alpha - projected_alpha) < tolerance:
            break

        direction = lbfgs_direction(gradient, curvature_history)
        if gradient * direction >= 0:
            direction = -gradient

        # starting at a unit step and halve it until Armijo decrease holds.
        step_length = 1.0
        accepted_step = False

        while step_length >= 1e-15:
            trial_alpha = alpha + step_length * direction
            new_alpha = float(np.clip(trial_alpha, lower_bound, upper_bound))
            new_value, new_gradient = value_and_gradient(new_alpha)

            actual_step = new_alpha - alpha
            armijo_limit = value + 1e-4 * gradient * actual_step
            if actual_step != 0 and new_value <= armijo_limit:
                accepted_step = True
                break

            step_length *= 0.5

        if not accepted_step:
            break

        # Keep curvature pairs only when the curvature is positive.
        position_change = new_alpha - alpha
        gradient_change = new_gradient - gradient
        if position_change * gradient_change > 1e-15:
            curvature_history.append((position_change, gradient_change))
            if len(curvature_history) > memory_size:
                curvature_history.pop(0)

        alpha = new_alpha
        value = new_value
        gradient = new_gradient

    return alpha
