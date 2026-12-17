# Convex QP reformulation solved with scaled ADMM (Boyd et al., 2011).
import numpy as np


def project_constraints(changes, auxiliary):
    # Project each pair onto the constraint |change| <= auxiliary.
    projected_changes = changes.copy()
    projected_auxiliary = auxiliary.copy()

    magnitude = np.abs(changes)

    # Points below the cone project to zero.
    below = auxiliary <= -magnitude
    projected_changes[below] = 0
    projected_auxiliary[below] = 0

    # Points outside the cone project to its boundary.
    outside = (auxiliary < magnitude) & (auxiliary > -magnitude)
    middle = (magnitude[outside] + auxiliary[outside]) / 2
    projected_changes[outside] = np.sign(changes[outside]) * middle
    projected_auxiliary[outside] = middle

    return np.array([projected_changes, projected_auxiliary])


def qp(
    design_matrix,
    observed_signal,
    regularization,
    initial_changes,
    max_iterations=5000,
    penalty=20.0,
    tolerance=1e-5,
):
    gram_matrix = design_matrix.T @ design_matrix
    data_product = design_matrix.T @ observed_signal
    identity = np.eye(len(initial_changes))

    # Reuse the inverse of the positive definite quadratic system.
    system_matrix = gram_matrix + penalty * identity
    system_inverse = np.linalg.solve(system_matrix, identity)

    feasible = np.array([initial_changes.copy(), np.abs(initial_changes)])
    scaled_multiplier = np.zeros_like(feasible)

    for iteration in range(max_iterations):
        # Minimize the quadratic objective with the ADMM penalty.
        right_hand_side = data_product + penalty * (feasible[0] - scaled_multiplier[0])
        free_changes = system_inverse @ right_hand_side
        free_auxiliary = feasible[1] - scaled_multiplier[1] - regularization / penalty
        unconstrained = np.array([free_changes, free_auxiliary])

        # Enforce the linear inequalities through projection.
        previous_feasible = feasible.copy()
        projection_input = unconstrained + scaled_multiplier
        feasible = project_constraints(projection_input[0], projection_input[1])

        # Update the scaled multiplier and measure the residuals.
        scaled_multiplier += unconstrained - feasible
        primal_residual = np.linalg.norm(unconstrained - feasible)
        dual_residual = penalty * np.linalg.norm(feasible - previous_feasible)

        if primal_residual < tolerance and dual_residual < tolerance:
            break

        # Balance the residuals every 50 iterations (Boyd et al., Section 3.4.1).
        if (iteration + 1) % 50 == 0:
            previous_penalty = penalty

            if primal_residual > 10 * dual_residual:
                penalty *= 2
            elif dual_residual > 10 * primal_residual:
                penalty /= 2

            if penalty != previous_penalty:
                scaled_multiplier *= previous_penalty / penalty
                system_matrix = gram_matrix + penalty * identity
                system_inverse = np.linalg.solve(system_matrix, identity)

    return feasible[0]
