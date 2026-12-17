# Implementation of Cherkaoui et al. (2019).
from math import factorial
from pathlib import Path

import numpy as np

from fista import fista, soft_threshold
from lbfgs import lbfgs
from qp import qp
import plots

# Forward model


def gamma_pdf(time, shape):
    return time ** (shape - 1) * np.exp(-time) / factorial(shape - 1)


def reference_hrf(time):
    return gamma_pdf(time, 6) - gamma_pdf(time, 16) / 6


def hrf(alpha, time, reference_peak):
    # streching or compressing the reference HRF without changing its scale.
    return reference_hrf(alpha * time) / reference_peak


def hrf_derivative(alpha, time, reference_peak):
    # Differentiate the time-scaled HRF with respect to alpha.
    scaled_time = alpha * time
    derivative = gamma_pdf(scaled_time, 5) - gamma_pdf(scaled_time, 6)
    derivative -= (gamma_pdf(scaled_time, 15) - gamma_pdf(scaled_time, 16)) / 6
    return time * derivative / reference_peak


def convolve(kernel, signal):
    return np.convolve(signal, kernel)[: len(signal)]


def convolution_matrix(kernel, signal_length):
    # A = H_alpha L: each column is a shifted cumulative HRF.
    padded_kernel = np.zeros(signal_length)
    support_length = min(len(kernel), signal_length)
    padded_kernel[:support_length] = kernel[:support_length]
    integrated_kernel = np.cumsum(padded_kernel)

    design_matrix = np.zeros((signal_length, signal_length))
    for column in range(signal_length):
        design_matrix[column:, column] = integrated_kernel[: signal_length - column]

    return design_matrix


def simulate(snr_db, true_kernel, sampling_interval, seed=347):
    random = np.random.default_rng(seed)
    time = np.arange(0, 180, sampling_interval)
    activation = np.zeros_like(time)

    # Generate five blocks with random durations and amplitudes.
    for start_time in [12, 43, 76, 109, 144]:
        duration = random.normal(12, 1)
        block = (time >= start_time) & (time < start_time + duration)
        activation[block] = random.uniform(0.8, 1.2)

    clean_signal = convolve(true_kernel, activation)
    noise = random.normal(size=len(time))

    # rescaling noise
    noise_scale = np.linalg.norm(clean_signal) / np.linalg.norm(noise)
    noise *= noise_scale * 10 ** (-snr_db / 20)
    observed_signal = clean_signal + noise

    return time, activation, clean_signal, observed_signal


def objective(changes, kernel, observed_signal, regularization):
    activation = np.cumsum(changes)
    residual = convolve(kernel, activation) - observed_signal
    data_error = 0.5 * (residual @ residual)
    sparsity_penalty = regularization * np.sum(np.abs(changes))

    return data_error + sparsity_penalty


def alpha_value_gradient(alpha, changes, observed_signal, hrf_time, reference_peak):
    activation = np.cumsum(changes)
    kernel = hrf(alpha, hrf_time, reference_peak)
    residual = convolve(kernel, activation) - observed_signal

    # Apply the chain rule to the least-squares objective.
    kernel_derivative = hrf_derivative(alpha, hrf_time, reference_peak)
    predicted_derivative = convolve(kernel_derivative, activation)
    value = 0.5 * (residual @ residual)
    gradient = residual @ predicted_derivative

    return value, gradient


def relative_error(estimate, ground_truth):
    error = np.linalg.norm(estimate - ground_truth)
    scale = max(np.linalg.norm(ground_truth), 1e-12)
    return error / scale


# Alternating minimization from Cherkaoui et al., Algorithm 1.


def fit(
    observed_signal,
    regularization,
    sparse_solver,
    hrf_time,
    reference_peak,
    alpha_bounds,
    max_outer=200,
    max_inner=5000,
):
    changes = np.zeros_like(observed_signal)
    alpha = alpha_bounds[1]
    kernel = hrf(alpha, hrf_time, reference_peak)

    objective_history = [objective(changes, kernel, observed_signal, regularization)]
    alpha_history = [alpha]
    stabilized = False

    for iteration in range(max_outer):
        previous_alpha = alpha
        previous_changes = changes.copy()

        # Fix alpha and update the sparse change vector.
        design_matrix = convolution_matrix(kernel, len(observed_signal))
        candidate = sparse_solver(
            design_matrix, observed_signal, regularization, changes, max_inner
        )

        candidate_value = objective(candidate, kernel, observed_signal, regularization)
        if candidate_value <= objective_history[-1]:
            changes = candidate

        # Fix the change vector and update alpha.
        def value_and_gradient(trial_alpha):
            return alpha_value_gradient(
                trial_alpha, changes, observed_signal, hrf_time, reference_peak
            )

        candidate_alpha = lbfgs(value_and_gradient, alpha, alpha_bounds)
        candidate_kernel = hrf(candidate_alpha, hrf_time, reference_peak)

        # Accept only updates that do not increase the objective.
        current_value = objective(changes, kernel, observed_signal, regularization)
        candidate_value = objective(
            changes, candidate_kernel, observed_signal, regularization
        )
        if candidate_value <= current_value:
            alpha = candidate_alpha
            kernel = candidate_kernel

        objective_history.append(
            objective(changes, kernel, observed_signal, regularization)
        )
        alpha_history.append(alpha)

        # Require small relative changes in both variables.
        alpha_change = abs(alpha - previous_alpha) / abs(alpha)
        signal_change = relative_error(previous_changes, changes)
        if alpha_change < 1e-4 and signal_change < 0.01:
            stabilized = True
            break

    # Report the last recorded pair of iterates.
    return {
        "changes": changes,
        "alpha": alpha,
        "objective_history": objective_history,
        "alpha_history": alpha_history,
        "stabilized": stabilized,
    }


def compare(
    observed_signal,
    true_activation,
    true_alpha,
    hrf_time,
    reference_peak,
    regularization,
    alpha_bounds,
    max_outer,
    max_inner,
):
    fixed_kernel = hrf(1.0, hrf_time, reference_peak)
    fixed_matrix = convolution_matrix(fixed_kernel, len(observed_signal))
    initial_changes = np.zeros_like(observed_signal)
    fixed_changes = fista(
        fixed_matrix, observed_signal, regularization, initial_changes, 10000
    )

    fits = {}
    fits["Fixed HRF"] = {
        "changes": fixed_changes,
        "alpha": 1.0,
        "objective_history": [],
        "alpha_history": [],
        "stabilized": None,
    }
    fits["FISTA + L-BFGS"] = fit(
        observed_signal,
        regularization,
        fista,
        hrf_time,
        reference_peak,
        alpha_bounds,
        max_outer,
        max_inner,
    )
    fits["QP + L-BFGS"] = fit(
        observed_signal,
        regularization,
        qp,
        hrf_time,
        reference_peak,
        alpha_bounds,
        max_outer,
        max_inner,
    )

    true_kernel = hrf(true_alpha, hrf_time, reference_peak)

    for name, result in fits.items():
        changes = result["changes"]
        alpha = result["alpha"]
        kernel = hrf(alpha, hrf_time, reference_peak)
        activation = np.cumsum(changes)

        # formatting the printing
        print(f"\n{name}")
        print(f"  alpha:      {alpha:.4f} (true = {true_alpha})")
        print(f"  z error:    {relative_error(activation, true_activation):.4f}")
        print(f"  HRF error:  {relative_error(kernel, true_kernel):.4f}")
        print(
            f"  objective:  {objective(changes, kernel, observed_signal, regularization):.4f}"
        )

        design_matrix = convolution_matrix(kernel, len(observed_signal))
        gradient = design_matrix.T @ (design_matrix @ changes - observed_signal)
        lipschitz_constant = np.linalg.eigvalsh(design_matrix.T @ design_matrix)[-1]
        proximal_step = soft_threshold(
            changes - gradient / lipschitz_constant, regularization / lipschitz_constant
        )
        stationarity = lipschitz_constant * np.linalg.norm(
            changes - proximal_step, np.inf
        )
        print(f"  fixed-alpha stationarity residual: {stationarity:.4e}")

        if result["objective_history"]:
            print(f"  outer iterations: {len(result['objective_history']) - 1}")
            print(f"  iterates stabilized: {result['stabilized']}")

    return fits


def main():

    sampling_interval = 0.75
    hrf_time = np.arange(0, 32, sampling_interval)
    alpha_bounds = (0.6, 1.6)
    true_alpha = 0.8
    regularization = 8.0
    snr_db = 15
    max_outer = 200
    max_inner = 5000

    reference_time = np.linspace(0, 40, 40001)
    reference_peak = np.max(np.abs(reference_hrf(reference_time)))
    true_kernel = hrf(true_alpha, hrf_time, reference_peak)

    output_folder = Path(__file__).resolve().parent / "fmri_plots"
    output_folder.mkdir(exist_ok=True)

    time, activation, clean_signal, observed_signal = simulate(
        snr_db, true_kernel, sampling_interval
    )
    fits = compare(
        observed_signal,
        activation,
        true_alpha,
        hrf_time,
        reference_peak,
        regularization,
        alpha_bounds,
        max_outer,
        max_inner,
    )

    # Compare both sparse solvers on the same fixed-alpha objective.
    print(f"\nFixed-alpha solver check (alpha = {true_alpha})")
    design_matrix = convolution_matrix(true_kernel, len(observed_signal))
    for solver in [fista, qp]:
        changes = solver(
            design_matrix,
            observed_signal,
            regularization,
            np.zeros_like(observed_signal),
            10000,
        )
        value = objective(changes, true_kernel, observed_signal, regularization)
        print(f"  {solver.__name__}: objective = {value:.4f}")

    # Pass the fixed reference normalization to the plotting functions.
    def response(alpha, time=hrf_time):
        return hrf(alpha, time, reference_peak)

    plots.plot_example(
        output_folder,
        time,
        activation,
        clean_signal,
        observed_signal,
        hrf_time,
        response,
        true_alpha,
        fits,
    )
    plots.plot_model_examples(
        output_folder,
        time,
        activation,
        observed_signal,
        sampling_interval,
        hrf_time,
        response,
        true_alpha,
        convolve,
        soft_threshold,
    )


if __name__ == "__main__":
    main()
