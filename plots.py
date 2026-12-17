import numpy as np
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN, ROSE, PURPLE, GRAY = (
    "#527FA8",
    "#C48760",
    "#619577",
    "#BC7182",
    "#8C76B3",
    "#85858D",
)
COLORS = {"Fixed HRF": ROSE, "FISTA + L-BFGS": BLUE, "QP + L-BFGS": ORANGE}
plt.rcParams.update(
    {
        "font.size": 12,
        "lines.linewidth": 2.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)


def save(output_folder, name, x_label, y_label, legend=False):
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    if legend:
        plt.legend()
    plt.tight_layout()
    plt.savefig(output_folder / name, dpi=300, bbox_inches="tight")
    plt.close()


def plot_example(
    output_folder,
    time,
    activation,
    clean_signal,
    observed_signal,
    hrf_time,
    response,
    true_alpha,
    fits,
):
    plt.figure(figsize=(9, 3))
    plt.plot(time, observed_signal, label="Noisy BOLD", color=BLUE, alpha=0.65)
    plt.plot(time, clean_signal, label="Noise-free BOLD", color=PURPLE)

    save(output_folder, "01_bold.png", "Time (s)", "BOLD (a.u.)", True)

    plt.figure(figsize=(9, 4))
    plt.step(
        time,
        activation,
        where="post",
        label="Ground truth",
        color=GREEN,
        linestyle="--",
    )
    for name, result in fits.items():
        plt.plot(
            time,
            np.cumsum(result["changes"]),
            label=name,
            color=COLORS[name],
            alpha=0.85,
        )
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)

    save(output_folder, "02_activation.png", "Time (s)", "Activation (a.u.)")

    plt.figure(figsize=(7, 4))
    plt.plot(hrf_time, response(true_alpha), "--", label="Ground truth", color=GREEN)
    for name, result in fits.items():
        alpha = result["alpha"]
        plt.plot(
            hrf_time,
            response(alpha),
            label=f"{name} (α={alpha:.3f})",
            color=COLORS[name],
        )

    save(output_folder, "03_hrf.png", "Time (s)", "Normalized HRF amplitude", True)

    plt.figure(figsize=(7, 4))
    for name, result in fits.items():
        objective_history = result["objective_history"]
        if objective_history:
            plt.semilogy(objective_history, label=name, color=COLORS[name])

    save(output_folder, "04_convergence.png", "Outer iteration", "Objective", True)

    plt.figure(figsize=(7, 4))
    for name, result in fits.items():
        alpha_history = result["alpha_history"]
        if alpha_history:
            plt.plot(alpha_history, label=name, color=COLORS[name])
    plt.axhline(true_alpha, linestyle="--", color=GREEN, label="True α")

    save(output_folder, "15_alpha_convergence.png", "Outer iteration", "α", True)


def plot_model_examples(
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
):
    # Forward model.
    plt.figure(figsize=(8, 2.5))
    plt.step(time, activation, where="post", color=GREEN)
    save(output_folder, "06_neural_signal.png", "Time (s)", "Activation")

    plt.figure(figsize=(8, 2.5))
    plt.plot(hrf_time, response(true_alpha), color=ORANGE)
    save(output_folder, "07_true_hrf.png", "Time (s)", "Normalized HRF")

    plt.figure(figsize=(8, 2.5))
    plt.plot(time, observed_signal, color=BLUE)
    save(output_folder, "08_observed_bold.png", "Time (s)", "BOLD (a.u.)")

    # Same activation, different kernel.
    short_time = np.arange(0, 45, sampling_interval)
    short_activation = ((short_time >= 5) & (short_time < 13)).astype(float)
    plt.figure(figsize=(8, 2.5))
    plt.step(short_time, short_activation, where="post", color=GREEN)
    save(output_folder, "09_identical_activation.png", "Time (s)", "Activation")

    plt.figure(figsize=(8, 3))
    for alpha, color in [(1.0, BLUE), (0.7, ORANGE)]:
        plt.plot(
            short_time,
            convolve(response(alpha), short_activation),
            label=f"α = {alpha:g}",
            color=color,
        )
    save(output_folder, "10_hrf_effect.png", "Time (s)", "BOLD (a.u.)", True)

    # Sparse derivative.
    plt.figure(figsize=(8, 2.5))
    plt.step(time, activation, where="post", color=GREEN)
    save(output_folder, "11_piecewise_activation.png", "Time (s)", "Activation (z)")

    plt.figure(figsize=(8, 2.5))
    changes = np.diff(activation, prepend=0)
    plt.stem(time, changes, linefmt=PURPLE, markerfmt="o", basefmt=GRAY)
    save(output_folder, "12_sparse_derivative.png", "Time (s)", "Activation change (u)")

    # Temporal HRF scaling.
    dense_time = np.linspace(0, 32, 1000)
    plt.figure(figsize=(5, 5))
    for alpha, color in zip(
        [0.6, 0.8, 1, 1.2, 1.6], [ORANGE, BLUE, GREEN, ROSE, PURPLE]
    ):
        plt.plot(
            dense_time, response(alpha, dense_time), label=f"α = {alpha:g}", color=color
        )
    save(
        output_folder, "13_hrf_parameterization.png", "Time (s)", "Normalized HRF", True
    )

    # Soft-thresholding.
    input_values = np.linspace(-4, 4, 500)
    plt.figure(figsize=(5, 4))
    plt.plot(input_values, input_values, "--", color=GRAY, label="Identity")
    plt.plot(
        input_values,
        soft_threshold(input_values, 1),
        color=BLUE,
        label="Soft thresholding (τ = 1)",
    )
    plt.axvspan(-1, 1, color=GREEN, alpha=0.08)
    save(output_folder, "14_soft_threshold.png", "Input", "Output", True)

    plt.figure(figsize=(6, 3))
    for alpha, color in zip([0.6, 1, 1.6], [ORANGE, BLUE, GREEN]):
        plt.plot(
            dense_time, response(alpha, dense_time), label=f"α = {alpha:g}", color=color
        )
    plt.axhline(1, linestyle=":", color=GRAY)
    save(output_folder, "16_restriction_temporal.png", "Time (s)", "Amplitude", True)

    plt.figure(figsize=(6, 3))
    for beta, color in zip([0.5, 1, 2], [ROSE, GREEN, PURPLE]):
        plt.plot(
            dense_time,
            beta * response(1, dense_time),
            label=f"β = {beta:g}",
            color=color,
        )
    plt.axhline(1, linestyle=":", color=GRAY)
    save(output_folder, "17_restriction_magnitude.png", "Time (s)", "Amplitude", True)

    plt.figure(figsize=(7, 3))
    for beta, line_style, color in zip(
        [0.5, 1, 2], ["-", "--", ":"], [BLUE, ORANGE, GREEN]
    ):
        plt.plot(
            short_time,
            convolve(beta * response(1), short_activation / beta),
            linestyle=line_style,
            color=color,
            label=f"{beta:g}h * z/{beta:g}",
        )
    save(output_folder, "18_scale_ambiguity.png", "Time (s)", "BOLD (a.u.)", True)


def plot_snr(output_folder, snr_values, activation_errors, hrf_errors):
    plt.figure(figsize=(7, 4))
    for name, values in activation_errors.items():
        plt.plot(snr_values, values, "o-", color=COLORS[name], label=name)
    plt.xticks(snr_values)
    save(output_folder, "05_snr.png", "SNR (dB)", "Relative activation error", True)

    plt.figure(figsize=(7, 4))
    for name, values in hrf_errors.items():
        plt.plot(snr_values, values, "o-", color=COLORS[name], label=name)
    plt.xticks(snr_values)
    save(output_folder, "05_hrf_snr.png", "SNR (dB)", "Relative HRF error", True)
