from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_var_violations(
    dates: pd.DatetimeIndex,
    realized_losses: np.ndarray,
    var_series: np.ndarray,
    violations: np.ndarray,
    ticker: str,
    alpha: float,
    model_name: str = "EWMA-Normal",
    save_path: str | Path | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot 1-day realized dollar losses against forecast VaR with breach markers."""
    fig, ax = plt.subplots(figsize=(12, 4.5))

    ax.plot(dates, realized_losses, color="#4a5568", linewidth=0.7, alpha=0.75, label="Realized 1-Day Loss ($)")
    ax.plot(dates, var_series, color="#2b6cb0", linewidth=1.2, label=f"{int(alpha * 100)}% VaR ({model_name})")

    breach_mask = violations == 1
    ax.scatter(
        dates[breach_mask],
        realized_losses[breach_mask],
        color="#c53030",
        s=18,
        zorder=5,
        label=f"Breaches (n={int(breach_mask.sum())}, {breach_mask.mean():.2%})",
    )

    ax.axhline(0, color="#a0aec0", linewidth=0.6, linestyle="--")
    ax.set_title(f"{ticker} — Walk-Forward {int(alpha * 100)}% 1-Day VaR Backtest ({model_name})")
    ax.set_ylabel("Dollar Loss ($)")
    ax.legend(frameon=True, loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    return fig, ax


def plot_model_comparison_bar(
    summary_df: pd.DataFrame,
    alpha: float,
    save_path: str | Path | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Bar chart comparing observed violation rates across models against the target rate."""
    target = 1.0 - alpha
    pivoted = summary_df.pivot(index="Ticker", columns="Model", values="Violation Rate")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    pivoted.plot(kind="bar", ax=ax, width=0.75, edgecolor="black", linewidth=0.5)
    ax.axhline(target, color="#c53030", linestyle="--", linewidth=1.4, label=f"Target Rate ({target:.1%})")

    ax.set_title(f"Observed Breach Rates vs Target ({int(alpha * 100)}% VaR)")
    ax.set_ylabel("Violation Rate")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(frameon=True)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    return fig, ax