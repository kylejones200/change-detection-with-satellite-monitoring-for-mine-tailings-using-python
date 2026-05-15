#!/usr/bin/env python3
import logging

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

np.random.seed(42)
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)
FPS, N_FRAMES = 10, 100
n_samples = 300

# Generate dam monitoring data
time_days = np.arange(n_samples)
pore_pressure = (
    50 + 10 * np.sin(2 * np.pi * time_days / 30) + np.random.normal(0, 2, n_samples)
)
# Add anomaly
pore_pressure[150:180] += np.linspace(0, 20, 30)
pore_pressure[180:200] += 20

displacement = (
    0.1
    + 0.05 * np.sin(2 * np.pi * time_days / 60)
    + np.random.normal(0, 0.02, n_samples)
)
displacement[150:] += (time_days[150:] - 150) * 0.003

fig = plt.figure(figsize=(14, 8), facecolor="white")
gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)
ax1, ax2, ax3 = (
    fig.add_subplot(gs[0, :]),
    fig.add_subplot(gs[1, 0]),
    fig.add_subplot(gs[1, 1]),
)

for ax in [ax1, ax2, ax3]:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def update(frame):
    ax1.clear()
    ax2.clear()
    ax3.clear()
    end_idx = int((frame / N_FRAMES) * n_samples)

    ax1_twin = ax1.twinx()
    ax1.plot(
        time_days[:end_idx],
        pore_pressure[:end_idx],
        "blue",
        linewidth=2,
        label="Pore Pressure",
    )
    ax1_twin.plot(
        time_days[:end_idx],
        displacement[:end_idx],
        "red",
        linewidth=2,
        label="Displacement",
    )
    ax1.axhline(70, color="blue", linestyle="--", alpha=0.5)
    ax1_twin.axhline(0.3, color="red", linestyle="--", alpha=0.5)
    ax1.set_xlabel("Time (days)", fontsize=10)
    ax1.set_ylabel("Pore Pressure (kPa)", fontsize=10, color="blue")
    ax1_twin.set_ylabel("Displacement (mm)", fontsize=10, color="red")
    ax1.set_title(
        f"Tailings Dam Monitoring - Day {end_idx}", fontsize=11, fontweight="normal"
    )
    ax1.tick_params(axis="y", labelcolor="blue")
    ax1_twin.tick_params(axis="y", labelcolor="red")
    ax1.spines["top"].set_visible(False)
    ax1_twin.spines["top"].set_visible(False)

    if end_idx > 30:
        window = 30
        recent_pressure = pore_pressure[max(0, end_idx - window) : end_idx]
        ax2.plot(recent_pressure, "blue", linewidth=2)
        ax2.axhline(recent_pressure.mean(), color="black", linestyle="--", alpha=0.5)
        ax2.set_xlabel("Recent Days", fontsize=10)
        ax2.set_ylabel("Pore Pressure (kPa)", fontsize=10)
        ax2.set_title("Recent Trend", fontsize=11, fontweight="normal")
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

    current_pressure = pore_pressure[min(end_idx - 1, n_samples - 1)]
    current_displacement = displacement[min(end_idx - 1, n_samples - 1)]
    alert = current_pressure > 70 or current_displacement > 0.3
    status = "ALERT!" if alert else "Normal"
    color = "red" if alert else "green"
    ax3.text(
        0.5,
        0.7,
        status,
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
        color=color,
        transform=ax3.transAxes,
    )
    ax3.text(
        0.5,
        0.4,
        f"Pressure: {current_pressure:.1f} kPa",
        ha="center",
        va="center",
        fontsize=11,
        transform=ax3.transAxes,
    )
    ax3.text(
        0.5,
        0.2,
        f"Displacement: {current_displacement:.2f} mm",
        ha="center",
        va="center",
        fontsize=11,
        transform=ax3.transAxes,
    )
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.axis("off")
    ax3.set_title("Dam Status", fontsize=11, fontweight="normal")
    return []



def main():
    logger.info("Creating animation for Article 07...")
    anim = animation.FuncAnimation(
        fig, update, frames=N_FRAMES, interval=1000 / FPS, blit=True, repeat=True
    )
    anim.save("07_tailings_dam_animation.gif", writer="pillow", fps=FPS, dpi=100)
    logger.info("✓ Animation saved: 07_tailings_dam_animation.gif")
    plt.close()


if __name__ == "__main__":
    main()
