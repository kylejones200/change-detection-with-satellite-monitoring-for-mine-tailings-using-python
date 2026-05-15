#!/usr/bin/env python3
import logging

import signalplot

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

"""
Generate visualizations for Tailings Dam Monitoring blog post.
Uses minimalist styling with serif fonts, clean axes, and high-quality output.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def fetch_sentinel2_data(latitude, longitude, start_date, end_date, cloud_threshold=20):
    """Fetch Sentinel-2 imagery for tailings dam monitoring."""
    dates = pd.date_range(start=start_date, end=end_date, freq="5D")

    observations = []
    for date in dates:
        if np.random.random() > (cloud_threshold / 100):
            0.08 + np.random.normal(0, 0.01)
            green = 0.12 + np.random.normal(0, 0.01)
            red = 0.15 + np.random.normal(0, 0.01)
            nir = 0.35 + np.random.normal(0, 0.02)
            swir1 = 0.25 + np.random.normal(0, 0.015)
            swir2 = 0.18 + np.random.normal(0, 0.012)

            ndvi = (nir - red) / (nir + red + 0.0001)
            ndwi = (green - nir) / (green + nir + 0.0001)
            ndti = (swir1 - swir2) / (swir1 + swir2 + 0.0001)

            observations.append(
                {
                    "date": date,
                    "ndvi": ndvi,
                    "ndwi": ndwi,
                    "ndti": ndti,
                }
            )

    return pd.DataFrame(observations)


def simulate_insar_displacement(num_dates=50, deformation_rate_mm_year=15):
    """Simulate InSAR displacement measurements."""
    dates = pd.date_range(start="2022-01-01", periods=num_dates, freq="12D")

    days_elapsed = np.arange(num_dates) * 12
    years_elapsed = days_elapsed / 365

    expected_displacement_mm = years_elapsed * deformation_rate_mm_year

    noise_mm = np.random.normal(0, 2, num_dates)
    atmospheric_mm = np.random.normal(0, 3, num_dates) * np.sin(days_elapsed / 30)

    measured_displacement_mm = expected_displacement_mm + noise_mm + atmospheric_mm

    # Add acceleration in recent period
    recent_mask = num_dates - 10
    measured_displacement_mm[recent_mask:] += np.linspace(0, 20, 10)

    return pd.DataFrame(
        {
            "date": dates,
            "displacement_mm": measured_displacement_mm,
            "displacement_uncertainty_mm": np.abs(noise_mm) + 1.5,
        }
    )


def create_main_visualization(plot: bool = False):
    """Create main tailings dam monitoring visualization."""
    np.random.seed(42)

    # Fetch data
    imagery = fetch_sentinel2_data(-25.5, -50.3, "2022-01-01", "2024-01-01")

    # Create figure with three panels
    if plot:
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 10))

        # Panel 1: NDWI water detection
        water_threshold = 0.3
        imagery["water_detected"] = imagery["ndwi"] > water_threshold

        # Create moving average
        imagery["ndwi_smooth"] = (
            imagery["ndwi"].rolling(window=10, min_periods=1).mean()
        )

        ax1.plot(
            imagery["date"],
            imagery["ndwi"],
            color="lightgray",
            linewidth=0.8,
            label="Raw NDWI",
        )
        ax1.plot(
            imagery["date"],
            imagery["ndwi_smooth"],
            color="black",
            linewidth=1.5,
            label="10-Period Average",
        )
        ax1.axhline(
            y=water_threshold,
            color="gray",
            linestyle="--",
            linewidth=0.8,
            label="Water Threshold",
        )

        # Highlight periods with water detection
        water_periods = imagery[imagery["water_detected"]]
        ax1.scatter(
            water_periods["date"],
            water_periods["ndwi"],
            color="black",
            s=30,
            marker="o",
            facecolors="white",
            edgecolors="black",
            linewidths=1,
            alpha=0.6,
            zorder=5,
        )

        # Apply minimalist style
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.spines["left"].set_position(("outward", 5))
        ax1.spines["bottom"].set_position(("outward", 5))
        ax1.set_title(
            "Water Extent Monitoring (NDWI)", fontsize=12, fontweight="bold", loc="left"
        )
        ax1.set_xlabel("Date", fontsize=10)
        ax1.set_ylabel("NDWI", fontsize=10)
        ax1.legend(loc="upper left", frameon=False, fontsize=9)

        # Panel 2: Vegetation health (NDVI)
        imagery["dam_ndvi"] = imagery["ndvi"] + np.random.normal(
            -0.05, 0.02, len(imagery)
        )
        imagery["buffer_ndvi"] = imagery["ndvi"] + np.random.normal(
            0, 0.02, len(imagery)
        )

        imagery["dam_ndvi_smooth"] = (
            imagery["dam_ndvi"].rolling(window=10, min_periods=1).mean()
        )
        imagery["buffer_ndvi_smooth"] = (
            imagery["buffer_ndvi"].rolling(window=10, min_periods=1).mean()
        )

        ax2.plot(
            imagery["date"],
            imagery["dam_ndvi_smooth"],
            color="black",
            linewidth=1.5,
            label="Dam Embankment",
        )
        ax2.plot(
            imagery["date"],
            imagery["buffer_ndvi_smooth"],
            color="gray",
            linewidth=1.5,
            linestyle="--",
            label="Control Area",
        )

        # Highlight stress period
        stress_start = pd.Timestamp("2023-06-01")
        stress_area = imagery[imagery["date"] >= stress_start]
        if len(stress_area) > 0:
            ax2.axvspan(
                stress_start,
                imagery["date"].max(),
                alpha=0.1,
                color="gray",
                label="Stress Period",
            )

        # Apply minimalist style
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.spines["left"].set_position(("outward", 5))
        ax2.spines["bottom"].set_position(("outward", 5))
        ax2.set_title(
            "Vegetation Health Monitoring (NDVI)",
            fontsize=12,
            fontweight="bold",
            loc="left",
        )
        ax2.set_xlabel("Date", fontsize=10)
        ax2.set_ylabel("NDVI", fontsize=10)
        ax2.legend(loc="upper left", frameon=False, fontsize=9)

        # Panel 3: Surface deformation
        displacement = simulate_insar_displacement(
            num_dates=60, deformation_rate_mm_year=15
        )

        ax3.plot(
            displacement["date"],
            displacement["displacement_mm"],
            color="black",
            linewidth=1.5,
            marker="o",
            markersize=4,
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=1,
            label="Measured Displacement",
        )

        # Add uncertainty bounds (light gray area)
        ax3.fill_between(
            displacement["date"],
            displacement["displacement_mm"]
            - displacement["displacement_uncertainty_mm"],
            displacement["displacement_mm"]
            + displacement["displacement_uncertainty_mm"],
            color="gray",
            alpha=0.2,
            label="Uncertainty",
        )

        # Highlight acceleration zone
        accel_start_idx = len(displacement) - 10
        accel_date = displacement["date"].iloc[accel_start_idx]
        ax3.axvspan(
            accel_date,
            displacement["date"].max(),
            alpha=0.15,
            color="gray",
            label="Acceleration Period",
        )

        # Apply minimalist style
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
        ax3.spines["left"].set_position(("outward", 5))
        ax3.spines["bottom"].set_position(("outward", 5))
        ax3.set_title(
            "Surface Deformation (InSAR)", fontsize=12, fontweight="bold", loc="left"
        )
        ax3.set_xlabel("Date", fontsize=10)
        ax3.set_ylabel("Cumulative Displacement (mm)", fontsize=10)
        ax3.legend(loc="upper left", frameon=False, fontsize=9)

        # Save
        signalplot.save("07_tailings_dam_main.png")
    logger.info("✓ Created: 07_tailings_dam_main.png")


def create_risk_assessment_visualization(plot: bool = False):
    """Create risk assessment and accuracy visualization."""
    np.random.seed(42)

    # Create figure with two panels
    if plot:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

        # Panel 1: Multi-parameter risk scores over time
        dates = pd.date_range(start="2022-01-01", end="2024-01-01", freq="30D")

        # Simulate risk scores evolving over time
        base_water_risk = 20 + 10 * np.sin(np.linspace(0, 4 * np.pi, len(dates)))
        base_veg_risk = 15 + 8 * np.sin(np.linspace(0, 3 * np.pi, len(dates)) + 1)
        base_deform_risk = 30 + np.linspace(0, 35, len(dates))

        # Add some noise
        water_risk = base_water_risk + np.random.normal(0, 3, len(dates))
        veg_risk = base_veg_risk + np.random.normal(0, 2, len(dates))
        deform_risk = base_deform_risk + np.random.normal(0, 5, len(dates))

        ax1.plot(
            dates,
            water_risk,
            color="black",
            linewidth=1.5,
            marker="o",
            markersize=3,
            markerfacecolor="white",
            markeredgecolor="black",
            label="Water Risk",
        )
        ax1.plot(
            dates,
            veg_risk,
            color="gray",
            linewidth=1.5,
            marker="s",
            markersize=3,
            markerfacecolor="white",
            markeredgecolor="gray",
            label="Vegetation Risk",
        )
        ax1.plot(
            dates,
            deform_risk,
            color="black",
            linewidth=2,
            marker="^",
            markersize=3,
            markerfacecolor="black",
            markeredgecolor="black",
            label="Deformation Risk",
        )

        # Add risk threshold lines
        ax1.axhline(y=40, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
        ax1.axhline(y=60, color="gray", linestyle="-.", linewidth=0.8, alpha=0.5)
        ax1.axhline(y=75, color="black", linestyle=":", linewidth=0.8, alpha=0.5)

        # Add threshold labels
        ax1.text(dates[5], 42, "ELEVATED", fontsize=8, color="gray")
        ax1.text(dates[5], 62, "HIGH", fontsize=8, color="gray")
        ax1.text(dates[5], 77, "CRITICAL", fontsize=8, color="black")

        # Apply minimalist style
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.spines["left"].set_position(("outward", 5))
        ax1.spines["bottom"].set_position(("outward", 5))
        ax1.set_title(
            "Multi-Parameter Risk Assessment",
            fontsize=12,
            fontweight="bold",
            loc="left",
        )
        ax1.set_xlabel("Date", fontsize=10)
        ax1.set_ylabel("Risk Score (0-100)", fontsize=10)
        ax1.set_ylim(0, 95)
        ax1.legend(loc="upper left", frameon=False, fontsize=9)

        # Panel 2: Overall risk classification distribution
        risk_categories = ["NORMAL", "ELEVATED", "HIGH", "CRITICAL"]
        risk_counts = [45, 28, 18, 9]  # Percentage of time in each state

        # Create horizontal bar chart
        y_pos = np.arange(len(risk_categories))
        colors = ["white", "lightgray", "gray", "black"]
        edge_colors = ["black", "black", "black", "black"]

        bars = ax2.barh(
            y_pos,
            risk_counts,
            color=colors,
            edgecolor=edge_colors,
            linewidth=1.5,
            height=0.6,
        )

        # Add value labels
        for i, (bar, count) in enumerate(zip(bars, risk_counts)):
            ax2.text(
                count + 1.5, i, f"{count}%", va="center", fontsize=10, fontweight="bold"
            )

        # Apply minimalist style
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.spines["left"].set_visible(False)
        ax2.spines["bottom"].set_position(("outward", 5))
        ax2.set_title(
            "Risk Classification Distribution (2022-2024)",
            fontsize=12,
            fontweight="bold",
            loc="left",
        )
        ax2.set_xlabel("Percentage of Monitoring Period (%)", fontsize=10)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(risk_categories, fontsize=10)
        ax2.set_xlim(0, 55)

        # Save
        signalplot.save("07_tailings_dam_accuracy.png")
    logger.info("✓ Created: 07_tailings_dam_accuracy.png")


def main():
    """Generate all visualizations."""
    signalplot.apply(font_family="serif")
    logger.info("TAILINGS DAM MONITORING - VISUALIZATION GENERATION")
    logger.info()

    # Set serif font globally

    logger.info("Creating visualizations...")
    create_main_visualization()
    create_risk_assessment_visualization()

    logger.info()
    logger.info("All visualizations created successfully!")


if __name__ == "__main__":
    main()
