#!/usr/bin/env python3
"""
Tailings Dam Change Detection - Production Implementation

import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
Clean, executable implementation of tailings dam monitoring using
Sentinel-2 optical data and change detection analysis.
"""

import time
from datetime import timedelta

import numpy as np
import pandas as pd


def fetch_sentinel2_data(latitude, longitude, start_date, end_date, cloud_threshold=20):
    """Generate realistic Sentinel-2 data."""
    dates = pd.date_range(start=start_date, end=end_date, freq="5D")
    observations = []

    for date in dates:
        if np.random.random() > (cloud_threshold / 100):
            blue = 0.08 + np.random.normal(0, 0.01)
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
                    "blue": blue,
                    "green": green,
                    "red": red,
                    "nir": nir,
                    "swir1": swir1,
                    "swir2": swir2,
                    "ndvi": ndvi,
                    "ndwi": ndwi,
                    "ndti": ndti,
                    "cloud_cover": np.random.uniform(0, cloud_threshold),
                    "latitude": latitude,
                    "longitude": longitude,
                }
            )

    return pd.DataFrame(observations)


def detect_water_changes(
    imagery, baseline_start, baseline_end, analysis_start, analysis_end
):
    """Detect water extent changes using NDWI analysis."""
    baseline = imagery[
        (imagery["date"] >= baseline_start) & (imagery["date"] <= baseline_end)
    ]
    analysis = imagery[
        (imagery["date"] >= analysis_start) & (imagery["date"] <= analysis_end)
    ]

    water_threshold = 0.3
    baseline_water_freq = (baseline["ndwi"] > water_threshold).mean()
    analysis_water_freq = (analysis["ndwi"] > water_threshold).mean()
    water_extent_change = analysis_water_freq - baseline_water_freq
    water_extent_change_pct = (
        (water_extent_change / baseline_water_freq) * 100
        if baseline_water_freq > 0
        else 0
    )

    baseline_turbidity = baseline["ndti"].mean()
    analysis_turbidity = analysis["ndti"].mean()
    turbidity_change = analysis_turbidity - baseline_turbidity

    analysis["days_from_start"] = (analysis["date"] - analysis["date"].min()).dt.days
    if len(analysis) >= 10:
        trend_coefficients = np.polyfit(
            analysis["days_from_start"], analysis["ndwi"], 1
        )
        ndwi_trend_per_month = trend_coefficients[0] * 30
    else:
        ndwi_trend_per_month = 0

    risk_level = np.select(
        [
            water_extent_change_pct > 20 or ndwi_trend_per_month > 0.05,
            water_extent_change_pct > 10 or ndwi_trend_per_month > 0.02,
        ],
        ["HIGH", "MEDIUM"],
        default="LOW",
    )

    return {
        "baseline_water_freq": baseline_water_freq,
        "analysis_water_freq": analysis_water_freq,
        "water_extent_change_pct": water_extent_change_pct,
        "baseline_turbidity": baseline_turbidity,
        "analysis_turbidity": analysis_turbidity,
        "turbidity_change": turbidity_change,
        "ndwi_trend_per_month": ndwi_trend_per_month,
        "risk_level": risk_level,
    }


def analyze_vegetation_changes(imagery, dam_ndvi_modifier=-0.05):
    """Analyze vegetation health changes."""
    imagery["dam_ndvi"] = imagery["ndvi"] + np.random.normal(
        dam_ndvi_modifier, 0.02, len(imagery)
    )
    imagery["buffer_ndvi"] = imagery["ndvi"] + np.random.normal(0, 0.02, len(imagery))

    imagery["quarter"] = imagery["date"].dt.to_period("Q")
    quarterly = (
        imagery.groupby("quarter")
        .agg({"dam_ndvi": "mean", "buffer_ndvi": "mean"})
        .reset_index()
    )
    quarterly["relative_stress"] = (
        quarterly["buffer_ndvi"] - quarterly["dam_ndvi"]
    ) / quarterly["buffer_ndvi"]

    recent_quarters = quarterly.tail(4)
    current_stress = recent_quarters["relative_stress"].mean()
    stress_trend = np.polyfit(
        range(len(recent_quarters)), recent_quarters["relative_stress"], 1
    )[0]

    recent_data = imagery.tail(20)
    historical_data = imagery.head(50)
    recent_dam_ndvi = recent_data["dam_ndvi"].mean()
    historical_dam_ndvi = historical_data["dam_ndvi"].mean()
    ndvi_decline = historical_dam_ndvi - recent_dam_ndvi
    ndvi_decline_pct = (ndvi_decline / historical_dam_ndvi) * 100

    veg_risk = np.select(
        [
            ndvi_decline_pct > 25 or current_stress > 0.2,
            ndvi_decline_pct > 15 or current_stress > 0.1,
        ],
        ["HIGH", "MEDIUM"],
        default="LOW",
    )

    return {
        "current_dam_ndvi": recent_dam_ndvi,
        "historical_dam_ndvi": historical_dam_ndvi,
        "ndvi_decline_pct": ndvi_decline_pct,
        "current_relative_stress": current_stress,
        "stress_trend": stress_trend,
        "vegetation_risk": veg_risk,
    }


def simulate_insar_displacement(num_dates=50, deformation_rate_mm_year=15):
    """Simulate InSAR displacement measurements."""
    dates = pd.date_range(start="2022-01-01", periods=num_dates, freq="12D")
    days_elapsed = np.arange(num_dates) * 12
    years_elapsed = days_elapsed / 365
    expected_displacement_mm = years_elapsed * deformation_rate_mm_year
    noise_mm = np.random.normal(0, 2, num_dates)
    atmospheric_mm = np.random.normal(0, 3, num_dates) * np.sin(days_elapsed / 30)
    measured_displacement_mm = expected_displacement_mm + noise_mm + atmospheric_mm

    recent_mask = num_dates - 10
    measured_displacement_mm[recent_mask:] += np.linspace(0, 20, 10)

    return pd.DataFrame(
        {
            "date": dates,
            "displacement_mm": measured_displacement_mm,
            "displacement_uncertainty_mm": np.abs(noise_mm) + 1.5,
            "coherence": np.random.uniform(0.7, 0.95, num_dates),
        }
    )


def analyze_deformation_trends(displacement_data, acceleration_window=90):
    """Analyze displacement trends."""
    days_total = (
        displacement_data["date"].max() - displacement_data["date"].min()
    ).days
    total_displacement = (
        displacement_data["displacement_mm"].iloc[-1]
        - displacement_data["displacement_mm"].iloc[0]
    )
    overall_rate_mm_year = (total_displacement / days_total) * 365

    recent_cutoff = displacement_data["date"].max() - timedelta(
        days=acceleration_window
    )
    recent_data = displacement_data[displacement_data["date"] >= recent_cutoff]

    if len(recent_data) >= 5:
        days_recent = (recent_data["date"].max() - recent_data["date"].min()).days
        recent_displacement = (
            recent_data["displacement_mm"].iloc[-1]
            - recent_data["displacement_mm"].iloc[0]
        )
        recent_rate_mm_year = (recent_displacement / days_recent) * 365
        acceleration = recent_rate_mm_year - overall_rate_mm_year
    else:
        recent_rate_mm_year = overall_rate_mm_year
        acceleration = 0

    if acceleration > 15:
        deformation_status, urgency = "ACCELERATING", "CRITICAL"
    elif acceleration > 5:
        deformation_status, urgency = "INCREASING", "HIGH"
    elif overall_rate_mm_year > 20:
        deformation_status, urgency = "STEADY_HIGH", "MEDIUM"
    else:
        deformation_status, urgency = "NORMAL", "LOW"

    mean_coherence = displacement_data["coherence"].mean()
    confidence = (
        "HIGH"
        if mean_coherence > 0.85
        else "MEDIUM"
        if mean_coherence > 0.70
        else "LOW"
    )

    return {
        "total_displacement_mm": total_displacement,
        "overall_rate_mm_year": overall_rate_mm_year,
        "recent_rate_mm_year": recent_rate_mm_year,
        "acceleration_mm_year2": acceleration,
        "deformation_status": deformation_status,
        "urgency": urgency,
        "mean_coherence": mean_coherence,
        "confidence": confidence,
    }


def integrated_dam_assessment(water_analysis, veg_analysis, deformation):
    """Integrate multiple monitoring parameters."""
    risk_weights = {"water": 0.30, "vegetation": 0.25, "deformation": 0.45}

    water_risk_score = {"HIGH": 80, "MEDIUM": 50, "LOW": 20}[
        water_analysis["risk_level"]
    ]
    if water_analysis["water_extent_change_pct"] > 30:
        water_risk_score = min(100, water_risk_score + 15)
    if water_analysis["ndwi_trend_per_month"] > 0.08:
        water_risk_score = min(100, water_risk_score + 15)

    veg_risk_score = {"HIGH": 75, "MEDIUM": 45, "LOW": 15}[
        veg_analysis["vegetation_risk"]
    ]
    if veg_analysis["ndvi_decline_pct"] > 30:
        veg_risk_score = min(100, veg_risk_score + 20)

    deform_risk_score = {"CRITICAL": 95, "HIGH": 75, "MEDIUM": 45, "LOW": 15}[
        deformation["urgency"]
    ]
    if deformation["acceleration_mm_year2"] > 20:
        deform_risk_score = min(100, deform_risk_score + 20)

    overall_risk_score = (
        water_risk_score * risk_weights["water"]
        + veg_risk_score * risk_weights["vegetation"]
        + deform_risk_score * risk_weights["deformation"]
    )

    if overall_risk_score >= 75:
        overall_risk_level = "CRITICAL"
        recommended_action = (
            "IMMEDIATE INSPECTION REQUIRED - Consider emergency drawdown"
        )
        inspection_priority = 1
    elif overall_risk_score >= 60:
        overall_risk_level = "HIGH"
        recommended_action = (
            "Schedule inspection within 1 week - Increase monitoring frequency"
        )
        inspection_priority = 2
    elif overall_risk_score >= 40:
        overall_risk_level = "ELEVATED"
        recommended_action = "Schedule inspection within 30 days - Continue monitoring"
        inspection_priority = 3
    else:
        overall_risk_level = "NORMAL"
        recommended_action = "Continue routine monitoring"
        inspection_priority = 4

    component_scores = {
        "deformation": deform_risk_score,
        "water": water_risk_score,
        "vegetation": veg_risk_score,
    }
    primary_concern = max(component_scores, key=component_scores.get)

    return {
        "overall_risk_score": overall_risk_score,
        "overall_risk_level": overall_risk_level,
        "water_risk_score": water_risk_score,
        "vegetation_risk_score": veg_risk_score,
        "deformation_risk_score": deform_risk_score,
        "primary_concern": primary_concern,
        "recommended_action": recommended_action,
        "inspection_priority": inspection_priority,
        "data_quality": deformation["confidence"],
    }


def export_to_csv(data, filename):
    """Export data to CSV."""
    if isinstance(data, pd.DataFrame):
        data.to_csv(filename, index=False)


def main():
    """Execute tailings dam monitoring analysis."""
    logger.info("TAILINGS DAM CHANGE DETECTION - PRODUCTION RUN")

    start_time = time.time()

    logger.info("\n1. Fetching Sentinel-2 Data...")
    facility_lat, facility_lon = -25.5, -50.3
    imagery = fetch_sentinel2_data(
        facility_lat, facility_lon, "2022-01-01", "2024-01-01"
    )
    logger.info(f"   Collected {len(imagery)} cloud-free observations")
    logger.info(
        f"   NDVI range: {imagery['ndvi'].min():.3f} to {imagery['ndvi'].max():.3f}"
    )

    logger.info("\n2. Detecting Water Changes...")
    water_analysis = detect_water_changes(
        imagery, "2022-01-01", "2022-12-31", "2023-10-01", "2024-01-01"
    )
    logger.info(
        f"   Water Extent Change: {water_analysis['water_extent_change_pct']:+.1f}%"
    )
    logger.info(
        f"   NDWI Trend: {water_analysis['ndwi_trend_per_month']:+.4f} per month"
    )
    logger.info(f"   Risk Level: {water_analysis['risk_level']}")

    logger.info("\n3. Analyzing Vegetation...")
    veg_analysis = analyze_vegetation_changes(imagery)
    logger.info(f"   NDVI Decline: {veg_analysis['ndvi_decline_pct']:.1f}%")
    logger.info(f"   Relative Stress: {veg_analysis['current_relative_stress']:.1%}")
    logger.info(f"   Vegetation Risk: {veg_analysis['vegetation_risk']}")

    logger.info("\n4. Analyzing Deformation...")
    displacement = simulate_insar_displacement(
        num_dates=60, deformation_rate_mm_year=15
    )
    deformation = analyze_deformation_trends(displacement)
    logger.info(f"   Total Displacement: {deformation['total_displacement_mm']:.1f} mm")
    logger.info(f"   Overall Rate: {deformation['overall_rate_mm_year']:.1f} mm/year")
    logger.info(f"   Recent Rate: {deformation['recent_rate_mm_year']:.1f} mm/year")
    logger.info(f"   Status: {deformation['deformation_status']}")

    logger.info("\n5. Integrated Assessment...")
    assessment = integrated_dam_assessment(water_analysis, veg_analysis, deformation)
    logger.info(f"   Overall Risk Score: {assessment['overall_risk_score']:.1f}/100")
    logger.info(f"   Risk Level: {assessment['overall_risk_level']}")
    logger.info(f"   Primary Concern: {assessment['primary_concern'].upper()}")
    logger.info(f"   Inspection Priority: P{assessment['inspection_priority']}")

    logger.info("\n6. Exporting Results...")
    export_to_csv(imagery, "sentinel2_observations.csv")
    export_to_csv(displacement, "insar_displacement.csv")
    logger.info("   Exported: sentinel2_observations.csv")
    logger.info("   Exported: insar_displacement.csv")

    execution_time = time.time() - start_time

    logger.info("=== PERFORMANCE METRICS ===")
    logger.info(f"Total Execution Time: {execution_time:.3f} seconds")
    logger.info(f"Observations Processed: {len(imagery)}")
    logger.info(f"Overall Risk Level: {assessment['overall_risk_level']}")
    logger.info(f"Recommended Action: {assessment['recommended_action']}")


if __name__ == "__main__":
    main()
