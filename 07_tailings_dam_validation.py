#!/usr/bin/env python3
"""
Validation script for Tailings Dam Monitoring blog code.
Tests all functions to ensure they run without errors.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
# Import Tufte plotting utilities
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from tda_utils import setup_tufte_plot, TufteColors


def fetch_sentinel2_data(latitude, longitude, start_date, end_date, cloud_threshold=20):
    """Fetch Sentinel-2 imagery for tailings dam monitoring."""
    dates = pd.date_range(start=start_date, end=end_date, freq='5D')
    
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
            
            observations.append({
                'date': date,
                'blue': blue,
                'green': green,
                'red': red,
                'nir': nir,
                'swir1': swir1,
                'swir2': swir2,
                'ndvi': ndvi,
                'ndwi': ndwi,
                'ndti': ndti,
                'cloud_cover': np.random.uniform(0, cloud_threshold),
                'latitude': latitude,
                'longitude': longitude
            })
    
    return pd.DataFrame(observations)

def detect_water_changes(imagery, baseline_start, baseline_end, analysis_start, analysis_end):
    """Detect water extent changes using NDWI analysis."""
    baseline = imagery[
        (imagery['date'] >= baseline_start) & 
        (imagery['date'] <= baseline_end)
    ]
    
    analysis = imagery[
        (imagery['date'] >= analysis_start) & 
        (imagery['date'] <= analysis_end)
    ]
    
    water_threshold = 0.3
    
    baseline_water_freq = (baseline['ndwi'] > water_threshold).mean()
    analysis_water_freq = (analysis['ndwi'] > water_threshold).mean()
    
    # Pythonic safe division
    water_extent_change = analysis_water_freq - baseline_water_freq
    water_extent_change_pct = (water_extent_change / max(baseline_water_freq, 0.0001)) * 100
    
    baseline_turbidity = baseline['ndti'].mean()
    analysis_turbidity = analysis['ndti'].mean()
    turbidity_change = analysis_turbidity - baseline_turbidity
    
    analysis = analysis.copy()
    analysis['days_from_start'] = (analysis['date'] - analysis['date'].min()).dt.days
    if len(analysis) >= 10:
        trend_coefficients = np.polyfit(analysis['days_from_start'], analysis['ndwi'], 1)
        ndwi_trend_per_month = trend_coefficients[0] * 30
    else:
        ndwi_trend_per_month = 0
    
    # Pythonic risk assessment with scoring
    water_risk_score = max(
        water_extent_change_pct,
        ndwi_trend_per_month * 400
    )
    risk_level = pd.cut([water_risk_score], 
                       bins=[-np.inf, 10, 20, np.inf],
                       labels=['LOW', 'MEDIUM', 'HIGH'])[0]
    
    return {
        'baseline_water_freq': baseline_water_freq,
        'analysis_water_freq': analysis_water_freq,
        'water_extent_change_pct': water_extent_change_pct,
        'baseline_turbidity': baseline_turbidity,
        'analysis_turbidity': analysis_turbidity,
        'turbidity_change': turbidity_change,
        'ndwi_trend_per_month': ndwi_trend_per_month,
        'risk_level': risk_level,
        'baseline_observations': len(baseline),
        'analysis_observations': len(analysis)
    }

def analyze_vegetation_changes(imagery, dam_area_pixels=None, buffer_area_pixels=None):
    """Analyze vegetation health changes around tailings facility."""
    dam_ndvi_modifier = -0.05
    
    imagery = imagery.copy()
    imagery['dam_ndvi'] = imagery['ndvi'] + np.random.normal(dam_ndvi_modifier, 0.02, len(imagery))
    imagery['buffer_ndvi'] = imagery['ndvi'] + np.random.normal(0, 0.02, len(imagery))
    
    imagery['quarter'] = imagery['date'].dt.to_period('Q')
    quarterly = imagery.groupby('quarter').agg({
        'dam_ndvi': 'mean',
        'buffer_ndvi': 'mean',
        'ndvi': 'mean'
    }).reset_index()
    
    quarterly['relative_stress'] = (quarterly['buffer_ndvi'] - quarterly['dam_ndvi']) / quarterly['buffer_ndvi']
    
    recent_quarters = quarterly.tail(4)
    current_stress = recent_quarters['relative_stress'].mean()
    stress_trend = np.polyfit(range(len(recent_quarters)), recent_quarters['relative_stress'], 1)[0]
    
    recent_data = imagery.tail(20)
    historical_data = imagery.head(50)
    
    recent_dam_ndvi = recent_data['dam_ndvi'].mean()
    historical_dam_ndvi = historical_data['dam_ndvi'].mean()
    ndvi_decline = historical_dam_ndvi - recent_dam_ndvi
    ndvi_decline_pct = (ndvi_decline / historical_dam_ndvi) * 100
    
    # Pythonic risk assessment
    veg_risk_score = max(ndvi_decline_pct, current_stress * 100)
    veg_risk = pd.cut([veg_risk_score], 
                     bins=[-np.inf, 15, 25, np.inf],
                     labels=['LOW', 'MEDIUM', 'HIGH'])[0]
    
    return {
        'current_dam_ndvi': recent_dam_ndvi,
        'historical_dam_ndvi': historical_dam_ndvi,
        'ndvi_decline_pct': ndvi_decline_pct,
        'current_relative_stress': current_stress,
        'stress_trend': stress_trend,
        'vegetation_risk': veg_risk,
        'quarters_analyzed': len(quarterly)
    }

def simulate_insar_displacement(num_dates=50, deformation_rate_mm_year=15):
    """Simulate InSAR displacement measurements for tailings dam."""
    dates = pd.date_range(start='2022-01-01', periods=num_dates, freq='12D')
    
    days_elapsed = np.arange(num_dates) * 12
    years_elapsed = days_elapsed / 365
    
    expected_displacement_mm = years_elapsed * deformation_rate_mm_year
    
    noise_mm = np.random.normal(0, 2, num_dates)
    atmospheric_mm = np.random.normal(0, 3, num_dates) * np.sin(days_elapsed / 30)
    
    measured_displacement_mm = expected_displacement_mm + noise_mm + atmospheric_mm
    
    recent_mask = num_dates - 10
    measured_displacement_mm[recent_mask:] += np.linspace(0, 20, 10)
    
    displacement_data = pd.DataFrame({
        'date': dates,
        'displacement_mm': measured_displacement_mm,
        'displacement_uncertainty_mm': np.abs(noise_mm) + 1.5,
        'coherence': np.random.uniform(0.7, 0.95, num_dates)
    })
    
    return displacement_data

def analyze_deformation_trends(displacement_data, acceleration_window=90):
    """Analyze displacement trends to detect accelerating deformation."""
    days_total = (displacement_data['date'].max() - displacement_data['date'].min()).days
    total_displacement = displacement_data['displacement_mm'].iloc[-1] - displacement_data['displacement_mm'].iloc[0]
    overall_rate_mm_year = (total_displacement / days_total) * 365
    
    recent_cutoff = displacement_data['date'].max() - timedelta(days=acceleration_window)
    recent_data = displacement_data[displacement_data['date'] >= recent_cutoff]
    
    if len(recent_data) >= 5:
        days_recent = (recent_data['date'].max() - recent_data['date'].min()).days
        recent_displacement = recent_data['displacement_mm'].iloc[-1] - recent_data['displacement_mm'].iloc[0]
        recent_rate_mm_year = (recent_displacement / days_recent) * 365
        
        acceleration = recent_rate_mm_year - overall_rate_mm_year
    else:
        recent_rate_mm_year = overall_rate_mm_year
        acceleration = 0
    
    # Pythonic velocity change detection
    deformation_score = max(acceleration, overall_rate_mm_year - 10)
    
    deformation_status_map = pd.cut([deformation_score], 
                                    bins=[-np.inf, 5, 10, 15, np.inf],
                                    labels=['NORMAL', 'STEADY_HIGH', 'INCREASING', 'ACCELERATING'])[0]
    
    urgency_map = {
        'NORMAL': 'LOW',
        'STEADY_HIGH': 'MEDIUM', 
        'INCREASING': 'HIGH',
        'ACCELERATING': 'CRITICAL'
    }
    deformation_status = deformation_status_map
    urgency = urgency_map[deformation_status]
    
    # Pythonic confidence assessment
    mean_coherence = displacement_data['coherence'].mean()
    confidence = pd.cut([mean_coherence], 
                       bins=[0, 0.70, 0.85, 1.0],
                       labels=['LOW', 'MEDIUM', 'HIGH'])[0]
    
    return {
        'total_displacement_mm': total_displacement,
        'overall_rate_mm_year': overall_rate_mm_year,
        'recent_rate_mm_year': recent_rate_mm_year,
        'acceleration_mm_year2': acceleration,
        'deformation_status': deformation_status,
        'urgency': urgency,
        'mean_coherence': mean_coherence,
        'confidence': confidence,
        'measurements': len(displacement_data)
    }

def integrated_dam_assessment(water_analysis, veg_analysis, deformation, imagery_data):
    """Integrate multiple monitoring parameters for comprehensive risk assessment."""
    risk_weights = {
        'water': 0.30,
        'vegetation': 0.25,
        'deformation': 0.45
    }
    
    # Water risk score (Pythonic)
    risk_level_scores = {'LOW': 20, 'MEDIUM': 50, 'HIGH': 80}
    water_risk_score = risk_level_scores[water_analysis['risk_level']]
    
    water_risk_score += (
        (15 if water_analysis['water_extent_change_pct'] > 30 else 0) +
        (15 if water_analysis['ndwi_trend_per_month'] > 0.08 else 0)
    )
    water_risk_score = min(100, water_risk_score)
    
    # Vegetation risk score (Pythonic)
    veg_risk_scores = {'LOW': 15, 'MEDIUM': 45, 'HIGH': 75}
    veg_risk_score = veg_risk_scores[veg_analysis['vegetation_risk']]
    
    veg_risk_score += (20 if veg_analysis['ndvi_decline_pct'] > 30 else 0)
    veg_risk_score = min(100, veg_risk_score)
    
    # Deformation risk score (Pythonic)
    deform_urgency_scores = {'LOW': 15, 'MEDIUM': 45, 'HIGH': 75, 'CRITICAL': 95}
    deform_risk_score = deform_urgency_scores[deformation['urgency']]
    
    deform_risk_score += (20 if deformation['acceleration_mm_year2'] > 20 else 0)
    deform_risk_score = min(100, deform_risk_score)
    
    # Calculate weighted overall risk
    overall_risk_score = (
        water_risk_score * risk_weights['water'] +
        veg_risk_score * risk_weights['vegetation'] +
        deform_risk_score * risk_weights['deformation']
    )
    
    # Pythonic overall risk classification
    overall_risk_level = pd.cut([overall_risk_score],
                                bins=[-np.inf, 40, 60, 75, np.inf],
                                labels=['NORMAL', 'ELEVATED', 'HIGH', 'CRITICAL'])[0]
    
    action_map = {
        'NORMAL': 'Continue routine monitoring',
        'ELEVATED': 'Schedule inspection within 30 days - Continue monitoring',
        'HIGH': 'Schedule inspection within 1 week - Increase monitoring frequency',
        'CRITICAL': 'IMMEDIATE INSPECTION REQUIRED - Consider emergency drawdown'
    }
    priority_map = {'NORMAL': 4, 'ELEVATED': 3, 'HIGH': 2, 'CRITICAL': 1}
    
    recommended_action = action_map[overall_risk_level]
    inspection_priority = priority_map[overall_risk_level]
    
    component_scores = {
        'deformation': deform_risk_score,
        'water': water_risk_score,
        'vegetation': veg_risk_score
    }
    primary_concern = max(component_scores, key=component_scores.get)
    
    return {
        'overall_risk_score': overall_risk_score,
        'overall_risk_level': overall_risk_level,
        'water_risk_score': water_risk_score,
        'vegetation_risk_score': veg_risk_score,
        'deformation_risk_score': deform_risk_score,
        'primary_concern': primary_concern,
        'recommended_action': recommended_action,
        'inspection_priority': inspection_priority,
        'assessment_date': datetime.now(),
        'data_quality': deformation['confidence']
    }

def main():
    """Run validation tests."""
    logger.info("=" * 70)
    logger.info("TAILINGS DAM MONITORING - CODE VALIDATION")
    logger.info("=" * 70)
    
    # Set seed for reproducibility
    np.random.seed(42)
    
    logger.info("\n1. Testing Sentinel-2 data fetch...")
    facility_lat, facility_lon = -25.5, -50.3
    imagery = fetch_sentinel2_data(facility_lat, facility_lon, '2022-01-01', '2024-01-01')
    logger.info(f"   ✓ Collected {len(imagery)} cloud-free observations")
    logger.info(f"   ✓ NDVI range: {imagery['ndvi'].min():.3f} to {imagery['ndvi'].max():.3f}")
    
    logger.info("\n2. Testing water change detection...")
    water_analysis = detect_water_changes(
        imagery,
        '2022-01-01', '2022-12-31',
        '2023-10-01', '2024-01-01'
    )
    logger.info(f"   ✓ Risk Level: {water_analysis['risk_level']}")
    logger.info(f"   ✓ Water Extent Change: {water_analysis['water_extent_change_pct']:+.1f}%")
    
    logger.info("\n3. Testing vegetation analysis...")
    veg_analysis = analyze_vegetation_changes(imagery)
    logger.info(f"   ✓ Vegetation Risk: {veg_analysis['vegetation_risk']}")
    logger.info(f"   ✓ NDVI Decline: {veg_analysis['ndvi_decline_pct']:.1f}%")
    
    logger.info("\n4. Testing deformation analysis...")
    displacement = simulate_insar_displacement(num_dates=60, deformation_rate_mm_year=15)
    deformation = analyze_deformation_trends(displacement)
    logger.info(f"   ✓ Deformation Status: {deformation['deformation_status']}")
    logger.info(f"   ✓ Urgency: {deformation['urgency']}")
    logger.info(f"   ✓ Confidence: {deformation['confidence']}")
    
    logger.info("\n5. Testing integrated assessment...")
    assessment = integrated_dam_assessment(water_analysis, veg_analysis, deformation, imagery)
    logger.info(f"   ✓ Overall Risk Level: {assessment['overall_risk_level']}")
    logger.info(f"   ✓ Overall Risk Score: {assessment['overall_risk_score']:.1f}")
    logger.info(f"   ✓ Primary Concern: {assessment['primary_concern']}")
    logger.info(f"   ✓ Inspection Priority: {assessment['inspection_priority']}")
    
    logger.info("\n" + "=" * 70)
    logger.info("ALL TESTS PASSED! ✓")
    logger.info("=" * 70)

if __name__ == "__main__":
    main()

