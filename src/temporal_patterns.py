"""
Temporal pattern generation for realistic time series.

Supports diurnal (daily), weekly, and autocorrelated patterns
to simulate realistic traffic and metric fluctuations.
"""

import numpy as np
from typing import Literal, Optional
from dataclasses import dataclass


@dataclass
class TemporalPatternConfig:
    """Configuration for temporal patterns."""
    # Time resolution in minutes
    resolution_minutes: int = 5

    # Diurnal pattern parameters
    diurnal_peak_hour: float = 14.0  # Peak at 2 PM
    diurnal_amplitude: float = 0.5   # Amplitude of daily variation

    # Weekly pattern parameters
    weekend_factor: float = 0.6  # Weekend traffic is 60% of weekday

    # Autocorrelation parameters
    ar_coefficient: float = 0.7  # AR(1) coefficient

    # Noise parameters
    noise_std: float = 0.05  # Standard deviation of random noise


PatternType = Literal["diurnal", "weekly", "combined", "constant"]


def generate_diurnal_pattern(
    n_timesteps: int,
    resolution_minutes: int = 5,
    peak_hour: float = 14.0,
    amplitude: float = 0.5,
) -> np.ndarray:
    """
    Generate a diurnal (24-hour) pattern.

    Args:
        n_timesteps: Number of time steps
        resolution_minutes: Minutes per time step
        peak_hour: Hour of day for peak (0-24)
        amplitude: Amplitude of variation (0-1)

    Returns:
        Array of multipliers centered around 1.0
    """
    # Convert timesteps to hours
    hours = np.arange(n_timesteps) * resolution_minutes / 60

    # Generate sinusoidal pattern with peak at peak_hour
    # Phase shift to align peak with peak_hour
    phase = 2 * np.pi * (peak_hour - 6) / 24  # Peak at peak_hour
    pattern = 1.0 + amplitude * np.sin(2 * np.pi * hours / 24 - phase)

    return pattern


def generate_weekly_pattern(
    n_timesteps: int,
    resolution_minutes: int = 5,
    weekend_factor: float = 0.6,
) -> np.ndarray:
    """
    Generate a weekly pattern with lower weekend traffic.

    Args:
        n_timesteps: Number of time steps
        resolution_minutes: Minutes per time step
        weekend_factor: Multiplier for weekend traffic (< 1 means less traffic)

    Returns:
        Array of multipliers (1.0 for weekdays, weekend_factor for weekends)
    """
    # Convert timesteps to days (assuming start on Monday)
    days = (np.arange(n_timesteps) * resolution_minutes / 60 / 24) % 7

    # Days 5 and 6 are Saturday and Sunday
    pattern = np.where((days >= 5), weekend_factor, 1.0)

    return pattern


def generate_combined_pattern(
    n_timesteps: int,
    resolution_minutes: int = 5,
    peak_hour: float = 14.0,
    diurnal_amplitude: float = 0.5,
    weekend_factor: float = 0.6,
) -> np.ndarray:
    """
    Generate a combined diurnal and weekly pattern.
    """
    diurnal = generate_diurnal_pattern(
        n_timesteps, resolution_minutes, peak_hour, diurnal_amplitude
    )
    weekly = generate_weekly_pattern(n_timesteps, resolution_minutes, weekend_factor)

    return diurnal * weekly


def generate_ar1_noise(
    n_timesteps: int,
    ar_coef: float = 0.7,
    noise_std: float = 0.1,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Generate AR(1) autocorrelated noise.

    Args:
        n_timesteps: Number of time steps
        ar_coef: Autoregressive coefficient (0-1)
        noise_std: Standard deviation of innovation noise
        rng: Random number generator

    Returns:
        Array of autocorrelated noise values
    """
    if rng is None:
        rng = np.random.default_rng()

    # Innovation variance (to achieve desired marginal variance)
    innovation_var = noise_std ** 2 * (1 - ar_coef ** 2)
    innovation_std = np.sqrt(innovation_var)

    noise = np.zeros(n_timesteps)
    noise[0] = rng.normal(0, noise_std)

    for t in range(1, n_timesteps):
        noise[t] = ar_coef * noise[t - 1] + rng.normal(0, innovation_std)

    return noise


def generate_temporal_multiplier(
    n_timesteps: int,
    pattern_type: PatternType = "combined",
    config: Optional[TemporalPatternConfig] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Generate a complete temporal multiplier series.

    Combines pattern and noise components.

    Args:
        n_timesteps: Number of time steps
        pattern_type: Type of pattern ("diurnal", "weekly", "combined", "constant")
        config: Configuration for patterns
        rng: Random number generator

    Returns:
        Array of multipliers (centered around 1.0)
    """
    if config is None:
        config = TemporalPatternConfig()
    if rng is None:
        rng = np.random.default_rng()

    # Generate base pattern
    if pattern_type == "constant":
        pattern = np.ones(n_timesteps)
    elif pattern_type == "diurnal":
        pattern = generate_diurnal_pattern(
            n_timesteps,
            config.resolution_minutes,
            config.diurnal_peak_hour,
            config.diurnal_amplitude,
        )
    elif pattern_type == "weekly":
        pattern = generate_weekly_pattern(
            n_timesteps,
            config.resolution_minutes,
            config.weekend_factor,
        )
    elif pattern_type == "combined":
        pattern = generate_combined_pattern(
            n_timesteps,
            config.resolution_minutes,
            config.diurnal_peak_hour,
            config.diurnal_amplitude,
            config.weekend_factor,
        )
    else:
        raise ValueError(f"Unknown pattern type: {pattern_type}")

    # Add autocorrelated noise
    noise = generate_ar1_noise(
        n_timesteps,
        config.ar_coefficient,
        config.noise_std,
        rng,
    )

    # Combine pattern and noise (multiplicative)
    return pattern * (1 + noise)


def generate_request_pattern(
    n_timesteps: int,
    base_requests: float,
    pattern_type: PatternType = "combined",
    config: Optional[TemporalPatternConfig] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Generate a request count time series.

    Args:
        n_timesteps: Number of time steps
        base_requests: Base number of requests per time window
        pattern_type: Type of temporal pattern
        config: Configuration for patterns
        rng: Random number generator

    Returns:
        Array of request counts (integer-valued)
    """
    if rng is None:
        rng = np.random.default_rng()

    multiplier = generate_temporal_multiplier(
        n_timesteps, pattern_type, config, rng
    )

    # Scale by base requests and add Poisson noise
    expected_requests = base_requests * multiplier
    expected_requests = np.maximum(expected_requests, 1)  # At least 1 request

    # Use Poisson distribution for count data
    requests = rng.poisson(expected_requests)

    return requests.astype(np.int64)
