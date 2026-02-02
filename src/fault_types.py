"""
Fault type definitions and effect calculators.

Each fault type defines how it affects latency and availability
at the injection node.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


def _deterministic_random(timestep: int, duration: int, seed: int = 0) -> float:
    """
    Generate a deterministic pseudo-random value in [0, 1) from timestep.

    Uses a hash combining timestep, duration, and seed to produce
    reproducible results across runs.

    Args:
        timestep: Current timestep in the fault window
        duration: Total duration of the fault
        seed: Additional seed for generating multiple independent values

    Returns:
        Float in range [0, 1)
    """
    combined = hash((timestep, duration, seed)) % (2**31)
    return (combined % 10000) / 10000.0


@dataclass
class FaultParameters:
    """Base parameters for fault configuration."""
    severity: str = "moderate"  # mild, moderate, severe
    duration_timesteps: int = 24  # 2 hours at 5-min resolution


@dataclass
class CPUHogParams(FaultParameters):
    """Parameters for CPU hog fault."""
    cpu_load: float = 0.9  # 0.7-0.99
    base_latency_effect_ms: float = 200  # 100-500
    # Variance and burst parameters
    burst_probability: float = 0.15  # Probability of burst per timestep
    burst_multiplier: float = 2.5  # Latency multiplier during burst
    variance_factor: float = 0.2  # Standard deviation as fraction of base effect


@dataclass
class MemoryLeakParams(FaultParameters):
    """Parameters for memory leak fault."""
    leak_rate: float = 0.05  # Per timestep (0.01-0.1)
    max_latency_effect_ms: float = 200
    max_availability_drop: float = 0.15
    # Crash modeling parameters
    crash_threshold: float = 0.95  # Memory utilization threshold for crash
    crash_availability_multiplier: float = 0.1  # Availability during crash
    recovery_timesteps: int = 3  # Timesteps to recover after crash


@dataclass
class RequestOverloadParams(FaultParameters):
    """Parameters for request overload fault."""
    load_factor: float = 2.5  # 1.5-5.0
    # Ramp-up parameters
    ramp_up_fraction: float = 0.25  # Fraction of duration for ramp-up
    ramp_down_fraction: float = 0.1  # Fraction for ramp-down


@dataclass
class MisconfigurationParams(FaultParameters):
    """Parameters for misconfiguration fault."""
    error_rate: float = 0.2  # 0.1-0.5
    latency_increase_factor: float = 1.5
    # Sub-categorization
    misconfig_type: str = "generic"  # "connection_string", "timeout", "resource_limit", "generic"


@dataclass
class NetworkPartitionParams(FaultParameters):
    """Parameters for network partition fault."""
    partition_prob: float = 0.3  # 0.1-0.8
    timeout_ms: float = 3000  # 1000-10000
    timeout_impact: float = 0.8
    # Bimodal distribution parameters
    success_latency_ms: float = 5.0  # Latency for successful requests
    use_bimodal: bool = True  # Enable bimodal distribution


@dataclass
class DependencyTimeoutParams(FaultParameters):
    """Parameters for dependency timeout fault."""
    timeout_ms: float = 5000
    timeout_prob: float = 0.3
    # Retry modeling parameters
    retry_count: int = 2  # Number of retries
    retry_backoff_ms: float = 500  # Additional delay per retry
    use_bimodal: bool = True  # Enable bimodal distribution


@dataclass
class ColdStartParams(FaultParameters):
    """Parameters for cold start fault."""
    cold_start_latency_ms: float = 1000  # 200-2000
    cold_start_prob: float = 0.4
    # Warmup decay parameters
    warmup_rate: float = 0.15  # Decay rate for probability
    min_cold_start_prob: float = 0.05  # Floor probability
    use_bimodal: bool = True  # Enable bimodal distribution


@dataclass
class CacheMissStormParams(FaultParameters):
    """Parameters for cache miss storm fault."""
    miss_rate: float = 0.8
    latency_per_miss_ms: float = 50
    # Recovery parameters
    initial_miss_rate: float = 0.95  # Miss rate at storm start
    recovery_rate: float = 0.1  # Rate at which cache repopulates
    min_miss_rate: float = 0.1  # Baseline miss rate during recovery


@dataclass
class ConnectionPoolExhaustionParams(FaultParameters):
    """Parameters for connection pool exhaustion fault."""
    pool_saturation: float = 0.95
    wait_time_ms: float = 500
    # Oscillation parameters
    oscillation_amplitude: float = 0.15  # Amplitude of saturation oscillation
    oscillation_period_steps: int = 12  # Period of oscillation (1 hour at 5-min)


@dataclass
class DiskIOSaturationParams(FaultParameters):
    """Parameters for disk I/O saturation fault."""
    io_wait_factor: float = 3.0
    # Burst parameters
    burst_probability: float = 0.2  # Probability of I/O burst
    burst_multiplier: float = 3.0  # Additional factor during burst
    burst_duration_steps: int = 2  # Duration of burst (10 min)


@dataclass
class GCPauseParams(FaultParameters):
    """Parameters for GC pause fault."""
    gc_frequency: float = 0.1  # Probability per timestep
    gc_duration_ms: float = 300
    # GC variation parameters
    gc_variance: float = 0.3  # Variance in GC duration
    minor_gc_probability: float = 0.3  # Probability of minor (shorter) GC
    minor_gc_factor: float = 0.2  # Duration factor for minor GC


@dataclass
class ThreadStarvationParams(FaultParameters):
    """Parameters for thread starvation fault."""
    thread_contention: float = 0.8
    max_latency_increase_ms: float = 1000
    # Oscillation parameters
    oscillation_amplitude: float = 0.2  # Amplitude of oscillation
    oscillation_period_steps: int = 6  # Period (30 min at 5-min resolution)


class FaultEffect(ABC):
    """Abstract base class for fault effects."""

    @abstractmethod
    def calculate_latency_effect(
        self,
        params: FaultParameters,
        timestep: int,
        duration: int,
        base_latency: float,
    ) -> float:
        """
        Calculate latency effect in milliseconds.

        Args:
            params: Fault parameters
            timestep: Current timestep within fault period
            duration: Total duration of fault
            base_latency: Normal latency of the node

        Returns:
            Additional latency in ms
        """
        pass

    @abstractmethod
    def calculate_availability_effect(
        self,
        params: FaultParameters,
        timestep: int,
        duration: int,
        base_availability: float,
    ) -> float:
        """
        Calculate availability effect (0-1).

        Args:
            params: Fault parameters
            timestep: Current timestep within fault period
            duration: Total duration of fault
            base_availability: Normal availability of the node

        Returns:
            Availability multiplier (multiply with base)
        """
        pass


class CPUHogEffect(FaultEffect):
    """CPU hog fault effect with variance and burst patterns."""

    def calculate_latency_effect(
        self,
        params: CPUHogParams,
        timestep: int,
        duration: int,
        base_latency: float,
    ) -> float:
        # Base latency increases quadratically with CPU load
        base_effect = params.base_latency_effect_ms * (params.cpu_load ** 2)

        # Add deterministic variance
        r1 = _deterministic_random(timestep, duration, seed=1)
        variance = (r1 - 0.5) * 2 * params.variance_factor * base_effect

        # Check for burst behavior
        r2 = _deterministic_random(timestep, duration, seed=2)
        if r2 < params.burst_probability:
            base_effect *= params.burst_multiplier

        return max(0, base_effect + variance)

    def calculate_availability_effect(
        self,
        params: CPUHogParams,
        timestep: int,
        duration: int,
        base_availability: float,
    ) -> float:
        # Very high CPU can cause timeouts
        # Bursts can also affect availability
        r = _deterministic_random(timestep, duration, seed=3)
        burst_active = r < params.burst_probability

        if params.cpu_load > 0.95 or (burst_active and params.cpu_load > 0.85):
            return 0.95  # 5% drop
        elif params.cpu_load > 0.9:
            return 0.98  # 2% drop
        return 0.99  # 1% drop


class MemoryLeakEffect(FaultEffect):
    """Memory leak fault effect with crash modeling."""

    def _find_crash_timestep(self, params: MemoryLeakParams, duration: int) -> int:
        """Find the timestep when memory utilization exceeds crash threshold."""
        for t in range(duration):
            progress = 1 - np.exp(-params.leak_rate * t)
            if progress >= params.crash_threshold:
                return t
        return duration  # No crash within duration

    def _get_effective_progress(
        self, params: MemoryLeakParams, timestep: int, duration: int
    ) -> tuple:
        """
        Calculate effective progress accounting for crash/recovery cycles.

        Returns:
            Tuple of (progress, in_crash_state)
        """
        crash_timestep = self._find_crash_timestep(params, duration)

        if timestep < crash_timestep:
            # Before crash - normal exponential growth
            progress = 1 - np.exp(-params.leak_rate * timestep)
            return progress, False

        # Calculate which crash/recovery cycle we're in
        cycle_length = crash_timestep + params.recovery_timesteps
        if cycle_length <= 0:
            return 0.0, False

        time_since_first_crash = timestep - crash_timestep
        cycle_position = time_since_first_crash % cycle_length

        if cycle_position < params.recovery_timesteps:
            # In crash/recovery state
            return 1.0, True
        else:
            # Recovered, leak restarting
            time_since_recovery = cycle_position - params.recovery_timesteps
            progress = 1 - np.exp(-params.leak_rate * time_since_recovery)
            return progress, False

    def calculate_latency_effect(
        self,
        params: MemoryLeakParams,
        timestep: int,
        duration: int,
        base_latency: float,
    ) -> float:
        progress, in_crash = self._get_effective_progress(params, timestep, duration)

        if in_crash:
            # During crash - very high latency (service unresponsive)
            return params.max_latency_effect_ms * 5.0

        # Normal gradual increase
        return params.max_latency_effect_ms * progress

    def calculate_availability_effect(
        self,
        params: MemoryLeakParams,
        timestep: int,
        duration: int,
        base_availability: float,
    ) -> float:
        progress, in_crash = self._get_effective_progress(params, timestep, duration)

        if in_crash:
            # During crash - severely reduced availability
            return params.crash_availability_multiplier

        # Normal gradual degradation
        return 1 - (params.max_availability_drop * progress)


class RequestOverloadEffect(FaultEffect):
    """Request overload fault effect with ramp-up and ramp-down phases."""

    def _get_effective_load_factor(
        self, params: RequestOverloadParams, timestep: int, duration: int
    ) -> float:
        """Calculate effective load factor based on current phase."""
        ramp_up_steps = int(duration * params.ramp_up_fraction)
        ramp_down_start = int(duration * (1 - params.ramp_down_fraction))

        if timestep < ramp_up_steps and ramp_up_steps > 0:
            # Ramp-up phase: linear increase from 1.0 to load_factor
            progress = timestep / ramp_up_steps
            return 1 + (params.load_factor - 1) * progress
        elif timestep >= ramp_down_start and params.ramp_down_fraction > 0:
            # Ramp-down phase: linear decrease back toward 1.0
            ramp_down_steps = duration - ramp_down_start
            if ramp_down_steps > 0:
                remaining_steps = duration - timestep
                progress = remaining_steps / ramp_down_steps
                return 1 + (params.load_factor - 1) * progress
        # Plateau phase
        return params.load_factor

    def calculate_latency_effect(
        self,
        params: RequestOverloadParams,
        timestep: int,
        duration: int,
        base_latency: float,
    ) -> float:
        effective_factor = self._get_effective_load_factor(params, timestep, duration)
        # Latency increases quadratically with load
        return base_latency * (effective_factor ** 2 - 1)

    def calculate_availability_effect(
        self,
        params: RequestOverloadParams,
        timestep: int,
        duration: int,
        base_availability: float,
    ) -> float:
        effective_factor = self._get_effective_load_factor(params, timestep, duration)
        # Availability drops based on overload
        if effective_factor > 1:
            return 1 / effective_factor
        return 1.0


class MisconfigurationEffect(FaultEffect):
    """Misconfiguration fault effect with sub-categorization."""

    def calculate_latency_effect(
        self,
        params: MisconfigurationParams,
        timestep: int,
        duration: int,
        base_latency: float,
    ) -> float:
        if params.misconfig_type == "connection_string":
            # Wrong connection string: high latency from failed connection attempts
            return base_latency * 2.0

        elif params.misconfig_type == "timeout":
            # Bad timeout settings: intermittent spikes
            r = _deterministic_random(timestep, duration, seed=1)
            if r < 0.3:  # 30% of requests hit timeout
                return base_latency * 5.0  # Wait for timeout
            return base_latency * 0.2  # Normal requests slightly slower

        elif params.misconfig_type == "resource_limit":
            # Resource limit too low: threshold behavior
            r = _deterministic_random(timestep, duration, seed=2)
            utilization = 0.6 + 0.3 * r
            if utilization > 0.8:
                # Exponential increase when over threshold
                return base_latency * ((utilization / 0.8) ** 3)
            return 0

        else:  # generic
            return base_latency * (params.latency_increase_factor - 1)

    def calculate_availability_effect(
        self,
        params: MisconfigurationParams,
        timestep: int,
        duration: int,
        base_availability: float,
    ) -> float:
        if params.misconfig_type == "connection_string":
            # Wrong connection string: 100% failure
            return 0.0

        elif params.misconfig_type == "timeout":
            # Partial failures from timeouts
            return 0.85

        elif params.misconfig_type == "resource_limit":
            # Availability depends on whether we're over threshold
            r = _deterministic_random(timestep, duration, seed=2)
            utilization = 0.6 + 0.3 * r
            return 1.0 if utilization <= 0.8 else 0.5

        else:  # generic
            return 1 - params.error_rate


class NetworkPartitionEffect(FaultEffect):
    """Network partition fault effect with bimodal latency distribution."""

    def calculate_latency_effect(
        self,
        params: NetworkPartitionParams,
        timestep: int,
        duration: int,
        base_latency: float,
    ) -> float:
        if not params.use_bimodal:
            # Legacy expected-value behavior
            return params.timeout_ms * params.partition_prob

        # Bimodal: either success (low latency) or timeout (high latency)
        r = _deterministic_random(timestep, duration, seed=1)

        if r < params.partition_prob:
            # Request hits partition - full timeout
            return params.timeout_ms
        else:
            # Request succeeds - minimal additional latency
            return params.success_latency_ms

    def calculate_availability_effect(
        self,
        params: NetworkPartitionParams,
        timestep: int,
        duration: int,
        base_availability: float,
    ) -> float:
        return 1 - (params.partition_prob * params.timeout_impact)


class DependencyTimeoutEffect(FaultEffect):
    """Dependency timeout fault effect with bimodal distribution and retry modeling."""

    def calculate_latency_effect(
        self,
        params: DependencyTimeoutParams,
        timestep: int,
        duration: int,
        base_latency: float,
    ) -> float:
        if not params.use_bimodal:
            # Legacy expected-value behavior
            return params.timeout_ms * params.timeout_prob

        r = _deterministic_random(timestep, duration, seed=1)

        if r < params.timeout_prob:
            # Initial request times out
            total_latency = params.timeout_ms

            # Model retries
            for retry in range(params.retry_count):
                r_retry = _deterministic_random(timestep, duration, seed=2 + retry)
                backoff = params.retry_backoff_ms * (retry + 1)

                if r_retry < params.timeout_prob:
                    # Retry also times out
                    total_latency += params.timeout_ms + backoff
                else:
                    # Retry succeeds
                    total_latency += base_latency + backoff
                    break

            return total_latency
        else:
            # Request succeeds on first try - slight overhead
            return base_latency * 0.1

    def calculate_availability_effect(
        self,
        params: DependencyTimeoutParams,
        timestep: int,
        duration: int,
        base_availability: float,
    ) -> float:
        # Availability accounts for exhausted retries
        # Probability all retries fail = timeout_prob ^ (retry_count + 1)
        failure_prob = params.timeout_prob ** (params.retry_count + 1)
        return 1 - failure_prob


class ColdStartEffect(FaultEffect):
    """Cold start fault effect with decaying probability as containers warm up."""

    def _get_effective_probability(
        self, params: ColdStartParams, timestep: int
    ) -> float:
        """Calculate effective cold start probability with warmup decay."""
        # Probability decays exponentially over time
        decayed_prob = params.min_cold_start_prob + (
            (params.cold_start_prob - params.min_cold_start_prob)
            * np.exp(-params.warmup_rate * timestep)
        )
        return decayed_prob

    def calculate_latency_effect(
        self,
        params: ColdStartParams,
        timestep: int,
        duration: int,
        base_latency: float,
    ) -> float:
        effective_prob = self._get_effective_probability(params, timestep)

        if not params.use_bimodal:
            # Legacy expected-value behavior (with decay)
            return params.cold_start_latency_ms * effective_prob

        # Bimodal: either cold start (high latency) or warm (no additional latency)
        r = _deterministic_random(timestep, duration, seed=1)

        if r < effective_prob:
            return params.cold_start_latency_ms
        return 0

    def calculate_availability_effect(
        self,
        params: ColdStartParams,
        timestep: int,
        duration: int,
        base_availability: float,
    ) -> float:
        return 1.0  # Cold starts don't affect availability


class CacheMissStormEffect(FaultEffect):
    """Cache miss storm fault effect with recovery phase as cache repopulates."""

    def _get_effective_miss_rate(
        self, params: CacheMissStormParams, timestep: int
    ) -> float:
        """Calculate effective miss rate with recovery decay."""
        # Miss rate decays exponentially as cache repopulates
        effective_rate = params.min_miss_rate + (
            (params.initial_miss_rate - params.min_miss_rate)
            * np.exp(-params.recovery_rate * timestep)
        )
        return effective_rate

    def calculate_latency_effect(
        self,
        params: CacheMissStormParams,
        timestep: int,
        duration: int,
        base_latency: float,
    ) -> float:
        effective_miss_rate = self._get_effective_miss_rate(params, timestep)
        # Multiple cache misses compound the latency
        return params.latency_per_miss_ms * effective_miss_rate * 10

    def calculate_availability_effect(
        self,
        params: CacheMissStormParams,
        timestep: int,
        duration: int,
        base_availability: float,
    ) -> float:
        return 1.0  # Cache misses don't affect availability directly


class ConnectionPoolExhaustionEffect(FaultEffect):
    """Connection pool exhaustion fault effect with oscillation in plateau phase."""

    def _get_effective_saturation(
        self, params: ConnectionPoolExhaustionParams, timestep: int, duration: int
    ) -> float:
        """Calculate effective pool saturation with ramp-up and oscillation."""
        ramp_duration = duration * 0.5

        if timestep < ramp_duration:
            # Ramp-up phase - linear increase
            progress = timestep / ramp_duration
            return params.pool_saturation * progress
        else:
            # Plateau phase with oscillation
            if params.oscillation_period_steps > 0:
                oscillation = params.oscillation_amplitude * np.sin(
                    2 * np.pi * timestep / params.oscillation_period_steps
                )
            else:
                oscillation = 0

            effective_saturation = params.pool_saturation * (1 + oscillation)
            # Clamp to valid range
            return min(0.99, max(0.5, effective_saturation))

    def calculate_latency_effect(
        self,
        params: ConnectionPoolExhaustionParams,
        timestep: int,
        duration: int,
        base_latency: float,
    ) -> float:
        effective_saturation = self._get_effective_saturation(
            params, timestep, duration
        )
        return params.wait_time_ms * effective_saturation

    def calculate_availability_effect(
        self,
        params: ConnectionPoolExhaustionParams,
        timestep: int,
        duration: int,
        base_availability: float,
    ) -> float:
        effective_saturation = self._get_effective_saturation(
            params, timestep, duration
        )
        return 1 - (0.1 * effective_saturation)


class DiskIOSaturationEffect(FaultEffect):
    """Disk I/O saturation fault effect with burst patterns."""

    def _is_in_burst(
        self, params: DiskIOSaturationParams, timestep: int, duration: int
    ) -> bool:
        """Check if current timestep is in a burst window."""
        if params.burst_duration_steps <= 0:
            return False

        # Determine which burst cycle we're in
        burst_cycle = timestep // params.burst_duration_steps
        r = _deterministic_random(burst_cycle, duration, seed=1)

        # Check if this cycle is a burst
        if r < params.burst_probability:
            # We're in a burst cycle - check if within burst duration
            cycle_position = timestep % params.burst_duration_steps
            return cycle_position < params.burst_duration_steps
        return False

    def calculate_latency_effect(
        self,
        params: DiskIOSaturationParams,
        timestep: int,
        duration: int,
        base_latency: float,
    ) -> float:
        base_effect = base_latency * (params.io_wait_factor - 1)

        # Check for burst
        if self._is_in_burst(params, timestep, duration):
            return base_effect * params.burst_multiplier

        return base_effect

    def calculate_availability_effect(
        self,
        params: DiskIOSaturationParams,
        timestep: int,
        duration: int,
        base_availability: float,
    ) -> float:
        base_drop = 0.05 * (params.io_wait_factor - 1)

        # Bursts also affect availability slightly
        if self._is_in_burst(params, timestep, duration):
            return 1 - (base_drop * 1.5)

        return 1 - base_drop


class GCPauseEffect(FaultEffect):
    """GC pause fault effect with actual intermittent spikes."""

    def calculate_latency_effect(
        self,
        params: GCPauseParams,
        timestep: int,
        duration: int,
        base_latency: float,
    ) -> float:
        # Determine if GC occurs this timestep
        r1 = _deterministic_random(timestep, duration, seed=1)

        if r1 >= params.gc_frequency:
            # No GC this timestep
            return 0

        # GC occurs - determine type (minor vs major)
        r2 = _deterministic_random(timestep, duration, seed=2)

        if r2 < params.minor_gc_probability:
            # Minor GC - shorter duration
            base_duration = params.gc_duration_ms * params.minor_gc_factor
        else:
            # Major GC - full duration
            base_duration = params.gc_duration_ms

        # Add variance to GC duration
        r3 = _deterministic_random(timestep, duration, seed=3)
        variance = (r3 - 0.5) * 2 * params.gc_variance

        return base_duration * (1 + variance)

    def calculate_availability_effect(
        self,
        params: GCPauseParams,
        timestep: int,
        duration: int,
        base_availability: float,
    ) -> float:
        return 1.0  # GC pauses don't affect availability


class ThreadStarvationEffect(FaultEffect):
    """Thread starvation fault effect with ramp-up and oscillation."""

    def _get_progress(
        self, params: ThreadStarvationParams, timestep: int, duration: int
    ) -> float:
        """Calculate progress with ramp-up and oscillation phases."""
        ramp_duration = duration * 0.3

        if timestep < ramp_duration:
            # Ramp-up phase - linear increase
            return timestep / ramp_duration
        else:
            # Plateau phase with oscillation
            if params.oscillation_period_steps > 0:
                oscillation = params.oscillation_amplitude * np.sin(
                    2 * np.pi * (timestep - ramp_duration)
                    / params.oscillation_period_steps
                )
            else:
                oscillation = 0

            progress = 1.0 + oscillation
            # Clamp to valid range
            return max(0.5, min(1.2, progress))

    def calculate_latency_effect(
        self,
        params: ThreadStarvationParams,
        timestep: int,
        duration: int,
        base_latency: float,
    ) -> float:
        progress = self._get_progress(params, timestep, duration)
        return params.max_latency_increase_ms * params.thread_contention * progress

    def calculate_availability_effect(
        self,
        params: ThreadStarvationParams,
        timestep: int,
        duration: int,
        base_availability: float,
    ) -> float:
        progress = self._get_progress(params, timestep, duration)
        return 1 - (0.1 * params.thread_contention * progress)


# Registry of fault effects
FAULT_EFFECTS: Dict[str, FaultEffect] = {
    "cpu_hog": CPUHogEffect(),
    "memory_leak": MemoryLeakEffect(),
    "request_overload": RequestOverloadEffect(),
    "misconfiguration": MisconfigurationEffect(),
    "network_partition": NetworkPartitionEffect(),
    "dependency_timeout": DependencyTimeoutEffect(),
    "cold_start": ColdStartEffect(),
    "cache_miss_storm": CacheMissStormEffect(),
    "connection_pool_exhaustion": ConnectionPoolExhaustionEffect(),
    "disk_io_saturation": DiskIOSaturationEffect(),
    "gc_pause": GCPauseEffect(),
    "thread_starvation": ThreadStarvationEffect(),
}


# Severity presets
SEVERITY_MULTIPLIERS = {
    "mild": 0.5,
    "moderate": 1.0,
    "severe": 2.0,
}


def get_default_params(fault_type: str, severity: str = "moderate") -> FaultParameters:
    """
    Get default parameters for a fault type with severity adjustment.

    Args:
        fault_type: Type of fault
        severity: Severity level (mild, moderate, severe)

    Returns:
        Configured fault parameters
    """
    multiplier = SEVERITY_MULTIPLIERS.get(severity, 1.0)

    param_classes = {
        "cpu_hog": CPUHogParams,
        "memory_leak": MemoryLeakParams,
        "request_overload": RequestOverloadParams,
        "misconfiguration": MisconfigurationParams,
        "network_partition": NetworkPartitionParams,
        "dependency_timeout": DependencyTimeoutParams,
        "cold_start": ColdStartParams,
        "cache_miss_storm": CacheMissStormParams,
        "connection_pool_exhaustion": ConnectionPoolExhaustionParams,
        "disk_io_saturation": DiskIOSaturationParams,
        "gc_pause": GCPauseParams,
        "thread_starvation": ThreadStarvationParams,
    }

    if fault_type not in param_classes:
        raise ValueError(f"Unknown fault type: {fault_type}")

    params = param_classes[fault_type](severity=severity)

    # Apply severity multiplier to relevant parameters
    if isinstance(params, CPUHogParams):
        params.cpu_load = min(0.99, 0.7 + 0.2 * multiplier)
        params.base_latency_effect_ms *= multiplier
        # New parameters
        params.burst_probability = min(0.4, 0.1 * multiplier)
        params.burst_multiplier = 1.5 + multiplier
        params.variance_factor = 0.1 + 0.1 * multiplier

    elif isinstance(params, MemoryLeakParams):
        params.leak_rate *= multiplier
        params.max_latency_effect_ms *= multiplier
        params.max_availability_drop *= multiplier
        # New parameters - crash comes sooner at higher severity
        params.crash_threshold = max(0.7, 0.95 - 0.1 * multiplier)
        params.crash_availability_multiplier = max(0.05, 0.15 - 0.05 * multiplier)

    elif isinstance(params, RequestOverloadParams):
        params.load_factor = 1.5 + 1.5 * multiplier
        # New parameters - faster ramp at higher severity
        params.ramp_up_fraction = max(0.1, 0.3 - 0.1 * multiplier)

    elif isinstance(params, MisconfigurationParams):
        params.error_rate = min(0.5, 0.1 * multiplier)
        params.latency_increase_factor = 1 + 0.5 * multiplier

    elif isinstance(params, NetworkPartitionParams):
        params.partition_prob = min(0.8, 0.2 * multiplier)
        # New parameters
        params.timeout_ms = 2000 + 1000 * multiplier

    elif isinstance(params, DependencyTimeoutParams):
        params.timeout_prob = min(0.5, 0.2 * multiplier)
        # New parameters - fewer retries at higher severity (exhausted faster)
        params.retry_count = max(1, 3 - int(multiplier))
        params.retry_backoff_ms = 300 + 200 * multiplier

    elif isinstance(params, ColdStartParams):
        params.cold_start_prob = min(0.6, 0.3 * multiplier)
        # New parameters - slower warmup at higher severity
        params.warmup_rate = max(0.05, 0.2 - 0.05 * multiplier)
        params.min_cold_start_prob = min(0.15, 0.03 * multiplier)

    elif isinstance(params, CacheMissStormParams):
        params.miss_rate = min(0.95, 0.6 * multiplier)
        # New parameters - slower recovery at higher severity
        params.initial_miss_rate = min(0.99, 0.9 + 0.05 * multiplier)
        params.recovery_rate = max(0.03, 0.15 - 0.05 * multiplier)
        params.min_miss_rate = min(0.3, 0.05 * multiplier)

    elif isinstance(params, ConnectionPoolExhaustionParams):
        params.pool_saturation = min(0.99, 0.85 + 0.1 * multiplier)
        # New parameters - larger oscillations at higher severity
        params.oscillation_amplitude = min(0.25, 0.1 * multiplier)

    elif isinstance(params, DiskIOSaturationParams):
        params.io_wait_factor = 2 + multiplier
        # New parameters - more frequent and intense bursts at higher severity
        params.burst_probability = min(0.4, 0.15 * multiplier)
        params.burst_multiplier = 2 + multiplier

    elif isinstance(params, GCPauseParams):
        params.gc_frequency = min(0.3, 0.05 * multiplier)
        params.gc_duration_ms *= multiplier
        # New parameters - more variance and fewer minor GCs at higher severity
        params.gc_variance = min(0.5, 0.2 * multiplier)
        params.minor_gc_probability = max(0.1, 0.4 - 0.1 * multiplier)

    elif isinstance(params, ThreadStarvationParams):
        params.thread_contention = min(0.95, 0.6 * multiplier)
        # New parameters - larger oscillations at higher severity
        params.oscillation_amplitude = min(0.35, 0.15 * multiplier)

    return params
