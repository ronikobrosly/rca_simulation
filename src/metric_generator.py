"""
Baseline metric generation following causal structure.

Generates realistic metrics for each node respecting the
graph's dependency structure. Parent latencies affect child
latencies, and parent availabilities compound.
"""

import numpy as np
import pandas as pd
import networkx as nx
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

from .node_types import NODE_TYPE_CONFIGS
from .graph_generator import NodeMetadata
from .temporal_patterns import (
    generate_temporal_multiplier,
    generate_request_pattern,
    TemporalPatternConfig,
    PatternType,
)


@dataclass
class MetricConfig:
    """Configuration for metric generation."""
    # Time settings
    time_resolution_minutes: int = 5
    normal_period_days: int = 14

    # Latency settings
    latency_quantiles: List[float] = field(
        default_factory=lambda: [0.50, 0.90, 0.95, 0.99]
    )
    include_latency_avg: bool = True
    latency_noise_std_fraction: float = 0.05

    # Availability settings
    availability_noise_std: float = 0.0001

    # Request settings
    base_requests_per_interval: int = 1000

    # Causal propagation settings
    propagation_factor: float = 0.3  # How much parent latency affects child
    dependency_weight: float = 0.1   # Availability dependency strength

    # Temporal patterns
    pattern_type: PatternType = "combined"
    ar_coefficient: float = 0.7


@dataclass
class TrafficScenario:
    """Defines a traffic scenario."""
    name: str
    mean_requests_per_interval: int
    std_requests_fraction: float = 0.1
    pattern_type: PatternType = "combined"
    description: str = ""


# Predefined traffic scenarios
TRAFFIC_SCENARIOS = {
    "low_traffic": TrafficScenario(
        name="low_traffic",
        mean_requests_per_interval=500,
        pattern_type="constant",
        description="Low constant traffic",
    ),
    "high_traffic": TrafficScenario(
        name="high_traffic",
        mean_requests_per_interval=5000,
        pattern_type="constant",
        description="High constant traffic",
    ),
    "temporal_traffic": TrafficScenario(
        name="temporal_traffic",
        mean_requests_per_interval=2000,
        pattern_type="combined",
        description="Variable traffic with diurnal and weekly patterns",
    ),
}


class BaselineMetricGenerator:
    """Generates baseline metrics respecting graph causality."""

    def __init__(
        self,
        graph: nx.DiGraph,
        node_metadata: Dict[int, NodeMetadata],
        config: Optional[MetricConfig] = None,
        seed: int = 42,
    ):
        self.graph = graph
        self.node_metadata = node_metadata
        self.config = config or MetricConfig()
        self.rng = np.random.default_rng(seed)

        # Compute topological order (process leaves first, then ancestors)
        self._topo_order = list(reversed(list(nx.topological_sort(graph))))

    def generate(
        self,
        traffic_scenario: str = "high_traffic",
        n_timesteps: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Generate baseline metrics for all nodes.

        Args:
            traffic_scenario: Name of traffic scenario
            n_timesteps: Number of time steps (defaults to normal period)

        Returns:
            DataFrame with multi-level columns (node, metric, aggregation)
        """
        if n_timesteps is None:
            # Calculate from normal period duration
            n_timesteps = (
                self.config.normal_period_days * 24 * 60
                // self.config.time_resolution_minutes
            )

        scenario = TRAFFIC_SCENARIOS.get(traffic_scenario, TRAFFIC_SCENARIOS["high_traffic"])

        # Generate metrics for each node in topological order
        # (leaves first so we can propagate to ancestors)
        node_metrics = {}

        for node_id in self._topo_order:
            meta = self.node_metadata[node_id]
            node_type_props = NODE_TYPE_CONFIGS[meta.node_type]

            # Get children (nodes this node calls)
            children = list(self.graph.successors(node_id))

            # Calculate child contributions if any
            if children:
                child_latency_contrib = self._calculate_child_latency_contribution(
                    node_metrics, children
                )
                child_avail_contrib = self._calculate_child_availability_contribution(
                    node_metrics, children
                )
            else:
                child_latency_contrib = np.zeros(n_timesteps)
                child_avail_contrib = np.ones(n_timesteps)

            # Generate latency series
            latency_series = self._generate_latency_series(
                node_id,
                n_timesteps,
                child_latency_contrib,
                scenario.pattern_type,
            )

            # Generate availability series
            availability_series = self._generate_availability_series(
                node_id,
                n_timesteps,
                child_avail_contrib,
                scenario.pattern_type,
            )

            # Generate request series
            request_series = self._generate_request_series(
                n_timesteps,
                scenario.mean_requests_per_interval,
                scenario.pattern_type,
            )

            # Store metrics
            node_metrics[node_id] = {
                "latency": latency_series,
                "availability": availability_series,
                "requests": request_series,
            }

        # Format as DataFrame
        return self._format_dataframe(node_metrics, n_timesteps)

    def _calculate_child_latency_contribution(
        self,
        node_metrics: Dict,
        children: List[int],
    ) -> np.ndarray:
        """
        Calculate latency contribution from child nodes.

        Uses average of child latencies weighted by propagation factor.
        """
        if not children:
            return np.zeros(1)

        child_latencies = []
        for child_id in children:
            if child_id in node_metrics:
                # Use average latency
                child_latencies.append(node_metrics[child_id]["latency"]["avg"])

        if not child_latencies:
            return np.zeros(len(node_metrics[children[0]]["latency"]["avg"]))

        # Average contribution from children
        avg_child_latency = np.mean(child_latencies, axis=0)
        return avg_child_latency * self.config.propagation_factor

    def _calculate_child_availability_contribution(
        self,
        node_metrics: Dict,
        children: List[int],
    ) -> np.ndarray:
        """
        Calculate availability contribution from child nodes.

        Uses product of child availabilities raised to dependency weight.
        """
        if not children:
            return np.ones(1)

        contribution = np.ones_like(
            node_metrics[children[0]]["availability"] if children[0] in node_metrics else np.ones(1)
        )

        for child_id in children:
            if child_id in node_metrics:
                child_avail = node_metrics[child_id]["availability"]
                contribution *= np.power(child_avail, self.config.dependency_weight)

        return contribution

    def _generate_latency_series(
        self,
        node_id: int,
        n_timesteps: int,
        child_contribution: np.ndarray,
        pattern_type: PatternType,
    ) -> Dict[str, np.ndarray]:
        """
        Generate latency time series with quantiles.

        Returns dict with keys: p50, p90, p95, p99, avg
        """
        meta = self.node_metadata[node_id]
        node_props = NODE_TYPE_CONFIGS[meta.node_type]

        # Base latency with temporal variation
        temporal_config = TemporalPatternConfig(
            resolution_minutes=self.config.time_resolution_minutes,
            ar_coefficient=self.config.ar_coefficient,
        )
        temporal_mult = generate_temporal_multiplier(
            n_timesteps, pattern_type, temporal_config, self.rng
        )

        # Base latency series
        base_latency = meta.base_latency_ms * temporal_mult

        # Add child contribution
        if len(child_contribution) == n_timesteps:
            base_latency += child_contribution

        # Add noise
        noise_std = node_props.get_latency_noise_std(meta.base_latency_ms)
        noise = self.rng.normal(0, noise_std, n_timesteps)
        base_latency += noise

        # Ensure positive
        base_latency = np.maximum(base_latency, 0.1)

        # Generate quantiles (assuming log-normal distribution)
        # p50 is approximately the geometric mean
        log_std = node_props.latency_noise_std
        quantiles = {}

        for q in self.config.latency_quantiles:
            q_name = f"p{int(q * 100)}"
            # Quantile factor based on log-normal distribution
            z = self._norm_ppf(q)
            factor = np.exp(z * log_std)
            quantiles[q_name] = base_latency * factor

        # Average (slightly higher than p50 for log-normal)
        quantiles["avg"] = base_latency * np.exp(0.5 * log_std ** 2)

        return quantiles

    def _generate_availability_series(
        self,
        node_id: int,
        n_timesteps: int,
        child_contribution: np.ndarray,
        pattern_type: PatternType,
    ) -> np.ndarray:
        """
        Generate availability time series.
        """
        meta = self.node_metadata[node_id]

        # Base availability
        base_avail = meta.base_availability

        # Apply child contribution
        if len(child_contribution) == n_timesteps:
            base_avail = base_avail * child_contribution
        else:
            base_avail = np.full(n_timesteps, base_avail)

        # Add small noise
        noise = self.rng.normal(0, self.config.availability_noise_std, n_timesteps)
        availability = base_avail + noise

        # Clip to [0, 1]
        availability = np.clip(availability, 0.0, 1.0)

        return availability

    def _generate_request_series(
        self,
        n_timesteps: int,
        base_requests: int,
        pattern_type: PatternType,
    ) -> np.ndarray:
        """
        Generate request count time series.
        """
        temporal_config = TemporalPatternConfig(
            resolution_minutes=self.config.time_resolution_minutes,
        )

        return generate_request_pattern(
            n_timesteps,
            base_requests,
            pattern_type,
            temporal_config,
            self.rng,
        )

    def _format_dataframe(
        self,
        node_metrics: Dict,
        n_timesteps: int,
    ) -> pd.DataFrame:
        """
        Format metrics as a DataFrame with multi-level columns.

        Column format: node_XXX|metric|aggregation
        """
        # Generate timestamps
        start_time = pd.Timestamp("2024-01-01T00:00:00Z")
        timestamps = pd.date_range(
            start=start_time,
            periods=n_timesteps,
            freq=f"{self.config.time_resolution_minutes}min",
        )

        # Build columns
        data = {}

        for node_id, metrics in node_metrics.items():
            node_name = f"node_{node_id:03d}"

            # Latency quantiles
            for q_name, values in metrics["latency"].items():
                col_name = f"{node_name}|latency|{q_name}"
                data[col_name] = values

            # Availability
            col_name = f"{node_name}|availability|avg"
            data[col_name] = metrics["availability"]

            # Requests
            col_name = f"{node_name}|requests|sum"
            data[col_name] = metrics["requests"]

        df = pd.DataFrame(data, index=timestamps)
        df.index.name = "timestamp"

        return df

    @staticmethod
    def _norm_ppf(q: float) -> float:
        """
        Approximate inverse normal CDF (percent point function).
        """
        from scipy import stats
        return stats.norm.ppf(q)


def parse_metric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert pipe-separated column names to MultiIndex.

    Args:
        df: DataFrame with columns like "node_000|latency|p50"

    Returns:
        DataFrame with MultiIndex columns (node, metric, aggregation)
    """
    tuples = [tuple(col.split("|")) for col in df.columns]
    df.columns = pd.MultiIndex.from_tuples(tuples, names=["node", "metric", "aggregation"])
    return df
