"""
Main orchestration module for dataset generation.

Coordinates graph generation, metric simulation, fault injection,
and file output to create the complete dataset.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import pandas as pd
import numpy as np
from tqdm import tqdm

from .graph_generator import MicroserviceGraphGenerator, GraphConfig, NodeMetadata
from .metric_generator import (
    BaselineMetricGenerator,
    MetricConfig,
    TRAFFIC_SCENARIOS,
    TrafficScenario,
)
from .fault_injector import FaultInjector, FaultConfig, PropagationConfig
from .utils.io import (
    save_graph_csv,
    save_node_metadata_csv,
    save_metrics_csv,
    save_target_json,
    save_config_yaml,
    create_dataset_readme,
    save_graph_image,
)


@dataclass
class DatasetConfig:
    """Master configuration for dataset generation."""
    # Output settings
    output_dir: str = "./output/simulation_100_microservices"
    compression: Optional[str] = None  # None, 'gzip'

    # Random seed
    seed: int = 42

    # Graph settings
    n_nodes: int = 100
    n_layers: int = 5

    # Time settings
    time_resolution_minutes: int = 5
    normal_period_days: int = 14
    issue_duration_range: Tuple[int, int] = (12, 48)  # 1-4 hours

    # Fault settings
    n_fault_nodes: int = 18
    issues_per_node: int = 10
    train_test_split: float = 0.5

    # Traffic scenarios to generate
    traffic_scenarios: List[str] = field(
        default_factory=lambda: ["low_traffic", "high_traffic", "temporal_traffic"]
    )


class DatasetBuilder:
    """Orchestrates the complete dataset generation process."""

    def __init__(self, config: Optional[DatasetConfig] = None):
        self.config = config or DatasetConfig()
        self.output_dir = Path(self.config.output_dir)
        self.rng = np.random.default_rng(self.config.seed)

    def build(self) -> Path:
        """
        Build the complete dataset.

        Returns:
            Path to the output directory
        """
        print("=" * 60)
        print("Microservice RCA Simulation Dataset Generator")
        print("=" * 60)

        # Step 1: Generate graph
        print("\n[1/4] Generating service graph...")
        graph, node_metadata = self._generate_graph()
        self._save_graph(graph, node_metadata)
        graph_stats = self._get_graph_stats(graph)
        print(f"  Generated graph with {graph_stats['n_nodes']} nodes, {graph_stats['n_edges']} edges")
        print(f"  Saved graph visualization to graph.png")

        # Step 2: Select fault nodes
        print("\n[2/4] Selecting fault injection nodes...")
        fault_injector = FaultInjector(
            graph, node_metadata,
            seed=self.config.seed
        )
        fault_nodes = fault_injector.select_fault_nodes(self.config.n_fault_nodes)
        print(f"  Selected {len(fault_nodes)} fault nodes across layers")

        # Step 3: Generate fault schedule
        print("\n[3/4] Generating fault schedule...")
        n_timesteps = self._calculate_timesteps()
        fault_schedule = fault_injector.generate_fault_schedule(
            fault_nodes=fault_nodes,
            issues_per_node=self.config.issues_per_node,
            issue_duration_range=self.config.issue_duration_range,
            total_timesteps=n_timesteps,
        )
        train_schedule, test_schedule = fault_injector.split_schedule(
            fault_schedule,
            train_ratio=self.config.train_test_split,
            split_by="stratified",  # Stratify by node type for balanced train/test
        )
        print(f"  Total issues: {len(fault_schedule)} (train: {len(train_schedule)}, test: {len(test_schedule)})")

        # Step 4: Generate data for each traffic scenario
        print("\n[4/4] Generating metrics for traffic scenarios...")
        total_issues = 0

        for scenario_name in self.config.traffic_scenarios:
            print(f"\n  Processing {scenario_name}...")
            scenario_dir = self.output_dir / scenario_name

            # Save scenario config
            scenario = TRAFFIC_SCENARIOS.get(scenario_name)
            if scenario:
                self._save_scenario_config(scenario, scenario_dir)

            # Generate baseline metrics
            print(f"    Generating baseline metrics...")
            metric_gen = BaselineMetricGenerator(
                graph, node_metadata,
                seed=self.config.seed,
            )
            baseline_metrics = metric_gen.generate(
                traffic_scenario=scenario_name,
                n_timesteps=n_timesteps,
            )

            # Save normal metrics
            self._save_normal_metrics(baseline_metrics, scenario_dir)
            print(f"    Saved normal metrics ({len(baseline_metrics)} timesteps)")

            # Inject faults and save issues
            for split_name, schedule in [("train", train_schedule), ("test", test_schedule)]:
                print(f"    Generating {split_name} issues...")
                for i, fault_config in enumerate(tqdm(schedule, desc=f"      {split_name}", leave=False)):
                    issue_metrics, propagation_info = fault_injector.inject_fault(
                        baseline_metrics.copy(),
                        fault_config,
                    )

                    # Extract issue window
                    start = fault_config.start_timestep
                    end = start + fault_config.duration_timesteps
                    # Add some context before and after
                    window_start = max(0, start - 12)  # 1 hour before
                    window_end = min(len(issue_metrics), end + 12)  # 1 hour after

                    issue_window = issue_metrics.iloc[window_start:window_end]

                    # Build target info
                    target_info = self._build_target_info(
                        fault_config,
                        propagation_info,
                        node_metadata,
                        issue_window,
                        baseline_metrics.iloc[window_start:window_end],
                        i,
                        scenario_name,
                    )

                    # Save issue
                    issue_dir = scenario_dir / split_name / f"issue_{i:03d}"
                    self._save_issue(issue_window, target_info, issue_dir)
                    total_issues += 1

        # Create README
        create_dataset_readme(
            self.output_dir,
            graph_stats,
            len(self.config.traffic_scenarios),
            total_issues,
        )

        print("\n" + "=" * 60)
        print("Dataset generation complete!")
        print(f"Output directory: {self.output_dir}")
        print(f"Total issues generated: {total_issues}")
        print("=" * 60)

        return self.output_dir

    def _generate_graph(self) -> Tuple:
        """Generate the service dependency graph."""
        graph_config = GraphConfig(
            n_nodes=self.config.n_nodes,
            n_layers=self.config.n_layers,
            seed=self.config.seed,
        )
        generator = MicroserviceGraphGenerator(graph_config)
        graph, node_metadata = generator.generate()
        generator.validate(graph, node_metadata)
        return graph, node_metadata

    def _save_graph(self, graph, node_metadata: Dict[int, NodeMetadata]) -> None:
        """Save graph and node metadata."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

        save_graph_csv(graph, self.output_dir / "graph.csv")
        save_node_metadata_csv(node_metadata, self.output_dir / "node_metadata.csv")

        # Save graph visualization
        save_graph_image(
            graph,
            node_metadata,
            self.output_dir / "graph.png",
            title=f"Microservice Dependency Graph ({graph.number_of_nodes()} nodes)",
        )

    def _get_graph_stats(self, graph) -> Dict:
        """Get graph statistics."""
        in_degrees = [d for _, d in graph.in_degree()]
        out_degrees = [d for _, d in graph.out_degree()]

        return {
            "n_nodes": graph.number_of_nodes(),
            "n_edges": graph.number_of_edges(),
            "avg_in_degree": np.mean(in_degrees),
            "avg_out_degree": np.mean(out_degrees),
            "max_in_degree": max(in_degrees),
            "max_out_degree": max(out_degrees),
        }

    def _calculate_timesteps(self) -> int:
        """Calculate number of timesteps for normal period."""
        return (
            self.config.normal_period_days * 24 * 60
            // self.config.time_resolution_minutes
        )

    def _save_scenario_config(self, scenario: TrafficScenario, scenario_dir: Path) -> None:
        """Save traffic scenario configuration."""
        config = {
            "scenario_name": scenario.name,
            "description": scenario.description,
            "traffic": {
                "mean_requests_per_interval": scenario.mean_requests_per_interval,
                "pattern": scenario.pattern_type,
            },
            "time": {
                "resolution_minutes": self.config.time_resolution_minutes,
                "normal_period_days": self.config.normal_period_days,
            },
        }
        save_config_yaml(config, scenario_dir / "config.yaml")

    def _save_normal_metrics(self, metrics: pd.DataFrame, scenario_dir: Path) -> None:
        """Save normal period metrics."""
        normal_dir = scenario_dir / "normal"
        save_metrics_csv(
            metrics,
            normal_dir / "metrics.csv",
            compression=self.config.compression,
        )

    def _build_target_info(
        self,
        fault_config: FaultConfig,
        propagation_info: Dict,
        node_metadata: Dict[int, NodeMetadata],
        issue_metrics: pd.DataFrame,
        baseline_metrics: pd.DataFrame,
        issue_idx: int,
        scenario_name: str,
    ) -> Dict:
        """Build target.json content."""
        # Find target node (layer 0)
        target_nodes = [
            node_id for node_id, meta in node_metadata.items()
            if meta.layer == 0
        ]
        target_node_id = target_nodes[0] if target_nodes else 0
        target_node_name = f"node_{target_node_id:03d}"

        # Get fault node info
        fault_node_id = fault_config.node_id
        fault_node_meta = node_metadata[fault_node_id]

        # Calculate anomaly metrics at target
        target_latency_col = f"{target_node_name}|latency|p99"
        if target_latency_col in issue_metrics.columns:
            issue_latency = issue_metrics[target_latency_col].mean()
            baseline_latency = baseline_metrics[target_latency_col].mean()
            baseline_std = baseline_metrics[target_latency_col].std()
            latency_z_score = (issue_latency - baseline_latency) / max(baseline_std, 0.001)
        else:
            issue_latency = 0
            latency_z_score = 0

        target_avail_col = f"{target_node_name}|availability|avg"
        if target_avail_col in issue_metrics.columns:
            issue_avail = issue_metrics[target_avail_col].mean()
            baseline_avail = baseline_metrics[target_avail_col].mean()
            baseline_avail_std = baseline_metrics[target_avail_col].std()
            avail_z_score = (baseline_avail - issue_avail) / max(baseline_avail_std, 0.0001)
        else:
            avail_z_score = 0

        # Calculate graph distance
        graph_distance = len(propagation_info.get("propagation_path", [])) - 1

        return {
            "target": {
                "node": node_metadata[target_node_id].name,
                "node_id": target_node_id,
                "metric": "latency",
                "aggregation": "p99",
                "slo_threshold": node_metadata[target_node_id].base_latency_ms * 3,
                "observed_value": float(issue_latency),
                "anomaly_timestamp": str(issue_metrics.index[len(issue_metrics) // 2]),
            },
            "root_cause": {
                "node": fault_node_meta.name,
                "node_id": fault_node_id,
                "node_type": fault_node_meta.node_type,
                "metric": "latency",
                "fault_type": fault_config.fault_type,
                "fault_start": str(issue_metrics.index[0]),
            },
            "metadata": {
                "fault_parameters": {
                    "severity": fault_config.severity,
                    "duration_timesteps": fault_config.duration_timesteps,
                },
                "propagation_path": propagation_info.get("propagation_path", []),
                "graph_distance": graph_distance,
                "issue_id": f"issue_{issue_idx:03d}",
                "traffic_scenario": scenario_name,
                "anomaly_severity": {
                    "latency_z_score": float(latency_z_score),
                    "availability_z_score": float(avail_z_score),
                },
            },
        }

    def _save_issue(
        self,
        metrics: pd.DataFrame,
        target_info: Dict,
        issue_dir: Path,
    ) -> None:
        """Save issue metrics and target.json."""
        save_metrics_csv(
            metrics,
            issue_dir / "metrics.csv",
            compression=self.config.compression,
        )
        save_target_json(target_info, issue_dir / "target.json")


def build_dataset(
    output_dir: str = "./output/simulation_100_microservices",
    n_nodes: int = 100,
    seed: int = 42,
    **kwargs,
) -> Path:
    """
    Convenience function to build a dataset.

    Args:
        output_dir: Output directory path
        n_nodes: Number of nodes in the graph
        seed: Random seed for reproducibility
        **kwargs: Additional DatasetConfig parameters

    Returns:
        Path to the output directory
    """
    config = DatasetConfig(
        output_dir=output_dir,
        n_nodes=n_nodes,
        seed=seed,
        **kwargs,
    )
    builder = DatasetBuilder(config)
    return builder.build()
