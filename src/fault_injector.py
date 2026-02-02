"""
Fault injection and propagation module.

Handles injecting faults at specific nodes and propagating
their effects through the dependency graph.
"""

import numpy as np
import pandas as pd
import networkx as nx
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import copy

from .graph_generator import NodeMetadata
from .node_types import NODE_TYPE_CONFIGS
from .fault_types import (
    FAULT_EFFECTS,
    FaultParameters,
    get_default_params,
    SEVERITY_MULTIPLIERS,
)


@dataclass
class FaultConfig:
    """Configuration for a single fault injection."""
    fault_type: str
    node_id: int
    start_timestep: int
    duration_timesteps: int
    parameters: FaultParameters
    severity: str = "moderate"

    def to_dict(self) -> Dict:
        return {
            "fault_type": self.fault_type,
            "node_id": self.node_id,
            "start_timestep": self.start_timestep,
            "duration_timesteps": self.duration_timesteps,
            "severity": self.severity,
        }


@dataclass
class PropagationConfig:
    """Configuration for fault effect propagation."""
    decay_factor: float = 0.7  # Effect decays with distance
    latency_mode: str = "additive"  # How latency effects combine
    availability_mode: str = "multiplicative"  # How availability effects combine
    max_propagation_distance: int = 10  # Maximum hops to propagate


class FaultInjector:
    """Handles fault injection and effect propagation."""

    def __init__(
        self,
        graph: nx.DiGraph,
        node_metadata: Dict[int, NodeMetadata],
        propagation_config: Optional[PropagationConfig] = None,
        seed: int = 42,
    ):
        self.graph = graph
        self.node_metadata = node_metadata
        self.propagation_config = propagation_config or PropagationConfig()
        self.rng = np.random.default_rng(seed)

        # Precompute ancestors for each node
        self._ancestors_cache = {}
        for node_id in graph.nodes():
            self._ancestors_cache[node_id] = nx.ancestors(graph, node_id)

    def inject_fault(
        self,
        baseline_metrics: pd.DataFrame,
        fault_config: FaultConfig,
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Inject a fault and propagate its effects through the graph.

        Args:
            baseline_metrics: DataFrame with baseline metrics
            fault_config: Configuration for the fault

        Returns:
            Tuple of (modified_metrics, propagation_info)
        """
        # Make a copy to avoid modifying original
        metrics = baseline_metrics.copy()

        # Step 1: Apply direct effect at fault node
        metrics = self._apply_direct_effect(metrics, fault_config)

        # Step 2: Propagate effects to ancestors (nodes that call the fault node)
        propagation_info = self._propagate_effects(
            metrics,
            baseline_metrics,
            fault_config,
        )

        return metrics, propagation_info

    def _apply_direct_effect(
        self,
        metrics: pd.DataFrame,
        fault_config: FaultConfig,
    ) -> pd.DataFrame:
        """
        Apply fault effect directly at the injection node.
        """
        node_id = fault_config.node_id
        fault_type = fault_config.fault_type
        params = fault_config.parameters
        start = fault_config.start_timestep
        duration = fault_config.duration_timesteps
        end = start + duration

        node_meta = self.node_metadata[node_id]
        node_name = f"node_{node_id:03d}"
        effect_calculator = FAULT_EFFECTS[fault_type]

        # Get column names
        latency_cols = [c for c in metrics.columns if c.startswith(f"{node_name}|latency")]
        avail_col = f"{node_name}|availability|avg"

        # Apply effects for each timestep in the fault period
        for t_rel, t_abs in enumerate(range(start, min(end, len(metrics)))):
            # Calculate latency effect
            latency_effect = effect_calculator.calculate_latency_effect(
                params, t_rel, duration, node_meta.base_latency_ms
            )

            # Apply to all latency columns
            for col in latency_cols:
                metrics.iloc[t_abs, metrics.columns.get_loc(col)] += latency_effect

            # Calculate availability effect
            avail_effect = effect_calculator.calculate_availability_effect(
                params, t_rel, duration, node_meta.base_availability
            )

            # Apply to availability
            if avail_col in metrics.columns:
                current_avail = metrics.iloc[t_abs, metrics.columns.get_loc(avail_col)]
                metrics.iloc[t_abs, metrics.columns.get_loc(avail_col)] = current_avail * avail_effect

        return metrics

    def _propagate_effects(
        self,
        metrics: pd.DataFrame,
        baseline_metrics: pd.DataFrame,
        fault_config: FaultConfig,
    ) -> Dict:
        """
        Propagate fault effects to ancestor nodes (callers of fault node).
        """
        fault_node = fault_config.node_id
        start = fault_config.start_timestep
        duration = fault_config.duration_timesteps
        end = min(start + duration, len(metrics))

        decay_factor = self.propagation_config.decay_factor
        fault_node_name = f"node_{fault_node:03d}"

        # Get ancestors (nodes that depend on the fault node)
        ancestors = self._ancestors_cache[fault_node]

        # Calculate distances from each ancestor to fault node
        distances = {}
        for ancestor in ancestors:
            try:
                distance = nx.shortest_path_length(self.graph, ancestor, fault_node)
                if distance <= self.propagation_config.max_propagation_distance:
                    distances[ancestor] = distance
            except nx.NetworkXNoPath:
                continue

        # Sort by distance (closest first)
        sorted_ancestors = sorted(distances.keys(), key=lambda x: distances[x])

        propagation_path = [self.node_metadata[fault_node].name]

        # Calculate the effect delta at fault node
        for ancestor in sorted_ancestors:
            distance = distances[ancestor]
            decay = decay_factor ** distance

            ancestor_name = f"node_{ancestor:03d}"
            ancestor_meta = self.node_metadata[ancestor]

            # Get columns
            latency_cols = [c for c in metrics.columns if c.startswith(f"{ancestor_name}|latency")]
            avail_col = f"{ancestor_name}|availability|avg"

            # Get fault node effect delta
            fault_latency_cols = [c for c in metrics.columns if c.startswith(f"{fault_node_name}|latency")]

            for t in range(start, end):
                # Calculate average latency delta at fault node
                if fault_latency_cols:
                    fault_latency_delta = np.mean([
                        metrics.iloc[t, metrics.columns.get_loc(c)] -
                        baseline_metrics.iloc[t, baseline_metrics.columns.get_loc(c)]
                        for c in fault_latency_cols
                    ])
                else:
                    fault_latency_delta = 0

                # Propagate latency effect with decay
                propagated_latency = fault_latency_delta * decay

                for col in latency_cols:
                    metrics.iloc[t, metrics.columns.get_loc(col)] += propagated_latency

                # Propagate availability effect
                if avail_col in metrics.columns and f"{fault_node_name}|availability|avg" in metrics.columns:
                    fault_avail = metrics.iloc[t, metrics.columns.get_loc(f"{fault_node_name}|availability|avg")]
                    baseline_fault_avail = baseline_metrics.iloc[t, baseline_metrics.columns.get_loc(f"{fault_node_name}|availability|avg")]

                    if baseline_fault_avail > 0:
                        avail_ratio = fault_avail / baseline_fault_avail
                        # Apply decayed effect
                        propagated_ratio = avail_ratio ** decay
                        current_avail = metrics.iloc[t, metrics.columns.get_loc(avail_col)]
                        metrics.iloc[t, metrics.columns.get_loc(avail_col)] = current_avail * propagated_ratio

            propagation_path.append(ancestor_meta.name)

        return {
            "affected_nodes": list(sorted_ancestors) + [fault_node],
            "propagation_path": propagation_path[::-1],  # Reverse to show root cause first
            "distances": distances,
        }

    def select_fault_nodes(
        self,
        n_fault_nodes: int = 18,
    ) -> List[int]:
        """
        Select nodes to use for fault injection.

        Selection criteria:
        - Mix of layers (but not layer 0)
        - Mix of node types
        - Mix of connectivity (hubs and leaf-like)
        """
        candidates = []

        for node_id, meta in self.node_metadata.items():
            node_props = NODE_TYPE_CONFIGS[meta.node_type]
            if node_props.can_be_fault_node and meta.layer > 0:
                candidates.append(node_id)

        if len(candidates) <= n_fault_nodes:
            return candidates

        # Score candidates by diversity criteria
        in_degrees = dict(self.graph.in_degree())
        out_degrees = dict(self.graph.out_degree())

        # Group by layer
        layer_groups = {}
        for node_id in candidates:
            layer = self.node_metadata[node_id].layer
            if layer not in layer_groups:
                layer_groups[layer] = []
            layer_groups[layer].append(node_id)

        # Select proportionally from each layer
        selected = []
        nodes_per_layer = max(1, n_fault_nodes // len(layer_groups))

        for layer, nodes in sorted(layer_groups.items()):
            # Sort by connectivity (mix of high and low)
            nodes_sorted = sorted(
                nodes,
                key=lambda n: in_degrees[n] + out_degrees[n],
                reverse=True
            )

            # Take some high-connectivity and some low-connectivity
            n_to_take = min(nodes_per_layer, len(nodes))
            if n_to_take <= 2:
                selected.extend(nodes_sorted[:n_to_take])
            else:
                # Take from both ends
                selected.extend(nodes_sorted[:n_to_take // 2])
                selected.extend(nodes_sorted[-(n_to_take - n_to_take // 2):])

        # If we need more, add randomly
        while len(selected) < n_fault_nodes and len(candidates) > len(selected):
            remaining = [n for n in candidates if n not in selected]
            if not remaining:
                break
            selected.append(self.rng.choice(remaining))

        return selected[:n_fault_nodes]

    def generate_fault_schedule(
        self,
        fault_nodes: List[int],
        issues_per_node: int = 10,
        issue_duration_range: Tuple[int, int] = (12, 48),
        total_timesteps: int = 4032,  # 14 days at 5-min resolution
    ) -> List[FaultConfig]:
        """
        Generate a schedule of faults to inject.

        Args:
            fault_nodes: List of node IDs to inject faults into
            issues_per_node: Number of issues per fault node
            issue_duration_range: Range of issue durations in timesteps
            total_timesteps: Total number of timesteps in normal period

        Returns:
            List of FaultConfig objects
        """
        schedule = []

        for node_id in fault_nodes:
            node_meta = self.node_metadata[node_id]
            node_props = NODE_TYPE_CONFIGS[node_meta.node_type]
            applicable_faults = node_props.applicable_faults

            if not applicable_faults:
                applicable_faults = ["misconfiguration"]  # Fallback

            # Generate issues for this node
            for i in range(issues_per_node):
                # Select fault type (cycle through applicable types)
                fault_type = applicable_faults[i % len(applicable_faults)]

                # Select severity
                severities = ["mild", "moderate", "severe"]
                severity = severities[i % len(severities)]

                # Generate start time (spread across the normal period)
                # Leave some buffer at the end
                max_start = total_timesteps - issue_duration_range[1] - 10
                start_timestep = self.rng.integers(10, max(11, max_start))

                # Generate duration
                duration = self.rng.integers(
                    issue_duration_range[0],
                    issue_duration_range[1] + 1
                )

                # Get parameters
                params = get_default_params(fault_type, severity)
                params.duration_timesteps = duration

                config = FaultConfig(
                    fault_type=fault_type,
                    node_id=node_id,
                    start_timestep=start_timestep,
                    duration_timesteps=duration,
                    parameters=params,
                    severity=severity,
                )

                schedule.append(config)

        return schedule

    def split_schedule(
        self,
        schedule: List[FaultConfig],
        train_ratio: float = 0.5,
        split_by: str = "fault_node",
    ) -> Tuple[List[FaultConfig], List[FaultConfig]]:
        """
        Split fault schedule into train and test sets.

        Args:
            schedule: List of fault configurations
            train_ratio: Ratio of data for training
            split_by: How to split ("fault_node", "stratified", or "random")
                - "fault_node": Split by fault node (random assignment)
                - "stratified": Split by fault node, stratified by node type
                - "random": Random split of individual issues

        Returns:
            Tuple of (train_schedule, test_schedule)
        """
        if split_by == "stratified":
            # Group fault nodes by their type
            by_type: Dict[str, List[int]] = {}
            for config in schedule:
                node_id = config.node_id
                node_type = self.node_metadata[node_id].node_type
                if node_type not in by_type:
                    by_type[node_type] = []
                if node_id not in by_type[node_type]:
                    by_type[node_type].append(node_id)

            train_nodes = set()
            test_nodes = set()

            # Separate types with multiple nodes vs single nodes
            multi_node_types = {t: n for t, n in by_type.items() if len(n) >= 2}
            single_node_types = {t: n for t, n in by_type.items() if len(n) == 1}

            # For types with multiple nodes, split proportionally
            for node_type, nodes in multi_node_types.items():
                nodes = list(set(nodes))  # Deduplicate
                self.rng.shuffle(nodes)
                n_train = max(1, int(len(nodes) * train_ratio))
                # Ensure at least one in each split
                n_train = max(1, min(n_train, len(nodes) - 1))
                train_nodes.update(nodes[:n_train])
                test_nodes.update(nodes[n_train:])

            # For single-node types, alternate between train and test
            # to ensure both splits see a variety of node types
            single_types_list = list(single_node_types.keys())
            self.rng.shuffle(single_types_list)
            for i, node_type in enumerate(single_types_list):
                node_id = single_node_types[node_type][0]
                if i % 2 == 0:
                    train_nodes.add(node_id)
                else:
                    test_nodes.add(node_id)

            train = [c for c in schedule if c.node_id in train_nodes]
            test = [c for c in schedule if c.node_id in test_nodes]

        elif split_by == "fault_node":
            # Group by fault node
            by_node = {}
            for config in schedule:
                if config.node_id not in by_node:
                    by_node[config.node_id] = []
                by_node[config.node_id].append(config)

            # Split nodes
            nodes = list(by_node.keys())
            self.rng.shuffle(nodes)
            n_train_nodes = int(len(nodes) * train_ratio)

            train_nodes = set(nodes[:n_train_nodes])
            test_nodes = set(nodes[n_train_nodes:])

            train = [c for c in schedule if c.node_id in train_nodes]
            test = [c for c in schedule if c.node_id in test_nodes]

        else:
            # Random split
            indices = np.arange(len(schedule))
            self.rng.shuffle(indices)
            n_train = int(len(schedule) * train_ratio)

            train = [schedule[i] for i in indices[:n_train]]
            test = [schedule[i] for i in indices[n_train:]]

        return train, test
