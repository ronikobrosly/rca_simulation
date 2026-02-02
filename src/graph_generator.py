"""
Graph generation module for microservice topology.

Generates a realistic directed acyclic graph (DAG) representing
service dependencies in a microservice architecture.
"""

import networkx as nx
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field

from .node_types import (
    NODE_TYPE_CONFIGS,
    DEFAULT_NODE_TYPE_DISTRIBUTION,
    get_node_type_for_layer,
    generate_node_name,
)


@dataclass
class GraphConfig:
    """Configuration for graph generation."""
    n_nodes: int = 100
    n_layers: int = 5
    layer_distribution: List[float] = field(
        default_factory=lambda: [0.03, 0.07, 0.20, 0.35, 0.35]
    )
    min_out_degree: int = 1
    max_out_degree: int = 8
    cross_layer_prob: float = 0.1  # Probability of skipping layers
    seed: int = 42


@dataclass
class NodeMetadata:
    """Metadata for a single node."""
    node_id: int
    name: str
    node_type: str
    layer: int
    base_latency_ms: float
    base_availability: float

    def to_dict(self) -> Dict:
        return {
            "node_id": self.node_id,
            "name": self.name,
            "type": self.node_type,
            "layer": self.layer,
            "base_latency_ms": self.base_latency_ms,
            "base_availability": self.base_availability,
        }


class MicroserviceGraphGenerator:
    """Generates realistic microservice dependency graphs."""

    def __init__(self, config: Optional[GraphConfig] = None):
        self.config = config or GraphConfig()
        self.rng = np.random.default_rng(self.config.seed)

    def generate(self) -> Tuple[nx.DiGraph, Dict[int, NodeMetadata]]:
        """
        Generate the service graph and node metadata.

        Returns:
            graph: Directed acyclic graph of service dependencies
            node_metadata: Dictionary mapping node IDs to NodeMetadata
        """
        n = self.config.n_nodes

        # Step 1: Assign nodes to layers
        layer_assignments = self._assign_layers(n)

        # Step 2: Assign node types based on layer
        node_types = self._assign_node_types(layer_assignments)

        # Step 3: Create edges (caller -> callee, from lower to higher layers)
        edges = self._create_edges(layer_assignments)

        # Step 4: Build the graph
        graph = nx.DiGraph()
        graph.add_nodes_from(range(n))
        graph.add_edges_from(edges)

        # Step 5: Ensure all nodes are reachable from layer 0
        graph = self._ensure_connectivity(graph, layer_assignments)

        # Step 6: Verify DAG property
        if not nx.is_directed_acyclic_graph(graph):
            raise ValueError("Generated graph is not a DAG")

        # Step 7: Build node metadata
        node_metadata = {}
        for i in range(n):
            node_type = node_types[i]
            props = NODE_TYPE_CONFIGS[node_type]
            base_latency = props.sample_base_latency(self.rng)

            node_metadata[i] = NodeMetadata(
                node_id=i,
                name=generate_node_name(node_type, i, self.rng),
                node_type=node_type,
                layer=layer_assignments[i],
                base_latency_ms=base_latency,
                base_availability=props.base_availability,
            )

        # Add metadata to graph nodes
        for node_id, meta in node_metadata.items():
            graph.nodes[node_id].update(meta.to_dict())

        return graph, node_metadata

    def _assign_layers(self, n_nodes: int) -> List[int]:
        """
        Assign nodes to layers based on the distribution.

        Layer 0 is the frontend (API gateways), higher layers are backend.
        """
        distribution = np.array(self.config.layer_distribution)
        distribution = distribution / distribution.sum()  # Normalize

        # Calculate counts per layer
        counts = (distribution * n_nodes).astype(int)

        # Ensure at least 1 node in layer 0 (target nodes) and last layer
        if counts[0] < 1:
            counts[0] = 1
        if counts[-1] < 1:
            counts[-1] = 1

        # Handle rounding - add remainder to the largest layer
        remainder = n_nodes - counts.sum()
        if remainder > 0:
            largest_layer = np.argmax(counts)
            counts[largest_layer] += remainder
        elif remainder < 0:
            # Remove from largest non-essential layer
            for layer in sorted(range(1, len(counts) - 1), key=lambda x: -counts[x]):
                while remainder < 0 and counts[layer] > 1:
                    counts[layer] -= 1
                    remainder += 1

        # Create assignments
        assignments = []
        for layer, count in enumerate(counts):
            assignments.extend([layer] * count)

        # Shuffle within constraints (keep layer 0 nodes at the start for targets)
        layer_0_count = counts[0]
        rest = assignments[layer_0_count:]
        self.rng.shuffle(rest)
        assignments = assignments[:layer_0_count] + list(rest)

        return assignments

    def _assign_node_types(self, layer_assignments: List[int]) -> List[str]:
        """
        Assign node types based on layer and type distribution.
        """
        # First pass: assign types respecting layer constraints
        types = []
        type_counts = {t: 0 for t in NODE_TYPE_CONFIGS.keys()}

        for layer in layer_assignments:
            node_type = get_node_type_for_layer(layer, self.rng)
            types.append(node_type)
            type_counts[node_type] += 1

        # Second pass: try to match the target distribution more closely
        # by swapping types within compatible layers
        target_counts = DEFAULT_NODE_TYPE_DISTRIBUTION.copy()
        total = sum(target_counts.values())
        n = len(layer_assignments)

        for node_type, target in target_counts.items():
            target_count = int((target / total) * n)
            current_count = type_counts[node_type]

            if current_count < target_count:
                # Need more of this type - find candidates to swap
                props = NODE_TYPE_CONFIGS[node_type]
                for i, (current_type, layer) in enumerate(zip(types, layer_assignments)):
                    if current_type != node_type and layer in props.typical_layers:
                        # Check if we have excess of current type
                        current_target = int((target_counts[current_type] / total) * n)
                        if type_counts[current_type] > current_target:
                            types[i] = node_type
                            type_counts[node_type] += 1
                            type_counts[current_type] -= 1
                            if type_counts[node_type] >= target_count:
                                break

        return types

    def _create_edges(self, layer_assignments: List[int]) -> List[Tuple[int, int]]:
        """
        Create edges respecting layer structure.

        Edges go from callers (lower layers) to callees (higher layers).
        """
        edges = []
        n = len(layer_assignments)
        n_layers = self.config.n_layers

        for node_id in range(n):
            layer = layer_assignments[node_id]

            # Leaf nodes (last layer) don't call anyone
            if layer >= n_layers - 1:
                continue

            # Find candidates in deeper layers
            candidates = [
                i for i in range(n)
                if layer_assignments[i] > layer
            ]

            if not candidates:
                continue

            # Determine out-degree
            out_degree = self.rng.integers(
                self.config.min_out_degree,
                self.config.max_out_degree + 1
            )
            out_degree = min(out_degree, len(candidates))

            # Select targets with preference for next layer
            targets = self._select_targets(
                candidates,
                layer_assignments,
                layer,
                out_degree
            )

            for target in targets:
                edges.append((node_id, target))

        return edges

    def _select_targets(
        self,
        candidates: List[int],
        layer_assignments: List[int],
        source_layer: int,
        n_targets: int
    ) -> List[int]:
        """
        Select target nodes with preference for adjacent layers.
        """
        # Group candidates by layer distance
        next_layer = [c for c in candidates if layer_assignments[c] == source_layer + 1]
        skip_layers = [c for c in candidates if layer_assignments[c] > source_layer + 1]

        targets = []

        # Prefer next layer
        if next_layer:
            n_next = min(len(next_layer), n_targets)
            # Use probability for skip connections
            n_skip = 0
            for _ in range(n_targets - n_next):
                if self.rng.random() < self.config.cross_layer_prob and skip_layers:
                    n_skip += 1

            n_next = n_targets - n_skip
            targets.extend(self.rng.choice(next_layer, size=min(n_next, len(next_layer)), replace=False).tolist())

            if n_skip > 0 and skip_layers:
                targets.extend(self.rng.choice(skip_layers, size=min(n_skip, len(skip_layers)), replace=False).tolist())
        else:
            # No next layer nodes, use skip connections
            if skip_layers:
                targets = self.rng.choice(skip_layers, size=min(n_targets, len(skip_layers)), replace=False).tolist()

        return targets

    def _ensure_connectivity(
        self,
        graph: nx.DiGraph,
        layer_assignments: List[int]
    ) -> nx.DiGraph:
        """
        Ensure all nodes are reachable from layer 0 nodes.

        This is important because we want faults to propagate to the targets.
        """
        # Find layer 0 nodes (targets)
        layer_0_nodes = [i for i, layer in enumerate(layer_assignments) if layer == 0]

        # Find all nodes reachable from layer 0
        reachable = set()
        for start in layer_0_nodes:
            reachable.update(nx.descendants(graph, start))
        reachable.update(layer_0_nodes)

        # Find unreachable nodes
        all_nodes = set(range(len(layer_assignments)))
        unreachable = all_nodes - reachable

        # Connect unreachable nodes
        for node in unreachable:
            node_layer = layer_assignments[node]

            # Find a node in a lower layer that can call this node
            callers = [
                i for i in reachable
                if layer_assignments[i] < node_layer
            ]

            if callers:
                caller = self.rng.choice(callers)
                graph.add_edge(caller, node)
                reachable.add(node)
            else:
                # If no valid caller, connect to a layer 0 node directly
                # This shouldn't happen often with proper layer distribution
                if layer_0_nodes and node_layer > 0:
                    graph.add_edge(layer_0_nodes[0], node)
                    reachable.add(node)

        return graph

    def validate(self, graph: nx.DiGraph, node_metadata: Dict[int, NodeMetadata]) -> bool:
        """
        Validate the generated graph.

        Returns True if all validations pass.
        """
        # Check DAG property
        if not nx.is_directed_acyclic_graph(graph):
            raise ValueError("Graph is not a DAG")

        # Check no isolated nodes
        isolated = list(nx.isolates(graph))
        if isolated:
            raise ValueError(f"Graph has isolated nodes: {isolated}")

        # Check layer structure (edges go to deeper layers)
        for u, v in graph.edges():
            u_layer = node_metadata[u].layer
            v_layer = node_metadata[v].layer
            if u_layer >= v_layer:
                raise ValueError(f"Edge ({u}, {v}) violates layer structure: {u_layer} >= {v_layer}")

        # Check connectivity from layer 0
        layer_0_nodes = [i for i, meta in node_metadata.items() if meta.layer == 0]
        reachable = set()
        for start in layer_0_nodes:
            reachable.update(nx.descendants(graph, start))
        reachable.update(layer_0_nodes)

        if len(reachable) != len(node_metadata):
            unreachable = set(node_metadata.keys()) - reachable
            raise ValueError(f"Nodes not reachable from layer 0: {unreachable}")

        return True

    def get_graph_statistics(self, graph: nx.DiGraph) -> Dict:
        """
        Compute statistics about the generated graph.
        """
        in_degrees = [d for _, d in graph.in_degree()]
        out_degrees = [d for _, d in graph.out_degree()]

        return {
            "n_nodes": graph.number_of_nodes(),
            "n_edges": graph.number_of_edges(),
            "avg_in_degree": np.mean(in_degrees),
            "avg_out_degree": np.mean(out_degrees),
            "max_in_degree": max(in_degrees),
            "max_out_degree": max(out_degrees),
            "density": nx.density(graph),
            "is_dag": nx.is_directed_acyclic_graph(graph),
        }
