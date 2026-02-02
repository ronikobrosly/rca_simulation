"""
Visualization utilities for exploring generated datasets.
"""

import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def plot_graph_topology(
    graph: nx.DiGraph,
    node_metadata: pd.DataFrame,
    figsize: Tuple[int, int] = (16, 12),
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Plot the service dependency graph with layers.

    Args:
        graph: NetworkX directed graph
        node_metadata: DataFrame with node properties
        figsize: Figure size
        save_path: Optional path to save the figure

    Returns:
        matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Create layer-based positions
    pos = {}
    layer_counts = {}

    for _, row in node_metadata.iterrows():
        layer = row['layer']
        if layer not in layer_counts:
            layer_counts[layer] = 0

        # Position: x based on layer, y spread within layer
        pos[row['node_id']] = (layer, layer_counts[layer])
        layer_counts[layer] += 1

    # Adjust y positions to center each layer
    max_count = max(layer_counts.values())
    for node_id, (x, y) in pos.items():
        layer = x
        count = layer_counts[layer]
        offset = (max_count - count) / 2
        pos[node_id] = (x, y + offset)

    # Color nodes by type
    node_types = node_metadata.set_index('node_id')['type'].to_dict()
    unique_types = list(set(node_types.values()))
    color_map = plt.cm.tab20(np.linspace(0, 1, len(unique_types)))
    type_colors = {t: color_map[i] for i, t in enumerate(unique_types)}
    node_colors = [type_colors[node_types.get(n, 'unknown')] for n in graph.nodes()]

    # Draw
    nx.draw(
        graph, pos, ax=ax,
        node_color=node_colors,
        node_size=200,
        with_labels=False,
        arrows=True,
        arrowsize=10,
        edge_color='gray',
        alpha=0.8,
    )

    # Add legend
    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=color, markersize=10, label=t)
        for t, color in type_colors.items()
    ]
    ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1, 1))

    ax.set_title("Microservice Dependency Graph")
    ax.set_xlabel("Layer (0 = Frontend, higher = Backend)")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def plot_latency_distribution(
    metrics: pd.DataFrame,
    node_names: Optional[List[str]] = None,
    figsize: Tuple[int, int] = (14, 6),
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Plot latency distribution for selected nodes.

    Args:
        metrics: DataFrame with metrics
        node_names: Optional list of node names to plot
        figsize: Figure size
        save_path: Optional path to save the figure

    Returns:
        matplotlib Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Get latency columns
    latency_cols = [c for c in metrics.columns if '|latency|' in c]

    if node_names:
        latency_cols = [c for c in latency_cols if any(n in c for n in node_names)]

    # Plot p99 latency over time
    p99_cols = [c for c in latency_cols if 'p99' in c][:10]  # Limit to 10

    ax1 = axes[0]
    for col in p99_cols:
        node_name = col.split('|')[0]
        ax1.plot(metrics.index, metrics[col], label=node_name, alpha=0.7)

    ax1.set_xlabel("Time")
    ax1.set_ylabel("Latency (ms)")
    ax1.set_title("P99 Latency Over Time")
    ax1.legend(bbox_to_anchor=(1, 1), fontsize=8)

    # Plot latency histogram
    ax2 = axes[1]
    avg_cols = [c for c in latency_cols if 'avg' in c][:10]

    for col in avg_cols:
        node_name = col.split('|')[0]
        ax2.hist(metrics[col], bins=50, alpha=0.5, label=node_name)

    ax2.set_xlabel("Latency (ms)")
    ax2.set_ylabel("Frequency")
    ax2.set_title("Latency Distribution")
    ax2.legend(fontsize=8)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def plot_issue_comparison(
    normal_metrics: pd.DataFrame,
    issue_metrics: pd.DataFrame,
    root_cause_node: str,
    target_node: str,
    figsize: Tuple[int, int] = (14, 8),
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Compare normal vs issue metrics for root cause and target nodes.

    Args:
        normal_metrics: Normal period metrics
        issue_metrics: Issue period metrics
        root_cause_node: Node name where fault was injected
        target_node: Target node (layer 0)
        figsize: Figure size
        save_path: Optional path to save the figure

    Returns:
        matplotlib Figure
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    # Find relevant time window in normal metrics
    issue_start = issue_metrics.index[0]
    issue_end = issue_metrics.index[-1]
    normal_window = normal_metrics[
        (normal_metrics.index >= issue_start) &
        (normal_metrics.index <= issue_end)
    ]

    # Plot root cause latency
    rc_latency_col = f"{root_cause_node}|latency|p99"
    if rc_latency_col in normal_metrics.columns:
        axes[0, 0].plot(
            normal_window.index, normal_window[rc_latency_col],
            label='Normal', color='blue', alpha=0.7
        )
        axes[0, 0].plot(
            issue_metrics.index, issue_metrics[rc_latency_col],
            label='During Issue', color='red', alpha=0.7
        )
        axes[0, 0].set_title(f"Root Cause ({root_cause_node}) - P99 Latency")
        axes[0, 0].legend()

    # Plot root cause availability
    rc_avail_col = f"{root_cause_node}|availability|avg"
    if rc_avail_col in normal_metrics.columns:
        axes[0, 1].plot(
            normal_window.index, normal_window[rc_avail_col],
            label='Normal', color='blue', alpha=0.7
        )
        axes[0, 1].plot(
            issue_metrics.index, issue_metrics[rc_avail_col],
            label='During Issue', color='red', alpha=0.7
        )
        axes[0, 1].set_title(f"Root Cause ({root_cause_node}) - Availability")
        axes[0, 1].legend()

    # Plot target latency
    tgt_latency_col = f"{target_node}|latency|p99"
    if tgt_latency_col in normal_metrics.columns:
        axes[1, 0].plot(
            normal_window.index, normal_window[tgt_latency_col],
            label='Normal', color='blue', alpha=0.7
        )
        axes[1, 0].plot(
            issue_metrics.index, issue_metrics[tgt_latency_col],
            label='During Issue', color='red', alpha=0.7
        )
        axes[1, 0].set_title(f"Target ({target_node}) - P99 Latency")
        axes[1, 0].legend()

    # Plot target availability
    tgt_avail_col = f"{target_node}|availability|avg"
    if tgt_avail_col in normal_metrics.columns:
        axes[1, 1].plot(
            normal_window.index, normal_window[tgt_avail_col],
            label='Normal', color='blue', alpha=0.7
        )
        axes[1, 1].plot(
            issue_metrics.index, issue_metrics[tgt_avail_col],
            label='During Issue', color='red', alpha=0.7
        )
        axes[1, 1].set_title(f"Target ({target_node}) - Availability")
        axes[1, 1].legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def plot_fault_severity_distribution(
    dataset_dir: Path,
    scenario: str = "high_traffic",
    figsize: Tuple[int, int] = (12, 5),
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Plot distribution of fault types and severities.

    Args:
        dataset_dir: Path to dataset directory
        scenario: Traffic scenario to analyze
        figsize: Figure size
        save_path: Optional path to save the figure

    Returns:
        matplotlib Figure
    """
    import json

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Collect fault info from all issues
    fault_types = []
    severities = []
    z_scores = []

    for split in ['train', 'test']:
        split_dir = dataset_dir / scenario / split
        if not split_dir.exists():
            continue

        for issue_dir in split_dir.iterdir():
            target_file = issue_dir / 'target.json'
            if target_file.exists():
                with open(target_file) as f:
                    target = json.load(f)
                    fault_types.append(target['root_cause']['fault_type'])
                    severities.append(target['metadata']['fault_parameters']['severity'])
                    z_scores.append(target['metadata']['anomaly_severity']['latency_z_score'])

    # Plot fault type distribution
    from collections import Counter
    fault_counts = Counter(fault_types)
    axes[0].bar(fault_counts.keys(), fault_counts.values())
    axes[0].set_xlabel("Fault Type")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Fault Type Distribution")
    axes[0].tick_params(axis='x', rotation=45)

    # Plot severity distribution
    severity_counts = Counter(severities)
    axes[1].bar(severity_counts.keys(), severity_counts.values())
    axes[1].set_xlabel("Severity")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Severity Distribution")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig
