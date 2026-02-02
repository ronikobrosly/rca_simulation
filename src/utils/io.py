"""
File I/O utilities for saving and loading datasets.
"""

import json
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime


def save_graph_csv(
    graph: nx.DiGraph,
    output_path: Path,
) -> None:
    """
    Save graph as adjacency matrix CSV.

    Args:
        graph: NetworkX directed graph
        output_path: Path to save CSV
    """
    n = graph.number_of_nodes()
    node_names = [f"node_{i:03d}" for i in range(n)]

    # Create adjacency matrix
    adj_matrix = nx.to_numpy_array(graph, nodelist=range(n))

    df = pd.DataFrame(
        adj_matrix.astype(int),
        index=node_names,
        columns=node_names,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path)


def load_graph_csv(input_path: Path) -> nx.DiGraph:
    """
    Load graph from adjacency matrix CSV.
    """
    df = pd.read_csv(input_path, index_col=0)
    adj_matrix = df.values

    graph = nx.from_numpy_array(adj_matrix, create_using=nx.DiGraph)
    return graph


def save_node_metadata_csv(
    node_metadata: Dict,
    output_path: Path,
) -> None:
    """
    Save node metadata as CSV.
    """
    rows = []
    for node_id, meta in sorted(node_metadata.items()):
        if hasattr(meta, 'to_dict'):
            row = meta.to_dict()
        else:
            row = dict(meta) if isinstance(meta, dict) else {"node_id": node_id}
        rows.append(row)

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def load_node_metadata_csv(input_path: Path) -> pd.DataFrame:
    """
    Load node metadata from CSV.
    """
    return pd.read_csv(input_path)


def save_metrics_csv(
    metrics: pd.DataFrame,
    output_path: Path,
    compression: Optional[str] = None,
) -> None:
    """
    Save metrics DataFrame to CSV.

    Args:
        metrics: DataFrame with metrics
        output_path: Path to save CSV
        compression: Compression method (None, 'gzip', 'bz2')
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if compression == 'gzip':
        output_path = output_path.with_suffix('.csv.gz')

    metrics.to_csv(output_path, compression=compression)


def load_metrics_csv(
    input_path: Path,
    parse_dates: bool = True,
) -> pd.DataFrame:
    """
    Load metrics from CSV.
    """
    # Handle compressed files
    compression = None
    if str(input_path).endswith('.gz'):
        compression = 'gzip'

    df = pd.read_csv(
        input_path,
        index_col=0,
        parse_dates=parse_dates,
        compression=compression,
    )

    return df


def save_target_json(
    target_info: Dict,
    output_path: Path,
) -> None:
    """
    Save target/ground truth information as JSON.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert numpy types for JSON serialization
    def convert(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        elif isinstance(obj, datetime):
            return obj.isoformat()
        return obj

    def recursive_convert(d):
        if isinstance(d, dict):
            return {k: recursive_convert(v) for k, v in d.items()}
        elif isinstance(d, list):
            return [recursive_convert(v) for v in d]
        else:
            return convert(d)

    target_info = recursive_convert(target_info)

    with open(output_path, 'w') as f:
        json.dump(target_info, f, indent=2)


def load_target_json(input_path: Path) -> Dict:
    """
    Load target information from JSON.
    """
    with open(input_path) as f:
        return json.load(f)


def save_config_yaml(
    config: Dict,
    output_path: Path,
) -> None:
    """
    Save configuration as YAML.
    """
    import yaml

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)


def load_config_yaml(input_path: Path) -> Dict:
    """
    Load configuration from YAML.
    """
    import yaml

    with open(input_path) as f:
        return yaml.safe_load(f)


def create_dataset_readme(
    output_dir: Path,
    graph_stats: Dict,
    n_scenarios: int,
    n_issues: int,
) -> None:
    """
    Create README.md for the dataset.
    """
    content = f"""# Microservice RCA Simulation Dataset

## Overview

This dataset contains synthetic metrics for a {graph_stats['n_nodes']}-node microservice
architecture, designed for benchmarking Root Cause Analysis (RCA) methods.

## Dataset Statistics

- **Nodes**: {graph_stats['n_nodes']}
- **Edges**: {graph_stats['n_edges']}
- **Average Out-Degree**: {graph_stats['avg_out_degree']:.2f}
- **Traffic Scenarios**: {n_scenarios}
- **Total Issues**: {n_issues}

## Directory Structure

```
.
├── graph.csv                  # Adjacency matrix
├── graph.png                  # Dependency graph visualization
├── node_metadata.csv          # Node properties
├── <scenario>/
│   ├── config.yaml            # Scenario configuration
│   ├── normal/
│   │   └── metrics.csv        # Normal period metrics
│   ├── train/
│   │   └── issue_XXX/
│   │       ├── metrics.csv    # Issue period metrics
│   │       └── target.json    # Ground truth
│   └── test/
│       └── issue_XXX/
│           ├── metrics.csv
│           └── target.json
```

## File Formats

### graph.csv

Adjacency matrix where `graph[i][j] = 1` means node_i calls node_j.

### node_metadata.csv

| Column | Description |
|--------|-------------|
| node_id | Unique node identifier |
| name | Human-readable service name |
| type | Node type (web_service, database_sql, etc.) |
| layer | Graph layer (0 = frontend, higher = backend) |
| base_latency_ms | Baseline latency |
| base_availability | Baseline availability |

### metrics.csv

Columns are formatted as `node_XXX|metric|aggregation`:
- Latency: `node_000|latency|p50`, `p90`, `p95`, `p99`, `avg`
- Availability: `node_000|availability|avg`
- Requests: `node_000|requests|sum`

### target.json

Ground truth for each issue:
- `target`: SLO violation details at target node
- `root_cause`: Actual root cause node and fault type
- `metadata`: Additional information (propagation path, severity, etc.)

## Loading Data (Python)

```python
import pandas as pd
import networkx as nx

# Load graph
graph_df = pd.read_csv('graph.csv', index_col=0)
graph = nx.from_pandas_adjacency(graph_df, create_using=nx.DiGraph)

# Load metrics
metrics = pd.read_csv('low_traffic/normal/metrics.csv', index_col=0, parse_dates=True)

# Load ground truth
import json
with open('low_traffic/test/issue_000/target.json') as f:
    target = json.load(f)
```

## Citation

Generated using the Microservice RCA Simulation framework.
"""

    with open(output_dir / "README.md", 'w') as f:
        f.write(content)


# Color scheme for node types
NODE_TYPE_COLORS = {
    "api_gateway": "#E74C3C",       # Red - entry points
    "web_service": "#3498DB",       # Blue - application logic
    "lambda_function": "#9B59B6",   # Purple - serverless
    "database_sql": "#27AE60",      # Green - relational DB
    "database_nosql": "#2ECC71",    # Light green - NoSQL
    "cache": "#F39C12",             # Orange - caching
    "message_queue": "#E67E22",     # Dark orange - messaging
    "object_storage": "#1ABC9C",    # Teal - storage
    "search_service": "#34495E",    # Dark gray - search
    "ml_inference": "#8E44AD",      # Dark purple - ML
    "external_api": "#95A5A6",      # Gray - external
}


def save_graph_image(
    graph: nx.DiGraph,
    node_metadata: Dict,
    output_path: Path,
    figsize: tuple = (20, 16),
    dpi: int = 150,
    show_labels: bool = True,
    title: str = "Microservice Dependency Graph",
) -> None:
    """
    Save a visualization of the microservice dependency graph.

    Args:
        graph: NetworkX directed graph
        node_metadata: Dictionary mapping node IDs to NodeMetadata objects
        output_path: Path to save the image (PNG)
        figsize: Figure size in inches (width, height)
        dpi: Resolution in dots per inch
        show_labels: Whether to show node name labels
        title: Title for the graph
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=figsize)

    # Get layer assignments for hierarchical layout
    layers = {}
    for node_id, meta in node_metadata.items():
        layer = meta.layer if hasattr(meta, 'layer') else meta.get('layer', 0)
        if layer not in layers:
            layers[layer] = []
        layers[layer].append(node_id)

    # Create hierarchical positions
    pos = {}
    n_layers = max(layers.keys()) + 1

    for layer, nodes in layers.items():
        n_nodes = len(nodes)
        # Spread nodes horizontally within each layer
        for i, node in enumerate(sorted(nodes)):
            # Add some jitter to avoid perfect alignment
            x = (i + 0.5) / max(n_nodes, 1) + np.random.uniform(-0.02, 0.02)
            y = 1 - (layer / max(n_layers - 1, 1))  # Layer 0 at top
            pos[node] = (x, y)

    # Get node colors based on type
    node_colors = []
    for node_id in graph.nodes():
        meta = node_metadata.get(node_id)
        if meta:
            node_type = meta.node_type if hasattr(meta, 'node_type') else meta.get('type', 'web_service')
        else:
            node_type = 'web_service'
        node_colors.append(NODE_TYPE_COLORS.get(node_type, '#3498DB'))

    # Get node sizes based on degree (more connections = larger)
    degrees = dict(graph.degree())
    max_degree = max(degrees.values()) if degrees else 1
    node_sizes = [300 + 700 * (degrees.get(n, 0) / max_degree) for n in graph.nodes()]

    # Draw edges with transparency
    nx.draw_networkx_edges(
        graph, pos,
        ax=ax,
        edge_color='#BDC3C7',
        alpha=0.5,
        arrows=True,
        arrowsize=10,
        arrowstyle='-|>',
        connectionstyle='arc3,rad=0.1',
        width=0.8,
    )

    # Draw nodes
    nx.draw_networkx_nodes(
        graph, pos,
        ax=ax,
        node_color=node_colors,
        node_size=node_sizes,
        alpha=0.9,
        edgecolors='white',
        linewidths=1.5,
    )

    # Draw labels if requested
    if show_labels:
        # For large graphs, only show labels for important nodes
        if len(graph.nodes()) > 50:
            # Show labels for layer 0 and high-degree nodes
            labels = {}
            for node_id in graph.nodes():
                meta = node_metadata.get(node_id)
                if meta:
                    layer = meta.layer if hasattr(meta, 'layer') else meta.get('layer', 0)
                    name = meta.name if hasattr(meta, 'name') else meta.get('name', f'node_{node_id}')
                else:
                    layer = 0
                    name = f'node_{node_id}'

                # Show label for layer 0 or high-degree nodes
                if layer == 0 or degrees.get(node_id, 0) >= max_degree * 0.5:
                    # Shorten name for readability
                    short_name = name.split('_')[0][:8] if '_' in name else name[:8]
                    labels[node_id] = short_name

            nx.draw_networkx_labels(
                graph, pos,
                labels=labels,
                ax=ax,
                font_size=7,
                font_weight='bold',
            )
        else:
            # Show all labels for smaller graphs
            labels = {}
            for node_id in graph.nodes():
                meta = node_metadata.get(node_id)
                if meta:
                    name = meta.name if hasattr(meta, 'name') else meta.get('name', f'node_{node_id}')
                else:
                    name = f'node_{node_id}'
                # Shorten name
                short_name = name.replace('_service', '').replace('_', '\n')[:15]
                labels[node_id] = short_name

            nx.draw_networkx_labels(
                graph, pos,
                labels=labels,
                ax=ax,
                font_size=6,
            )

    # Add layer labels on the left
    for layer in range(n_layers):
        y = 1 - (layer / max(n_layers - 1, 1))
        layer_names = {
            0: "Layer 0\n(API Gateway)",
            1: "Layer 1\n(Edge Services)",
            2: "Layer 2\n(Business Logic)",
            3: "Layer 3\n(Domain Services)",
            4: "Layer 4\n(Infrastructure)",
        }
        label = layer_names.get(layer, f"Layer {layer}")
        ax.text(-0.08, y, label, transform=ax.transAxes,
                fontsize=9, verticalalignment='center',
                fontweight='bold', color='#2C3E50')

    # Create legend for node types
    legend_patches = []
    # Get unique node types in the graph
    present_types = set()
    for node_id in graph.nodes():
        meta = node_metadata.get(node_id)
        if meta:
            node_type = meta.node_type if hasattr(meta, 'node_type') else meta.get('type', 'web_service')
            present_types.add(node_type)

    for node_type in sorted(present_types):
        color = NODE_TYPE_COLORS.get(node_type, '#3498DB')
        label = node_type.replace('_', ' ').title()
        legend_patches.append(mpatches.Patch(color=color, label=label))

    ax.legend(
        handles=legend_patches,
        loc='upper right',
        bbox_to_anchor=(1.15, 1),
        fontsize=8,
        title='Node Types',
        title_fontsize=9,
    )

    # Set title and styling
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.axis('off')

    # Add statistics annotation
    stats_text = f"Nodes: {graph.number_of_nodes()} | Edges: {graph.number_of_edges()}"
    ax.text(0.5, -0.02, stats_text, transform=ax.transAxes,
            fontsize=10, ha='center', color='#7F8C8D')

    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)
