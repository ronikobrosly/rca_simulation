# Microservice RCA Simulation

A large-scale synthetic dataset generator for benchmarking Root Cause Analysis (RCA) methods in microservice architectures. Inspired by the PetShop dataset but scaled to 100+ microservices with expanded fault types.

## Features

- **100-node microservice graph** with realistic layered topology
- **11 node types**: API gateways, web services, databases, caches, queues, etc.
- **12 fault types**: CPU hog, memory leak, network partition, cold start, etc.
- **Causal metric propagation**: Faults propagate through the dependency graph
- **Multiple traffic scenarios**: Low, high, and temporal (diurnal/weekly) patterns
- **Ground truth labels**: Full provenance for each injected fault

## Installation

Using `uv` (recommended):

```bash
cd microservice_simulation

# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv pip install -e .
```

Alternative with pip:

```bash
pip install -e .
```

## Quick Start

### Generate a Dataset

```bash
# Using the CLI
python -m src.cli -o ./output/my_dataset --nodes 100 --layers 6 --seed 44

# Or with options
python -m src.cli \
    --output ./output/large_dataset \
    --nodes 100 \
    --layers 5 \
    --fault-nodes 18 \
    --issues-per-node 10 \
    --scenarios low_traffic high_traffic temporal_traffic
```

### Programmatic Usage

```python
from src.dataset_builder import build_dataset, DatasetBuilder, DatasetConfig

# Quick build with defaults
output_path = build_dataset(
    output_dir="./output/my_simulation",
    n_nodes=100,
    seed=42,
)

# Or with full configuration
config = DatasetConfig(
    output_dir="./output/custom_simulation",
    n_nodes=100,
    n_layers=5,
    seed=42,
    n_fault_nodes=18,
    issues_per_node=10,
    normal_period_days=14,
    traffic_scenarios=["low_traffic", "high_traffic", "temporal_traffic"],
)

builder = DatasetBuilder(config)
output_path = builder.build()
```

### Using Individual Components

```python
from src.graph_generator import MicroserviceGraphGenerator, GraphConfig
from src.metric_generator import BaselineMetricGenerator
from src.fault_injector import FaultInjector

# Generate graph
graph_config = GraphConfig(n_nodes=100, n_layers=5, seed=42)
generator = MicroserviceGraphGenerator(graph_config)
graph, node_metadata = generator.generate()

# Generate baseline metrics
metric_gen = BaselineMetricGenerator(graph, node_metadata, seed=42)
baseline_metrics = metric_gen.generate(traffic_scenario="high_traffic")

# Inject faults
fault_injector = FaultInjector(graph, node_metadata, seed=42)
fault_nodes = fault_injector.select_fault_nodes(n_fault_nodes=18)
fault_schedule = fault_injector.generate_fault_schedule(fault_nodes)

# Apply a fault
fault_config = fault_schedule[0]
issue_metrics, propagation_info = fault_injector.inject_fault(
    baseline_metrics.copy(),
    fault_config,
)
```

## Output Structure

```
output/simulation_100_microservices/
├── README.md                      # Dataset documentation
├── graph.csv                      # Adjacency matrix (100×100)
├── node_metadata.csv              # Node properties
│
├── low_traffic/
│   ├── config.yaml                # Traffic scenario config
│   ├── normal/
│   │   └── metrics.csv            # Normal period metrics (~4000 timesteps)
│   ├── train/
│   │   ├── issue_000/
│   │   │   ├── metrics.csv        # Issue period metrics
│   │   │   └── target.json        # Ground truth root cause
│   │   └── ...
│   └── test/
│       └── ...
│
├── high_traffic/
│   └── ...
│
└── temporal_traffic/
    └── ...
```

## File Formats

### graph.csv

Adjacency matrix where `graph[i][j] = 1` means node_i calls node_j:

```csv
,node_000,node_001,...
node_000,0,1,...
node_001,0,0,...
```

### node_metadata.csv

```csv
node_id,name,type,layer,base_latency_ms,base_availability
0,api_gateway_000,api_gateway,0,10.5,0.9999
1,user_service_001,web_service,1,45.2,0.999
```

### metrics.csv

Columns formatted as `node_XXX|metric|aggregation`:

```csv
timestamp,node_000|latency|p50,node_000|latency|p99,...
2024-01-01T00:00:00Z,8.5,18.7,...
2024-01-01T00:05:00Z,9.1,19.2,...
```

### target.json

```json
{
  "target": {
    "node": "api_gateway_000",
    "metric": "latency",
    "aggregation": "p99",
    "slo_threshold": 100,
    "observed_value": 287.5
  },
  "root_cause": {
    "node": "payment_service_042",
    "fault_type": "cpu_hog"
  },
  "metadata": {
    "propagation_path": ["payment_service_042", "checkout_service", "api_gateway_000"],
    "graph_distance": 2
  }
}
```

## Loading Data

```python
import pandas as pd
import networkx as nx
import json

# Load graph
graph_df = pd.read_csv('output/simulation_100_microservices/graph.csv', index_col=0)
graph = nx.from_pandas_adjacency(graph_df, create_using=nx.DiGraph)

# Load node metadata
metadata = pd.read_csv('output/simulation_100_microservices/node_metadata.csv')

# Load normal metrics
metrics = pd.read_csv(
    'output/simulation_100_microservices/high_traffic/normal/metrics.csv',
    index_col=0,
    parse_dates=True,
)

# Convert to multi-index columns
metrics.columns = pd.MultiIndex.from_tuples(
    [tuple(c.split('|')) for c in metrics.columns],
    names=['node', 'metric', 'aggregation']
)

# Load ground truth
with open('output/simulation_100_microservices/high_traffic/test/issue_000/target.json') as f:
    target = json.load(f)

print(f"Root cause: {target['root_cause']['node']}")
print(f"Fault type: {target['root_cause']['fault_type']}")
```

## Configuration

See `config/default_config.yaml` for all available options:

- **Graph**: Number of nodes, layers, degree distribution
- **Metrics**: Time resolution, latency quantiles, noise levels
- **Faults**: Number of fault nodes, issues per node, fault type distribution
- **Propagation**: Decay factor, propagation mode
- **Traffic**: Scenarios with different load patterns

## Node Types

| Type | Count | Layer | Base Latency | Description |
|------|-------|-------|--------------|-------------|
| api_gateway | 2 | 0 | 5-15ms | Entry points |
| web_service | 35 | 1-3 | 20-150ms | Application logic |
| lambda_function | 15 | 2-3 | 50-300ms | Serverless functions |
| database_sql | 10 | 4 | 5-50ms | Relational databases |
| database_nosql | 8 | 4 | 2-30ms | Document/key-value stores |
| cache | 8 | 4 | 1-5ms | Redis/Memcached |
| message_queue | 7 | 4 | 10-100ms | Async messaging |
| object_storage | 5 | 4 | 50-300ms | Blob storage |
| search_service | 3 | 3-4 | 20-150ms | Search engines |
| ml_inference | 4 | 3-4 | 100-1000ms | ML model serving |
| external_api | 3 | 4 | 100-2000ms | Third-party APIs |

## Fault Types

| Fault Type | Latency Effect | Availability Effect | Applicable Node Types |
|------------|----------------|---------------------|----------------------|
| cpu_hog | +50-500ms (quadratic with CPU load) | -1-5% | web_service, search_service, ml_inference |
| memory_leak | Gradual +10-200ms (exponential) | Gradual -5-20% | web_service, ml_inference, lambda_function |
| request_overload | +100-2000ms (quadratic with load) | -5-30% | database_sql, database_nosql, cache, message_queue, search_service |
| misconfiguration | 1.5-2.5× latency increase | -10-50% (error rate dependent) | All types (most universal) |
| network_partition | +500-5000ms (timeout impact) | -20-80% (partition probability) | external_api, web_service |
| dependency_timeout | +timeout value (5000ms typical) | -5-20% | All calling services |
| cold_start | +200-2000ms per request | 0% | lambda_function (serverless only) |
| cache_miss_storm | +50-500ms (per miss × storm factor) | 0% (indirect impact) | cache, search_service |
| connection_pool_exhaustion | +100-1000ms (gradual buildup) | -5-20% (gradual) | database_sql, database_nosql |
| disk_io_saturation | +100-1000ms (I/O wait factor) | -2-10% | database_sql, database_nosql, object_storage |
| gc_pause | +50-500ms (intermittent spikes) | 0% | web_service, lambda_function, ml_inference |
| thread_starvation | +200-2000ms (gradual contention) | -5-15% (gradual) | web_service |

### Severity Levels

Each fault can be injected at three severity levels:

| Severity | Multiplier | Description |
|----------|------------|-------------|
| mild | 0.5× | Subtle anomalies, harder to detect |
| moderate | 1.0× | Standard baseline parameters |
| severe | 2.0× | Obvious anomalies, easier to detect |

## Traffic Scenarios

| Scenario | Base RPS | Pattern | Use Case |
|----------|----------|---------|----------|
| low_traffic | 500 RPS | Constant | Off-peak / development testing |
| high_traffic | 5,000 RPS | Constant | Peak hours / stress testing |
| temporal_traffic | 2,000 RPS base | Diurnal + Weekly + AR(1) | Realistic production patterns |

Each scenario includes:
- Normal baseline metrics (14 days, 4,032 timesteps at 5-minute resolution)
- 90 training issues
- 90 test issues

## Understanding and Using Output Data

### Data Statistics

- **Total nodes**: 100
- **Total edges**: ~400-600 (typical out-degree: 2-4 per node)
- **Layers**: 5 (frontend → middleware → business logic → domain → infrastructure)
- **Normal period**: 14 days (4,032 timesteps at 5-minute intervals)
- **Issues per fault node**: 10
- **Fault nodes**: 18 (distributed across layers 1-4)
- **Total issues per scenario**: 180 (90 train + 90 test)
- **Total issues across all scenarios**: 540

### Detailed File Formats

#### graph.csv

A 100×100 adjacency matrix representing service dependencies:
- Rows/columns: `node_000` through `node_099`
- Values: `0` or `1` indicating edges (caller → callee)
- Read as: `graph[i][j] = 1` means service i calls service j

#### node_metadata.csv

| Column | Type | Description |
|--------|------|-------------|
| node_id | int | Unique identifier (0-99) |
| name | string | Human-readable name (e.g., "payment_service_042") |
| type | string | One of 11 node types |
| layer | int | 0 (frontend) to 4 (backend) |
| base_latency_ms | float | Normal operating latency |
| base_availability | float | Normal availability (0.99-0.99999) |

#### metrics.csv

Time series data with 5-minute resolution:
- **Column format**: `node_XXX|metric|aggregation`
- **Latency metrics**: p50, p90, p95, p99, avg (in milliseconds)
- **Availability metrics**: avg (ratio 0-1)
- **Request metrics**: sum (count per interval)
- **Normal period**: 4,032 rows (14 days × 288 intervals/day)
- **Issue windows**: ~300 rows (25 hours: 1hr before + 2-4hr issue + 1hr after)

#### target.json (Ground Truth)

```json
{
  "target": {
    "node": "api_gateway_000",
    "node_id": 0,
    "metric": "latency",
    "aggregation": "p99",
    "slo_threshold": 27.8,
    "observed_value": 59.4
  },
  "root_cause": {
    "node": "report_service_081",
    "node_id": 81,
    "node_type": "web_service",
    "fault_type": "cpu_hog",
    "fault_start": "2024-01-10 00:00:00+00:00"
  },
  "metadata": {
    "fault_parameters": {
      "severity": "mild",
      "duration_timesteps": 28
    },
    "propagation_path": ["report_service_081", "edge_gateway_001", "api_gateway_000"],
    "graph_distance": 2,
    "issue_id": "issue_000",
    "traffic_scenario": "low_traffic",
    "anomaly_severity": {
      "latency_z_score": 0.0,
      "availability_z_score": 0.0
    }
  }
}
```

## Identifying Root Causes

### What the Ground Truth Provides

1. **Root cause identification**: Exact node (`root_cause.node`) and fault type (`root_cause.fault_type`)
2. **Impact chain**: Complete propagation path from root cause to API gateway
3. **Temporal markers**: Precise fault injection start time (`fault_start`)
4. **Graph distance**: Number of hops from fault to observed symptom
5. **Baseline comparison**: Normal metrics enable z-score calculation

### Fault Propagation Model

**Direct Effects** (at injection point):
- Latency effects added to all quantiles (p50, p90, p95, p99, avg)
- Availability effects multiply baseline availability

**Propagation Through Graph**:
- Direction: Forward through graph from fault node toward API gateway (layer 0)
- **Distance decay**: Effects decay by factor `0.7^distance`
- **Latency propagation**: Additive — `ancestor_latency += fault_latency_delta × decay`
- **Availability propagation**: Multiplicative — `ancestor_availability *= (fault_availability_ratio)^decay`
- **Max propagation distance**: 10 hops

### RCA Methodology

To identify root causes from the data:

1. **Compare to baseline**: Calculate z-scores by comparing issue metrics to `normal/metrics.csv`
2. **Identify anomalous nodes**: Find nodes with significant latency/availability deviations
3. **Trace through graph**: Use `graph.csv` to understand dependencies
4. **Find the source**: Look for the **earliest** (in time) and **deepest** (in graph distance) anomaly
5. **Validate**: Check `target.json` ground truth to evaluate your method

### RCA Challenges in This Dataset

- **Distance decay**: Effects weaken with distance, making remote root causes harder to detect
- **Similar symptoms**: Multiple fault types can cause similar latency patterns
- **Availability-only faults**: Some faults affect availability more than latency
- **Traffic dependency**: Fault impact varies across traffic scenarios
- **Gradual degradation**: Memory leaks and connection pool exhaustion have slow onset
- **Intermittent faults**: GC pauses and cold starts only affect some requests





## Complete Usage Example

```python
import pandas as pd
import networkx as nx
import json
from pathlib import Path

# Base path
base = Path('output/simulation_100_microservices')

# Load graph structure
graph_df = pd.read_csv(base / 'graph.csv', index_col=0)
graph = nx.from_pandas_adjacency(graph_df, create_using=nx.DiGraph)

# Load node metadata
metadata = pd.read_csv(base / 'node_metadata.csv')
node_types = dict(zip(metadata['node_id'], metadata['type']))

# Load normal baseline for comparison
normal = pd.read_csv(
    base / 'low_traffic/normal/metrics.csv',
    index_col=0,
    parse_dates=True
)

# Load an issue
issue_path = base / 'low_traffic/train/issue_000'
issue_metrics = pd.read_csv(issue_path / 'metrics.csv', index_col=0, parse_dates=True)

with open(issue_path / 'target.json') as f:
    ground_truth = json.load(f)

# Extract ground truth information
print(f"Root cause node: {ground_truth['root_cause']['node']}")
print(f"Fault type: {ground_truth['root_cause']['fault_type']}")
print(f"Propagation path: {ground_truth['metadata']['propagation_path']}")
print(f"Graph distance: {ground_truth['metadata']['graph_distance']}")

# Convert columns to multi-index for easier analysis
issue_metrics.columns = pd.MultiIndex.from_tuples(
    [tuple(c.split('|')) for c in issue_metrics.columns],
    names=['node', 'metric', 'aggregation']
)

# Get latency p99 for root cause node
root_cause_id = ground_truth['root_cause']['node_id']
root_cause_name = f'node_{root_cause_id:03d}'
latency_p99 = issue_metrics[(root_cause_name, 'latency', 'p99')]

print(f"\nRoot cause latency p99 during fault:")
print(latency_p99.describe())
```




## Research Applications

This dataset enables:

1. **Algorithm benchmarking**: Evaluate RCA methods against known ground truth
2. **Sensitivity analysis**: Test across fault types, severities, and traffic levels
3. **Graph learning**: Learn or validate microservice dependency structures
4. **Metric selection**: Determine which metrics are most diagnostic
5. **False positive analysis**: Understand why algorithms might misidentify causes
6. **Propagation modeling**: Validate theoretical models of fault propagation
7. **Anomaly detection**: Identify when issues occur from metric time series
8. **Change point detection**: Find fault injection times automatically

## Running Experiments

### What One CLI Run Produces

Each run of `python -m src.cli` generates a complete dataset with **many** issues, not just one:

```bash
python -m src.cli --fault-nodes 18 --issues-per-node 10 --scenarios low_traffic high_traffic temporal_traffic
```

| Component | Count | Description |
|-----------|-------|-------------|
| Graph | 1 | Shared across all scenarios |
| Traffic scenarios | 3 | low_traffic, high_traffic, temporal_traffic |
| Fault nodes | 18 | Nodes selected for fault injection |
| Issues per fault node | 10 | Different fault types/times per node |
| **Total issues per scenario** | **180** | 18 × 10 |
| Train/test split | 90/90 | 50% split by fault node |
| **Grand total issues** | **540** | 180 × 3 scenarios |

Each **issue folder** (`issue_000/`, `issue_001/`, etc.) contains one fault with one root cause. The dataset as a whole provides 540 independent RCA problems (with default settings).

### Experiment Option 1: Benchmark on Default Dataset

```python
from pathlib import Path
import json

base = Path('output/simulation_100_microservices')

results = []
for scenario in ['low_traffic', 'high_traffic', 'temporal_traffic']:
    for split in ['train', 'test']:
        issue_dir = base / scenario / split
        for issue_path in sorted(issue_dir.glob('issue_*')):
            # Load ground truth
            with open(issue_path / 'target.json') as f:
                ground_truth = json.load(f)

            # Run your RCA algorithm
            predicted_root_cause = your_rca_algorithm(issue_path / 'metrics.csv')

            # Evaluate
            actual = ground_truth['root_cause']['node_id']
            correct = (predicted_root_cause == actual)
            results.append({
                'scenario': scenario,
                'split': split,
                'issue': issue_path.name,
                'correct': correct,
                'fault_type': ground_truth['root_cause']['fault_type'],
            })

# Calculate accuracy
accuracy = sum(r['correct'] for r in results) / len(results)
print(f"Overall accuracy: {accuracy:.2%}")
```

### Experiment Option 2: Multiple Seeds for Statistical Significance

```bash
# Generate datasets with different random graphs and fault schedules
python -m src.cli -o ./output/dataset_seed_1 --seed 1
python -m src.cli -o ./output/dataset_seed_2 --seed 2
python -m src.cli -o ./output/dataset_seed_3 --seed 3
```

### Experiment Option 3: Parameter Sensitivity Analysis

```bash
# Vary graph size
python -m src.cli -o ./output/small --nodes 50 --fault-nodes 9
python -m src.cli -o ./output/large --nodes 150 --fault-nodes 27

# More issues for larger test set
python -m src.cli -o ./output/more_issues --issues-per-node 20

# Single traffic scenario for focused analysis
python -m src.cli -o ./output/high_only --scenarios high_traffic
```

### Experiment Option 4: Programmatic Experiment Loop

```python
from src.dataset_builder import build_dataset

# Generate datasets with different configurations
experiments = []
for seed in [42, 123, 456]:
    for n_nodes in [50, 100, 150]:
        output_dir = f"./experiments/nodes_{n_nodes}_seed_{seed}"
        build_dataset(
            output_dir=output_dir,
            n_nodes=n_nodes,
            seed=seed,
            n_fault_nodes=n_nodes // 5,  # Scale fault nodes with graph size
        )
        experiments.append({'nodes': n_nodes, 'seed': seed, 'path': output_dir})

# Run your algorithm on each dataset and compare results
```

### Typical Experiment Workflow

1. **Generate** dataset with a fixed seed for reproducibility
2. **Train** your RCA model on `train/` issues (ground truth available)
3. **Evaluate** on `test/` issues (held-out fault nodes)
4. **Report metrics**: accuracy, top-k accuracy, mean reciprocal rank, etc.

The train/test split is done **by fault node**, meaning test issues come from nodes your model never saw during training. This tests generalization to unseen failure sources.

### Evaluation Metrics

Common metrics for RCA evaluation:

```python
def evaluate_rca(predictions, ground_truth):
    """
    predictions: list of predicted node IDs (or ranked lists)
    ground_truth: list of actual root cause node IDs
    """
    # Top-1 Accuracy
    top1_acc = sum(p == g for p, g in zip(predictions, ground_truth)) / len(ground_truth)

    # Top-K Accuracy (if predictions are ranked lists)
    def top_k_acc(preds, truth, k):
        return sum(t in p[:k] for p, t in zip(preds, truth)) / len(truth)

    # Mean Reciprocal Rank
    def mrr(preds, truth):
        ranks = []
        for p, t in zip(preds, truth):
            if t in p:
                ranks.append(1 / (p.index(t) + 1))
            else:
                ranks.append(0)
        return sum(ranks) / len(ranks)

    return {
        'top1_accuracy': top1_acc,
        'top5_accuracy': top_k_acc(predictions, ground_truth, 5),
        'mrr': mrr(predictions, ground_truth),
    }
```

## License

MIT License
