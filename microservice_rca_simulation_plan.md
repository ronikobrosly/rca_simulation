# 100-Microservice Root Cause Analysis Simulation

## Overview

This document outlines a detailed plan for creating a large-scale simulation dataset for evaluating Root Cause Analysis (RCA) methods in microservice architectures. The design is inspired by the PetShop dataset (Hardt et al., 2024) but scaled to 100 microservices with expanded fault types and more comprehensive metrics.

### Reference: PetShop Dataset Summary

The PetShop paper presents a benchmark dataset with:
- **41 components** (databases, load balancers, queues, storage, containerized services)
- **68 injected issues** across 5 fault injection nodes
- **Metrics**: latency (average + quantiles), availability, request counts in 5-minute intervals
- **Issue types**: request overload, memory leaks, CPU hogs, misconfigurations, artificial delays
- **Traffic patterns**: low, high, and temporal (time-varying)

Our simulation scales this up significantly while maintaining methodological rigor for causal RCA evaluation.

---

## Phase 1: Graph Topology Design

### 1.1 Topology Architecture

We use a **layered hierarchical topology** with realistic microservice patterns:

| Layer | Name | Node Count | Description |
|-------|------|------------|-------------|
| 0 | Frontend | 2-3 | API gateways, load balancers |
| 1 | BFF | 5-8 | Backend-for-frontend services |
| 2 | Core | 15-25 | Business logic services |
| 3 | Domain | 30-40 | Domain-specific microservices |
| 4 | Data/Infra | 25-30 | Databases, caches, queues, storage |

### 1.2 Graph Generation Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Total nodes | 100 | Target scale for simulation |
| Max depth | 5-7 layers | Typical microservice depth |
| Average out-degree | 2-4 | Each service calls 2-4 downstream services |
| Maximum out-degree | 8-10 | Avoid unrealistic fan-out |
| Target node(s) | Layer 0 services | Where SLO violations are measured |

### 1.3 Node Types

| Type | Count | Description |
|------|-------|-------------|
| API Gateway | 2 | Entry points, load balancing |
| Web Service | 35 | Containerized application logic (ECS/K8s) |
| Lambda/Serverless | 15 | Event-driven processing |
| Database (SQL) | 10 | Relational stores (PostgreSQL, MySQL) |
| Database (NoSQL) | 8 | Document/key-value stores (DynamoDB, MongoDB) |
| Cache | 8 | Redis/Memcached equivalents |
| Message Queue | 7 | Async communication (SQS, Kafka) |
| Object Storage | 5 | File/blob storage (S3) |
| Search Service | 3 | Elasticsearch equivalents |
| ML Inference | 4 | Model serving endpoints |
| External API | 3 | Third-party dependencies |

### 1.4 Graph Generation Algorithm

```python
import networkx as nx
import numpy as np
from typing import Dict, List, Tuple

def generate_service_graph(
    n_nodes: int = 100,
    n_layers: int = 6,
    min_out_degree: int = 1,
    max_out_degree: int = 8,
    cross_layer_prob: float = 0.1,
    seed: int = 42
) -> Tuple[nx.DiGraph, Dict]:
    """
    Generate a realistic microservice dependency graph.
    
    Returns:
        graph: Directed acyclic graph representing service dependencies
        node_metadata: Dictionary mapping node IDs to their properties
    """
    np.random.seed(seed)
    
    # 1. Assign nodes to layers (more nodes in middle layers)
    layer_distribution = [0.03, 0.07, 0.20, 0.35, 0.35]  # Approximate distribution
    layer_assignments = assign_nodes_to_layers(n_nodes, layer_distribution)
    
    # 2. Assign node types based on layer
    node_types = assign_node_types(layer_assignments)
    
    # 3. Create edges (nodes connect to nodes in deeper layers)
    edges = []
    for node_id, layer in enumerate(layer_assignments):
        if layer < n_layers - 1:  # Not a leaf layer
            # Find candidate targets in deeper layers
            candidates = [i for i, l in enumerate(layer_assignments) if l > layer]
            
            # Prefer next layer, but allow skip connections
            out_degree = np.random.randint(min_out_degree, max_out_degree + 1)
            targets = select_targets(candidates, layer_assignments, out_degree, cross_layer_prob)
            
            for target in targets:
                edges.append((node_id, target))
    
    # 4. Build graph
    graph = nx.DiGraph()
    graph.add_nodes_from(range(n_nodes))
    graph.add_edges_from(edges)
    
    # 5. Ensure connectivity (all nodes reachable from layer 0)
    graph = ensure_connectivity(graph, layer_assignments)
    
    # 6. Verify DAG property
    assert nx.is_directed_acyclic_graph(graph), "Graph must be a DAG"
    
    # 7. Build metadata
    node_metadata = {
        i: {
            "layer": layer_assignments[i],
            "type": node_types[i],
            "name": generate_node_name(node_types[i], i)
        }
        for i in range(n_nodes)
    }
    
    return graph, node_metadata
```

### 1.5 Graph Validation Criteria

- [ ] Graph is a valid DAG (no cycles)
- [ ] All nodes reachable from at least one target node (Layer 0)
- [ ] Degree distribution follows power-law-like pattern
- [ ] Layer structure is maintained (edges flow from lower to higher layers)
- [ ] No isolated nodes

---

## Phase 2: Baseline Metric Generation (Normal Operation)

### 2.1 Metrics per Node

| Metric | Aggregations | Description | Unit |
|--------|--------------|-------------|------|
| Latency | p50, p90, p95, p99, avg | Response time distributions | milliseconds |
| Availability | avg | 1 - (errors/requests) | ratio [0, 1] |
| Request Count | sum | Total requests in window | count |
| Error Count | sum | Failed requests | count |
| CPU Utilization | avg, max | For compute nodes | ratio [0, 1] |
| Memory Utilization | avg, max | For compute nodes | ratio [0, 1] |

### 2.2 Baseline Parameters by Node Type

| Node Type | Base Latency (ms) | Base Availability | Latency Variance |
|-----------|-------------------|-------------------|------------------|
| API Gateway | 5-15 | 0.9999 | Low |
| Web Service | 20-100 | 0.999 | Medium |
| Lambda | 50-200 | 0.9995 | Medium-High |
| Database (SQL) | 5-50 | 0.9999 | Low |
| Database (NoSQL) | 2-20 | 0.9999 | Low |
| Cache | 1-5 | 0.99999 | Very Low |
| Message Queue | 10-50 | 0.9999 | Low |
| Object Storage | 50-200 | 0.99999 | Medium |
| Search Service | 20-100 | 0.999 | Medium |
| ML Inference | 100-500 | 0.995 | High |
| External API | 100-1000 | 0.99 | Very High |

### 2.3 Causal Metric Generation Model

Each node's metrics follow a structural causal model (SCM) respecting the graph structure:

```python
def generate_baseline_metrics(
    graph: nx.DiGraph,
    node_metadata: Dict,
    n_timesteps: int,
    time_resolution_minutes: int = 5
) -> pd.DataFrame:
    """
    Generate baseline metrics following the causal structure of the graph.
    
    For each node i with parents P_i in the graph:
    
    latency_i(t) = base_latency_i 
                   + Σ_{j ∈ parents(i)} (propagation_factor * latency_j(t))
                   + temporal_pattern(t)
                   + noise_i(t)
    
    availability_i(t) = base_avail_i 
                        * Π_{j ∈ parents(i)} (availability_j(t) ^ dependency_weight)
                        * (1 + noise_i(t))
    """
    # Process nodes in topological order (leaves first, then their parents)
    topo_order = list(reversed(list(nx.topological_sort(graph))))
    
    metrics = {}
    for node_id in topo_order:
        node_type = node_metadata[node_id]["type"]
        parents = list(graph.successors(node_id))  # In our convention, edges go caller -> callee
        
        # Generate base metrics
        base_latency = get_base_latency(node_type)
        base_availability = get_base_availability(node_type)
        
        # Add parent contributions
        if parents:
            parent_latency_contrib = sum(
                metrics[p]["latency"] * get_propagation_factor(node_type)
                for p in parents
            ) / len(parents)
            
            parent_avail_contrib = np.prod([
                metrics[p]["availability"] ** get_dependency_weight(node_type)
                for p in parents
            ])
        else:
            parent_latency_contrib = 0
            parent_avail_contrib = 1.0
        
        # Generate time series with noise and patterns
        latency = generate_latency_series(
            base_latency, parent_latency_contrib, n_timesteps, node_type
        )
        availability = generate_availability_series(
            base_availability, parent_avail_contrib, n_timesteps, node_type
        )
        
        metrics[node_id] = {
            "latency": latency,
            "availability": availability,
            "requests": generate_request_series(n_timesteps, node_type)
        }
    
    return format_as_dataframe(metrics, node_metadata)
```

### 2.4 Temporal Patterns

Incorporate realistic temporal patterns in the baseline:

```python
def temporal_pattern(t: int, pattern_type: str = "diurnal") -> float:
    """
    Generate temporal patterns for traffic and metrics.
    
    Patterns:
    - diurnal: 24-hour cycle with peak at midday
    - weekly: 7-day cycle with lower weekends
    - autocorrelated: AR(1) process for short-term correlations
    """
    if pattern_type == "diurnal":
        hour = (t * 5 / 60) % 24  # Convert 5-min intervals to hours
        return 0.5 + 0.5 * np.sin(2 * np.pi * (hour - 6) / 24)
    
    elif pattern_type == "weekly":
        day = (t * 5 / 60 / 24) % 7
        weekend_factor = 0.6 if day >= 5 else 1.0
        return weekend_factor
    
    elif pattern_type == "combined":
        return temporal_pattern(t, "diurnal") * temporal_pattern(t, "weekly")
```

### 2.5 Time Resolution and Duration

| Parameter | Value | Notes |
|-----------|-------|-------|
| Time window | 5 minutes | Matches PetShop for comparability |
| Normal period duration | 14 days | 4,032 samples |
| Issue period duration | 1-4 hours | 12-48 samples per issue |
| Total normal samples | ~4,000 | Per traffic scenario |

---

## Phase 3: Fault Injection Framework

### 3.1 Fault Types

| Fault Type | Latency Effect | Availability Effect | Applicable Node Types | Parameters |
|------------|----------------|---------------------|----------------------|------------|
| CPU Hog | +50-500ms | -0-5% | Web Service, Lambda | `cpu_load`, `duration_ms` |
| Memory Leak | Gradual +10-200ms | Gradual -5-20% | Web Service | `leak_rate`, `threshold` |
| Request Overload | +100-2000ms | -5-30% | Database, Queue, Web Service | `load_factor` |
| Misconfiguration | Variable | -10-50% | All | `error_rate` |
| Network Partition | +500-5000ms | -20-80% | All | `partition_prob`, `timeout` |
| Dependency Timeout | +timeout_value | -5-20% | Web Service | `timeout_ms` |
| Cold Start | +200-2000ms | 0% | Lambda | `cold_start_prob` |
| Cache Miss Storm | +50-500ms | 0% | Cache, Web Service | `miss_rate` |
| Connection Pool Exhaustion | +100-1000ms | -5-20% | Database clients | `pool_saturation` |
| Disk I/O Saturation | +100-1000ms | -2-10% | Database, Storage | `io_wait_factor` |
| GC Pause | +50-500ms spike | 0% | Web Service, Lambda | `gc_frequency`, `gc_duration` |
| Thread Starvation | +200-2000ms | -5-15% | Web Service | `thread_contention` |

### 3.2 Fault Injection Node Selection

Select **18 nodes** (18% of 100, similar ratio to PetShop's 5/41 ≈ 12%) for fault injection:

| Layer | Nodes Selected | Rationale |
|-------|----------------|-----------|
| Layer 1 (BFF) | 2 | High impact, close to user |
| Layer 2 (Core) | 5 | Critical business logic |
| Layer 3 (Domain) | 7 | Diverse domain services |
| Layer 4 (Data) | 4 | Infrastructure failures |

Selection criteria:
- Mix of high-connectivity (hub) and low-connectivity nodes
- Variety of node types
- Different graph depths
- Some nodes with multiple paths to target

### 3.3 Fault Effect Implementation

```python
@dataclass
class FaultConfig:
    fault_type: str
    node_id: int
    start_time: int
    duration: int
    parameters: Dict[str, float]

def apply_fault_effect(
    baseline_metrics: Dict,
    fault_config: FaultConfig,
    node_metadata: Dict
) -> Dict:
    """
    Apply fault effects to the metrics at the fault node.
    """
    node_type = node_metadata[fault_config.node_id]["type"]
    fault_type = fault_config.fault_type
    params = fault_config.parameters
    
    # Get fault effect calculator
    effect_calculator = FAULT_EFFECTS[fault_type]
    
    # Calculate latency and availability effects
    latency_effect = effect_calculator.latency_effect(params, node_type)
    availability_effect = effect_calculator.availability_effect(params, node_type)
    
    # Apply effects to time window
    affected_metrics = copy.deepcopy(baseline_metrics)
    start = fault_config.start_time
    end = start + fault_config.duration
    
    # Apply with gradual onset for some fault types
    if fault_type in ["memory_leak", "connection_pool_exhaustion"]:
        # Gradual onset
        for t in range(start, end):
            progress = (t - start) / (end - start)
            affected_metrics[fault_config.node_id]["latency"][t] += latency_effect * progress
            affected_metrics[fault_config.node_id]["availability"][t] *= (1 - availability_effect * progress)
    else:
        # Immediate onset
        affected_metrics[fault_config.node_id]["latency"][start:end] += latency_effect
        affected_metrics[fault_config.node_id]["availability"][start:end] *= (1 - availability_effect)
    
    return affected_metrics


class CPUHogEffect:
    """CPU hog fault effect calculator."""
    
    @staticmethod
    def latency_effect(params: Dict, node_type: str) -> float:
        cpu_load = params.get("cpu_load", 0.9)
        base_effect = params.get("duration_ms", 200)
        # Higher CPU load = more latency
        return base_effect * (cpu_load ** 2)
    
    @staticmethod
    def availability_effect(params: Dict, node_type: str) -> float:
        cpu_load = params.get("cpu_load", 0.9)
        # Very high CPU can cause timeouts
        if cpu_load > 0.95:
            return 0.05  # 5% availability drop
        return 0.01  # 1% availability drop


FAULT_EFFECTS = {
    "cpu_hog": CPUHogEffect(),
    "memory_leak": MemoryLeakEffect(),
    "request_overload": RequestOverloadEffect(),
    "misconfiguration": MisconfigurationEffect(),
    "network_partition": NetworkPartitionEffect(),
    # ... etc
}
```

### 3.4 Fault Propagation Model

```python
def propagate_fault_effects(
    graph: nx.DiGraph,
    fault_node: int,
    affected_metrics: Dict,
    node_metadata: Dict,
    propagation_config: Dict
) -> Dict:
    """
    Propagate fault effects through the graph toward root (target) nodes.
    
    The propagation follows the causal structure:
    - Latency effects are additive (with decay)
    - Availability effects are multiplicative (with decay)
    """
    decay_factor = propagation_config.get("decay_factor", 0.7)
    
    # Get all ancestors (nodes that call the fault node, directly or indirectly)
    ancestors = nx.ancestors(graph, fault_node)
    
    # Calculate shortest path distances
    distances = {}
    for ancestor in ancestors:
        try:
            distances[ancestor] = nx.shortest_path_length(graph, ancestor, fault_node)
        except nx.NetworkXNoPath:
            continue
    
    # Sort by distance (closest first)
    sorted_ancestors = sorted(distances.keys(), key=lambda x: distances[x])
    
    # Propagate effects
    for ancestor in sorted_ancestors:
        distance = distances[ancestor]
        decay = decay_factor ** distance
        
        # Get the effect at fault node during fault period
        fault_latency_delta = (
            affected_metrics[fault_node]["latency"] - 
            baseline_metrics[fault_node]["latency"]
        )
        fault_avail_delta = (
            affected_metrics[fault_node]["availability"] / 
            baseline_metrics[fault_node]["availability"]
        )
        
        # Apply decayed effect to ancestor
        # Latency: additive with decay
        propagated_latency = fault_latency_delta * decay * get_dependency_weight(ancestor, fault_node)
        affected_metrics[ancestor]["latency"] += propagated_latency
        
        # Availability: multiplicative with decay
        propagated_avail = fault_avail_delta ** (decay * get_dependency_weight(ancestor, fault_node))
        affected_metrics[ancestor]["availability"] *= propagated_avail
    
    return affected_metrics
```

### 3.5 Fault Injection Schedule

| Parameter | Value | Notes |
|-----------|-------|-------|
| Total issues | 180 | 10 issues × 18 fault nodes |
| Issues per fault node | 10 | Mix of fault types |
| Train/test split | 50/50 | Split by fault node (not random) |
| Repetitions per config | 2 | For variance estimation |
| Traffic scenarios | 3 | Low, high, temporal |
| Total dataset issues | 180 × 3 = 540 | Across all scenarios |

### 3.6 Issue Generation Matrix

| Fault Node | CPU Hog | Mem Leak | Overload | Misconfig | Other | Total |
|------------|---------|----------|----------|-----------|-------|-------|
| Node A (Web) | 2 | 2 | 1 | 2 | 3 | 10 |
| Node B (Lambda) | 2 | 0 | 1 | 2 | 5 | 10 |
| Node C (DB) | 0 | 0 | 4 | 2 | 4 | 10 |
| ... | ... | ... | ... | ... | ... | ... |

---

## Phase 4: Dataset Structure

### 4.1 Directory Structure

```
simulation_100_microservices/
├── README.md                           # Dataset documentation
├── graph.csv                           # Adjacency matrix (100×100)
├── node_metadata.csv                   # Node types, layers, properties
├── evaluation.py                       # RCA evaluation script
│
├── low_traffic/
│   ├── config.yaml                     # Traffic scenario parameters
│   ├── normal/
│   │   └── metrics.csv                 # ~4000 time points, all 100 nodes
│   ├── train/
│   │   ├── issue_000/
│   │   │   ├── metrics.csv             # ~50-100 time points during issue
│   │   │   └── target.json             # Ground truth root cause
│   │   ├── issue_001/
│   │   │   ├── metrics.csv
│   │   │   └── target.json
│   │   └── ...                         # ~90 issues (half of 180)
│   └── test/
│       ├── issue_000/
│       │   ├── metrics.csv
│       │   └── target.json
│       └── ...                         # ~90 issues
│
├── high_traffic/
│   ├── config.yaml
│   ├── normal/
│   │   └── metrics.csv
│   ├── train/
│   │   └── ...
│   └── test/
│       └── ...
│
└── temporal_traffic/
    ├── config.yaml
    ├── normal/
    │   └── metrics.csv
    ├── train/
    │   └── ...
    └── test/
        └── ...
```

### 4.2 File Formats

#### graph.csv (Adjacency Matrix)

```csv
,node_000,node_001,node_002,...,node_099
node_000,0,1,0,1,...,0
node_001,0,0,1,0,...,0
node_002,0,0,0,1,...,1
...
node_099,0,0,0,0,...,0
```

**Interpretation**: `graph[i][j] = 1` means node_i calls node_j (edge from i to j).

#### node_metadata.csv

```csv
node_id,name,type,layer,base_latency_ms,base_availability
node_000,api_gateway_0,api_gateway,0,10,0.9999
node_001,api_gateway_1,api_gateway,0,12,0.9999
node_002,user_bff,web_service,1,45,0.999
node_003,product_bff,web_service,1,50,0.999
...
node_099,cache_redis_7,cache,4,2,0.99999
```

#### metrics.csv (Multi-Index Columns)

```csv
timestamp,node_000|latency|p50,node_000|latency|p90,node_000|latency|p99,node_000|latency|avg,node_000|availability|avg,node_000|requests|sum,...
2024-01-01T00:00:00Z,8.5,12.3,18.7,9.2,0.9998,1523,...
2024-01-01T00:05:00Z,9.1,13.1,19.2,10.1,0.9999,1487,...
2024-01-01T00:10:00Z,8.8,12.8,18.9,9.5,0.9998,1502,...
...
```

**Loading with Pandas**:
```python
import pandas as pd

df = pd.read_csv('metrics.csv', header=[0], index_col=0, parse_dates=True)
# Or with multi-level columns:
df.columns = pd.MultiIndex.from_tuples([
    tuple(col.split('|')) for col in df.columns
])
```

#### target.json (Ground Truth)

```json
{
  "target": {
    "node": "api_gateway_0",
    "metric": "latency",
    "aggregation": "p99",
    "slo_threshold": 100,
    "observed_value": 287.5,
    "anomaly_timestamp": "2024-01-05T14:30:00Z"
  },
  "root_cause": {
    "node": "payment_service_3",
    "metric": "latency",
    "fault_type": "cpu_hog",
    "fault_start": "2024-01-05T14:25:00Z"
  },
  "metadata": {
    "fault_parameters": {
      "cpu_load": 0.95,
      "duration_ms": 450
    },
    "propagation_path": [
      "payment_service_3",
      "checkout_service_1", 
      "cart_bff",
      "api_gateway_0"
    ],
    "graph_distance": 3,
    "issue_id": "issue_042",
    "traffic_scenario": "high_traffic",
    "anomaly_severity": {
      "latency_z_score": 4.2,
      "availability_z_score": 2.1
    }
  }
}
```

### 4.3 Configuration Files

#### config.yaml (Traffic Scenario)

```yaml
scenario_name: "high_traffic"
description: "High traffic scenario with sustained load"

traffic:
  mean_requests_per_5min: 5000
  std_requests_per_5min: 500
  pattern: "constant"  # or "diurnal", "weekly", "bursty"
  
time:
  normal_period_start: "2024-01-01T00:00:00Z"
  normal_period_end: "2024-01-14T23:55:00Z"
  resolution_minutes: 5

issues:
  count: 180
  train_test_split: 0.5
  split_by: "fault_node"  # Ensures no data leakage
```

---

## Phase 5: Implementation

### 5.1 Technology Stack

| Component | Tool | Version |
|-----------|------|---------|
| Language | Python | 3.10+ |
| Graph library | NetworkX | 3.0+ |
| Data handling | Pandas | 2.0+ |
| Numerical computing | NumPy | 1.24+ |
| Statistical distributions | SciPy | 1.10+ |
| Visualization | Matplotlib, Plotly | Latest |
| Configuration | PyYAML | 6.0+ |
| Testing | pytest | 7.0+ |
| Reproducibility | Random seeds, config versioning | - |

### 5.2 Project Structure

```
microservice_rca_simulation/
├── README.md
├── requirements.txt
├── setup.py
│
├── src/
│   ├── __init__.py
│   ├── graph_generator.py          # Phase 1: Topology creation
│   ├── node_types.py               # Node type definitions and properties
│   ├── metric_generator.py         # Phase 2: Baseline metric simulation
│   ├── temporal_patterns.py        # Time series patterns
│   ├── fault_types.py              # Fault type definitions
│   ├── fault_injector.py           # Phase 3: Fault injection logic
│   ├── propagation_model.py        # Effect propagation through graph
│   ├── dataset_builder.py          # Phase 4: Orchestrates dataset creation
│   ├── evaluation.py               # RCA method evaluation
│   └── utils/
│       ├── io.py                   # File I/O utilities
│       ├── validation.py           # Data validation
│       └── visualization.py        # Plotting utilities
│
├── config/
│   ├── default_config.yaml         # Default parameters
│   ├── graph_config.yaml           # Graph generation parameters
│   ├── fault_configs.yaml          # Fault type definitions
│   └── traffic_scenarios/
│       ├── low_traffic.yaml
│       ├── high_traffic.yaml
│       └── temporal_traffic.yaml
│
├── tests/
│   ├── test_graph_generator.py
│   ├── test_metric_generator.py
│   ├── test_fault_injector.py
│   └── test_propagation.py
│
├── notebooks/
│   ├── 01_graph_exploration.ipynb
│   ├── 02_metric_visualization.ipynb
│   └── 03_rca_evaluation.ipynb
│
└── output/                         # Generated dataset (gitignored)
    └── simulation_100_microservices/
```

### 5.3 Main Configuration File

```yaml
# config/default_config.yaml

# Random seed for reproducibility
seed: 42

# Graph configuration
graph:
  n_nodes: 100
  n_layers: 6
  layer_distribution: [0.03, 0.07, 0.20, 0.35, 0.35]
  min_out_degree: 1
  max_out_degree: 8
  cross_layer_probability: 0.1
  target_nodes: ["node_000", "node_001"]  # API gateways

# Node type distribution
node_types:
  api_gateway: 2
  web_service: 35
  lambda_function: 15
  database_sql: 10
  database_nosql: 8
  cache: 8
  message_queue: 7
  object_storage: 5
  search_service: 3
  ml_inference: 4
  external_api: 3

# Metric configuration
metrics:
  time_resolution_minutes: 5
  normal_period_days: 14
  issue_duration_range: [12, 48]  # 1-4 hours in 5-min intervals
  
  latency:
    quantiles: [0.50, 0.90, 0.95, 0.99]
    include_average: true
    noise_std_fraction: 0.05
  
  availability:
    noise_std_fraction: 0.001
  
  requests:
    include_error_count: true

# Baseline generation
baseline:
  propagation_factor: 0.3  # How much parent latency affects child
  dependency_weight: 0.1   # Availability dependency strength
  temporal_patterns:
    - diurnal
    - weekly
  autocorrelation: 0.7

# Fault injection
faults:
  n_fault_nodes: 18
  issues_per_node: 10
  train_test_split: 0.5
  split_method: "by_fault_node"
  
  # Fault type distribution per node
  fault_distribution:
    cpu_hog: 0.15
    memory_leak: 0.10
    request_overload: 0.15
    misconfiguration: 0.15
    network_partition: 0.10
    dependency_timeout: 0.10
    cold_start: 0.05
    cache_miss_storm: 0.05
    connection_pool_exhaustion: 0.05
    disk_io_saturation: 0.05
    gc_pause: 0.03
    thread_starvation: 0.02

# Propagation model
propagation:
  decay_factor: 0.7
  latency_mode: "additive"
  availability_mode: "multiplicative"
  
# Traffic scenarios
traffic_scenarios:
  low_traffic:
    mean_rps: 500
    std_rps: 50
    pattern: "constant"
    
  high_traffic:
    mean_rps: 5000
    std_rps: 500
    pattern: "constant"
    
  temporal_traffic:
    base_rps: 2000
    pattern: "diurnal"
    peak_multiplier: 2.5
    trough_multiplier: 0.3

# Output configuration
output:
  base_dir: "./output/simulation_100_microservices"
  format: "csv"
  compression: null  # or "gzip"
```

### 5.4 Core Implementation Modules

#### graph_generator.py (skeleton)

```python
"""
Graph generation module for microservice topology.
"""

import networkx as nx
import numpy as np
from typing import Dict, List, Tuple, Optional
import yaml

class MicroserviceGraphGenerator:
    """Generates realistic microservice dependency graphs."""
    
    def __init__(self, config_path: str = "config/default_config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.seed = self.config.get("seed", 42)
        np.random.seed(self.seed)
    
    def generate(self) -> Tuple[nx.DiGraph, Dict]:
        """Generate the service graph and node metadata."""
        # Implementation follows Phase 1 algorithm
        pass
    
    def _assign_layers(self, n_nodes: int) -> List[int]:
        """Assign nodes to layers based on distribution."""
        pass
    
    def _assign_node_types(self, layer_assignments: List[int]) -> List[str]:
        """Assign node types based on layer and type distribution."""
        pass
    
    def _create_edges(self, layer_assignments: List[int]) -> List[Tuple[int, int]]:
        """Create edges respecting layer structure."""
        pass
    
    def _ensure_connectivity(self, graph: nx.DiGraph) -> nx.DiGraph:
        """Ensure all nodes are reachable from target nodes."""
        pass
    
    def validate(self, graph: nx.DiGraph) -> bool:
        """Validate graph properties."""
        assert nx.is_directed_acyclic_graph(graph)
        # Additional validations
        return True
    
    def save(self, graph: nx.DiGraph, node_metadata: Dict, output_dir: str):
        """Save graph and metadata to files."""
        pass
```

#### metric_generator.py (skeleton)

```python
"""
Baseline metric generation following causal structure.
"""

import pandas as pd
import numpy as np
from typing import Dict
import networkx as nx

class BaselineMetricGenerator:
    """Generates baseline metrics respecting graph causality."""
    
    def __init__(self, graph: nx.DiGraph, node_metadata: Dict, config: Dict):
        self.graph = graph
        self.node_metadata = node_metadata
        self.config = config
    
    def generate(self, n_timesteps: int, traffic_scenario: str) -> pd.DataFrame:
        """Generate baseline metrics for all nodes."""
        # Process in reverse topological order
        # Apply causal dependencies
        # Add temporal patterns and noise
        pass
    
    def _generate_latency_series(self, node_id: int, parent_contributions: np.ndarray) -> Dict[str, np.ndarray]:
        """Generate latency time series with quantiles."""
        pass
    
    def _generate_availability_series(self, node_id: int, parent_contributions: np.ndarray) -> np.ndarray:
        """Generate availability time series."""
        pass
    
    def _apply_temporal_pattern(self, series: np.ndarray, patterns: List[str]) -> np.ndarray:
        """Apply temporal patterns (diurnal, weekly, etc.)."""
        pass
```

#### fault_injector.py (skeleton)

```python
"""
Fault injection and propagation module.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import networkx as nx

@dataclass
class FaultConfig:
    fault_type: str
    node_id: int
    start_timestep: int
    duration_timesteps: int
    parameters: Dict[str, float]
    severity: str  # "mild", "moderate", "severe"

class FaultInjector:
    """Handles fault injection and effect propagation."""
    
    def __init__(self, graph: nx.DiGraph, node_metadata: Dict, config: Dict):
        self.graph = graph
        self.node_metadata = node_metadata
        self.config = config
        self.fault_effects = self._load_fault_effects()
    
    def inject_fault(self, baseline_metrics: pd.DataFrame, fault_config: FaultConfig) -> pd.DataFrame:
        """Inject a fault and propagate its effects."""
        # 1. Apply direct effect at fault node
        # 2. Propagate to ancestors
        # 3. Return modified metrics
        pass
    
    def _apply_direct_effect(self, metrics: pd.DataFrame, fault_config: FaultConfig) -> pd.DataFrame:
        """Apply fault effect at the injection node."""
        pass
    
    def _propagate_effects(self, metrics: pd.DataFrame, fault_node: int, fault_timesteps: range) -> pd.DataFrame:
        """Propagate effects through the graph to ancestors."""
        pass
    
    def generate_fault_schedule(self, n_faults: int, fault_nodes: List[int]) -> List[FaultConfig]:
        """Generate a schedule of faults to inject."""
        pass
```

#### dataset_builder.py (skeleton)

```python
"""
Main orchestration module for dataset generation.
"""

import os
from pathlib import Path
from typing import Dict, Optional
import yaml
import json

from .graph_generator import MicroserviceGraphGenerator
from .metric_generator import BaselineMetricGenerator
from .fault_injector import FaultInjector

class DatasetBuilder:
    """Orchestrates the complete dataset generation process."""
    
    def __init__(self, config_path: str = "config/default_config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.output_dir = Path(self.config["output"]["base_dir"])
    
    def build(self):
        """Build the complete dataset."""
        # 1. Generate graph
        print("Generating service graph...")
        graph_gen = MicroserviceGraphGenerator(self.config)
        graph, node_metadata = graph_gen.generate()
        self._save_graph(graph, node_metadata)
        
        # 2. For each traffic scenario
        for scenario_name, scenario_config in self.config["traffic_scenarios"].items():
            print(f"Processing {scenario_name}...")
            scenario_dir = self.output_dir / scenario_name
            
            # 2a. Generate baseline metrics
            metric_gen = BaselineMetricGenerator(graph, node_metadata, self.config)
            baseline_metrics = metric_gen.generate(
                n_timesteps=self._calculate_timesteps(),
                traffic_scenario=scenario_name
            )
            self._save_normal_metrics(baseline_metrics, scenario_dir)
            
            # 2b. Generate issues
            fault_injector = FaultInjector(graph, node_metadata, self.config)
            fault_schedule = fault_injector.generate_fault_schedule(
                n_faults=self.config["faults"]["n_fault_nodes"] * self.config["faults"]["issues_per_node"],
                fault_nodes=self._select_fault_nodes(graph, node_metadata)
            )
            
            # 2c. Inject faults and save
            train_issues, test_issues = self._split_issues(fault_schedule)
            
            for split_name, issues in [("train", train_issues), ("test", test_issues)]:
                for i, fault_config in enumerate(issues):
                    issue_metrics = fault_injector.inject_fault(baseline_metrics.copy(), fault_config)
                    self._save_issue(
                        issue_metrics, 
                        fault_config, 
                        scenario_dir / split_name / f"issue_{i:03d}"
                    )
        
        print("Dataset generation complete!")
    
    def _save_graph(self, graph, node_metadata):
        """Save graph and metadata."""
        pass
    
    def _save_normal_metrics(self, metrics, scenario_dir):
        """Save normal period metrics."""
        pass
    
    def _save_issue(self, metrics, fault_config, issue_dir):
        """Save issue metrics and target.json."""
        pass
```

### 5.5 Usage Example

```python
# main.py
from src.dataset_builder import DatasetBuilder

def main():
    # Build dataset with default configuration
    builder = DatasetBuilder("config/default_config.yaml")
    builder.build()
    
    # Or customize configuration
    custom_config = {
        "seed": 123,
        "graph": {"n_nodes": 100},
        "faults": {"n_fault_nodes": 20}
    }
    builder = DatasetBuilder(custom_config)
    builder.build()

if __name__ == "__main__":
    main()
```

```bash
# Command line usage
python -m src.dataset_builder --config config/default_config.yaml --output ./output
```

---

## Phase 6: Validation and Quality Assurance

### 6.1 Graph Validation Checklist

| Check | Method | Threshold |
|-------|--------|-----------|
| DAG property | `nx.is_directed_acyclic_graph()` | Must pass |
| Connectivity | All nodes reachable from targets | 100% |
| Layer structure | Edges only go to deeper layers | 100% (with exceptions for cross-layer) |
| Degree distribution | Chi-square test against expected | p > 0.05 |
| No isolated nodes | `nx.isolates()` | 0 isolated nodes |

### 6.2 Metric Validation Checklist

| Check | Method | Threshold |
|-------|--------|-----------|
| No negative latencies | `(df < 0).sum() == 0` | Must pass |
| Availability in [0, 1] | Range check | Must pass |
| No NaN values | `df.isna().sum() == 0` | Must pass |
| Temporal autocorrelation | ACF analysis | > 0.5 at lag 1 |
| Causal consistency | Parent-child correlation | Significant positive |
| Distributional checks | Kolmogorov-Smirnov test | Match expected distributions |

### 6.3 Fault Injection Validation Checklist

| Check | Method | Threshold |
|-------|--------|-----------|
| Root cause shows strongest anomaly | Z-score comparison | Root cause rank 1 or 2 |
| Propagation visible | Ancestor anomaly detection | > 50% ancestors affected |
| SLO violation at target | Target metric exceeds threshold | Must occur |
| Temporal alignment | Effect follows injection time | Within 1-2 timesteps |
| Severity distribution | Histogram analysis | Mix of mild/moderate/severe |

### 6.4 Validation Script

```python
# src/utils/validation.py

def validate_dataset(dataset_dir: str) -> Dict[str, bool]:
    """Run all validation checks on generated dataset."""
    results = {}
    
    # Load data
    graph = load_graph(dataset_dir)
    node_metadata = load_metadata(dataset_dir)
    
    # Graph validations
    results["graph_is_dag"] = nx.is_directed_acyclic_graph(graph)
    results["graph_connected"] = check_connectivity(graph, node_metadata)
    results["graph_layer_structure"] = check_layer_structure(graph, node_metadata)
    
    # Metric validations (for each scenario)
    for scenario in ["low_traffic", "high_traffic", "temporal_traffic"]:
        metrics = load_metrics(dataset_dir, scenario, "normal")
        results[f"{scenario}_no_negative"] = (metrics["latency"] >= 0).all().all()
        results[f"{scenario}_avail_range"] = metrics["availability"].between(0, 1).all().all()
        results[f"{scenario}_no_nan"] = not metrics.isna().any().any()
    
    # Fault injection validations
    for scenario in ["low_traffic", "high_traffic", "temporal_traffic"]:
        for split in ["train", "test"]:
            issues = load_issues(dataset_dir, scenario, split)
            for issue in issues:
                results[f"{issue['id']}_root_cause_anomaly"] = check_root_cause_anomaly(issue)
                results[f"{issue['id']}_slo_violation"] = check_slo_violation(issue)
    
    return results
```

---

## Phase 7: Evaluation Framework

### 7.1 RCA Methods to Benchmark

Following the PetShop paper, evaluate these methods:

**Methods requiring causal graph:**
1. **Traversal** - Identifies root causes via anomaly-based graph traversal
2. **CIRCA** - Tests for causal conditional distribution changes
3. **Counterfactual Attribution** - Shapley value-based counterfactual contribution

**Methods not requiring causal graph:**
4. **Ranked Correlation** - Simple baseline using correlation with target
5. **ε-Diagnosis** - Energy distance-based two-sample test
6. **RCD** - Causal discovery with unknown interventions

### 7.2 Evaluation Metrics

| Metric | Description | Formula |
|--------|-------------|---------|
| Top-1 Recall | Correct root cause ranked first | `correct_at_1 / total_issues` |
| Top-3 Recall | Correct root cause in top 3 | `correct_in_top3 / total_issues` |
| Top-5 Recall | Correct root cause in top 5 | `correct_in_top5 / total_issues` |
| MRR | Mean Reciprocal Rank | `mean(1 / rank_of_correct)` |
| MAP@k | Mean Average Precision at k | Standard MAP formula |

### 7.3 Evaluation Script

```python
# src/evaluation.py

from typing import List, Dict, Callable
import pandas as pd
import networkx as nx

def evaluate_rca_method(
    method: Callable,
    graph: nx.DiGraph,
    issues_dir: str,
    split: str = "test"
) -> pd.DataFrame:
    """
    Evaluate an RCA method on the dataset.
    
    Args:
        method: Function that takes (graph, target_node, target_metric, 
                normal_metrics, abnormal_metrics) and returns ranked root causes
        graph: Service dependency graph
        issues_dir: Path to issues directory
        split: "train" or "test"
    
    Returns:
        DataFrame with evaluation metrics per issue
    """
    results = []
    
    for issue_dir in get_issue_dirs(issues_dir, split):
        target_info = load_target(issue_dir)
        normal_metrics = load_normal_metrics(issues_dir)
        abnormal_metrics = load_metrics(issue_dir)
        
        # Run RCA method
        ranked_causes = method(
            graph=graph,
            target_node=target_info["target"]["node"],
            target_metric=target_info["target"]["metric"],
            normal_metrics=normal_metrics,
            abnormal_metrics=abnormal_metrics
        )
        
        # Evaluate
        true_root_cause = target_info["root_cause"]["node"]
        rank = find_rank(ranked_causes, true_root_cause)
        
        results.append({
            "issue_id": issue_dir.name,
            "true_root_cause": true_root_cause,
            "predicted_rank": rank,
            "top_1_correct": rank == 1,
            "top_3_correct": rank <= 3,
            "top_5_correct": rank <= 5,
            "reciprocal_rank": 1 / rank if rank else 0
        })
    
    return pd.DataFrame(results)


def compute_summary_metrics(results: pd.DataFrame) -> Dict[str, float]:
    """Compute aggregate metrics from evaluation results."""
    return {
        "top_1_recall": results["top_1_correct"].mean(),
        "top_3_recall": results["top_3_correct"].mean(),
        "top_5_recall": results["top_5_correct"].mean(),
        "mrr": results["reciprocal_rank"].mean(),
        "n_issues": len(results)
    }
```

---

## Phase 8: Timeline and Milestones

### Estimated Timeline

| Phase | Duration | Milestone |
|-------|----------|-----------|
| Phase 1: Graph Design | 3 days | Graph generator complete, validated |
| Phase 2: Metric Generation | 4 days | Baseline metrics for all scenarios |
| Phase 3: Fault Injection | 5 days | All fault types implemented, propagation working |
| Phase 4: Dataset Structure | 2 days | File I/O complete, format validated |
| Phase 5: Integration | 3 days | End-to-end pipeline working |
| Phase 6: Validation | 3 days | All quality checks passing |
| Phase 7: Evaluation | 3 days | Benchmark results for baseline methods |
| Documentation | 2 days | README, API docs, notebooks |
| **Total** | **~25 days** | **Complete dataset ready** |

### Milestones

1. **Week 1**: Graph generation and baseline metrics
2. **Week 2**: Fault injection and propagation
3. **Week 3**: Dataset assembly and validation
4. **Week 4**: Evaluation framework and documentation

---

## Appendix A: Node Type Properties

```yaml
# Detailed node type configurations
node_type_properties:
  api_gateway:
    base_latency_ms: [5, 15]
    base_availability: 0.9999
    latency_noise_std: 0.03
    typical_layer: 0
    can_be_fault_node: false
    
  web_service:
    base_latency_ms: [20, 150]
    base_availability: 0.999
    latency_noise_std: 0.08
    typical_layer: [1, 2, 3]
    can_be_fault_node: true
    applicable_faults: [cpu_hog, memory_leak, misconfiguration, dependency_timeout, gc_pause, thread_starvation]
    
  lambda_function:
    base_latency_ms: [50, 300]
    base_availability: 0.9995
    latency_noise_std: 0.15
    typical_layer: [2, 3]
    can_be_fault_node: true
    applicable_faults: [cpu_hog, misconfiguration, cold_start, dependency_timeout]
    
  database_sql:
    base_latency_ms: [5, 50]
    base_availability: 0.9999
    latency_noise_std: 0.05
    typical_layer: 4
    can_be_fault_node: true
    applicable_faults: [request_overload, misconfiguration, connection_pool_exhaustion, disk_io_saturation]
    
  database_nosql:
    base_latency_ms: [2, 30]
    base_availability: 0.9999
    latency_noise_std: 0.04
    typical_layer: 4
    can_be_fault_node: true
    applicable_faults: [request_overload, misconfiguration]
    
  cache:
    base_latency_ms: [1, 5]
    base_availability: 0.99999
    latency_noise_std: 0.02
    typical_layer: 4
    can_be_fault_node: true
    applicable_faults: [cache_miss_storm, misconfiguration]
    
  message_queue:
    base_latency_ms: [10, 100]
    base_availability: 0.9999
    latency_noise_std: 0.10
    typical_layer: 4
    can_be_fault_node: true
    applicable_faults: [request_overload, misconfiguration]
    
  object_storage:
    base_latency_ms: [50, 300]
    base_availability: 0.99999
    latency_noise_std: 0.12
    typical_layer: 4
    can_be_fault_node: true
    applicable_faults: [misconfiguration, disk_io_saturation]
    
  search_service:
    base_latency_ms: [20, 150]
    base_availability: 0.999
    latency_noise_std: 0.10
    typical_layer: [3, 4]
    can_be_fault_node: true
    applicable_faults: [cpu_hog, request_overload, misconfiguration]
    
  ml_inference:
    base_latency_ms: [100, 1000]
    base_availability: 0.995
    latency_noise_std: 0.20
    typical_layer: [3, 4]
    can_be_fault_node: true
    applicable_faults: [cpu_hog, memory_leak, cold_start]
    
  external_api:
    base_latency_ms: [100, 2000]
    base_availability: 0.99
    latency_noise_std: 0.30
    typical_layer: 4
    can_be_fault_node: true
    applicable_faults: [network_partition, dependency_timeout]
```

---

## Appendix B: Fault Effect Formulas

### CPU Hog

```
latency_effect = base_effect * (cpu_load ^ 2)
availability_effect = 0.05 if cpu_load > 0.95 else 0.01

where:
  base_effect ∈ [100, 500] ms
  cpu_load ∈ [0.7, 0.99]
```

### Memory Leak

```
latency_effect(t) = base_effect * (1 - exp(-leak_rate * t))
availability_effect(t) = max_avail_drop * (1 - exp(-leak_rate * t))

where:
  base_effect ∈ [50, 300] ms
  leak_rate ∈ [0.01, 0.1] per timestep
  max_avail_drop ∈ [0.05, 0.30]
```

### Request Overload

```
latency_effect = base_latency * (load_factor ^ 2)
availability_effect = 1 - (1 / load_factor) if load_factor > 1

where:
  load_factor ∈ [1.5, 5.0]
```

### Network Partition

```
latency_effect = timeout_ms * partition_prob
availability_effect = partition_prob * timeout_impact

where:
  timeout_ms ∈ [1000, 10000]
  partition_prob ∈ [0.1, 0.8]
  timeout_impact ∈ [0.5, 1.0]
```

---

## Appendix C: References

1. Hardt, M., Orchard, W.R., Blöbaum, P., Kirschbaum, E., & Kasiviswanathan, S.P. (2024). The PetShop Dataset — Finding Causes of Performance Issues across Microservices. *Proceedings of Machine Learning Research*, 236, 1-21.

2. Ikram, A., Chakraborty, S., Mitra, S., Saini, S., Bagchi, S., & Kocaoglu, M. (2022). Root cause analysis of failures in microservices through causal discovery. *NeurIPS*.

3. Li, M., et al. (2022). CIRCA: Causal inference-based root cause analysis for online service systems with intervention recognition. *KDD*.

4. Budhathoki, K., Minorics, L., Bloebaum, P., & Janzing, D. (2022). Causal structure-based root cause analysis of outliers. *ICML*.

5. Gan, Y., et al. (2021). Sage: Practical and scalable ML-driven performance debugging in microservices. *ASPLOS*.

---

## Document History

| Version | Date | Author | Changes |
|---------|------|--------|---------|
| 1.0 | 2025-01-30 | Claude | Initial comprehensive plan |
