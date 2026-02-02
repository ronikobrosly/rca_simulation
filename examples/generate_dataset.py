#!/usr/bin/env python3
"""
Example script for generating a microservice RCA simulation dataset.

Usage:
    python examples/generate_dataset.py

This generates a 100-node microservice simulation with:
- 3 traffic scenarios (low, high, temporal)
- 18 fault injection nodes
- 10 issues per fault node
- Train/test split by fault node
"""

import sys
from pathlib import Path

# Add src to path if running directly
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataset_builder import DatasetBuilder, DatasetConfig


def main():
    # Configure the dataset
    config = DatasetConfig(
        output_dir="./output/simulation_100_microservices",
        seed=42,

        # Graph configuration
        n_nodes=100,
        n_layers=5,

        # Time configuration
        time_resolution_minutes=5,
        normal_period_days=14,
        issue_duration_range=(12, 48),  # 1-4 hours

        # Fault configuration
        n_fault_nodes=18,
        issues_per_node=10,
        train_test_split=0.5,

        # Traffic scenarios
        traffic_scenarios=["low_traffic", "high_traffic", "temporal_traffic"],

        # Output options
        compression=None,  # Set to "gzip" for compressed output
    )

    # Build the dataset
    builder = DatasetBuilder(config)
    output_path = builder.build()

    print(f"\nDataset generated at: {output_path}")


if __name__ == "__main__":
    main()
