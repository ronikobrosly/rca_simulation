"""
Command-line interface for dataset generation.
"""

import argparse
import sys
from pathlib import Path

from .dataset_builder import DatasetBuilder, DatasetConfig


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate microservice RCA simulation dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "-o", "--output",
        type=str,
        default="./output/simulation_100_microservices",
        help="Output directory for the dataset",
    )

    parser.add_argument(
        "-n", "--nodes",
        type=int,
        default=100,
        help="Number of nodes in the graph",
    )

    parser.add_argument(
        "-l", "--layers",
        type=int,
        default=5,
        help="Number of layers in the graph",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )

    parser.add_argument(
        "--fault-nodes",
        type=int,
        default=18,
        help="Number of nodes to inject faults into",
    )

    parser.add_argument(
        "--issues-per-node",
        type=int,
        default=10,
        help="Number of issues per fault node",
    )

    parser.add_argument(
        "--normal-days",
        type=int,
        default=14,
        help="Duration of normal period in days",
    )

    parser.add_argument(
        "--scenarios",
        type=str,
        nargs="+",
        default=["low_traffic", "high_traffic", "temporal_traffic"],
        help="Traffic scenarios to generate",
    )

    parser.add_argument(
        "--compress",
        action="store_true",
        help="Compress output files with gzip",
    )

    return parser.parse_args()


def main() -> int:
    """Main entry point."""
    args = parse_args()

    config = DatasetConfig(
        output_dir=args.output,
        n_nodes=args.nodes,
        n_layers=args.layers,
        seed=args.seed,
        n_fault_nodes=args.fault_nodes,
        issues_per_node=args.issues_per_node,
        normal_period_days=args.normal_days,
        traffic_scenarios=args.scenarios,
        compression="gzip" if args.compress else None,
    )

    try:
        builder = DatasetBuilder(config)
        output_path = builder.build()
        print(f"\nDataset saved to: {output_path}")
        return 0
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
