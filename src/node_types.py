"""
Node type definitions and properties for microservice simulation.

Each node type has specific characteristics for:
- Baseline latency ranges
- Availability levels
- Noise characteristics
- Applicable fault types
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Dict
import numpy as np


@dataclass
class NodeTypeProperties:
    """Properties defining a node type's behavior."""
    name: str
    base_latency_range_ms: Tuple[float, float]
    base_availability: float
    latency_noise_std: float  # Fraction of base latency
    typical_layers: List[int]
    can_be_fault_node: bool
    applicable_faults: List[str] = field(default_factory=list)

    def sample_base_latency(self, rng: np.random.Generator) -> float:
        """Sample a base latency from the range."""
        low, high = self.base_latency_range_ms
        return rng.uniform(low, high)

    def get_latency_noise_std(self, base_latency: float) -> float:
        """Get standard deviation for latency noise."""
        return base_latency * self.latency_noise_std


# Node type configurations based on the plan
NODE_TYPE_CONFIGS: Dict[str, NodeTypeProperties] = {
    "api_gateway": NodeTypeProperties(
        name="api_gateway",
        base_latency_range_ms=(5, 15),
        base_availability=0.9999,
        latency_noise_std=0.03,
        typical_layers=[0],
        can_be_fault_node=False,
        applicable_faults=[]
    ),
    "web_service": NodeTypeProperties(
        name="web_service",
        base_latency_range_ms=(20, 150),
        base_availability=0.999,
        latency_noise_std=0.08,
        typical_layers=[1, 2, 3],
        can_be_fault_node=True,
        applicable_faults=[
            "cpu_hog", "memory_leak", "misconfiguration",
            "dependency_timeout", "gc_pause", "thread_starvation"
        ]
    ),
    "lambda_function": NodeTypeProperties(
        name="lambda_function",
        base_latency_range_ms=(50, 300),
        base_availability=0.9995,
        latency_noise_std=0.15,
        typical_layers=[2, 3],
        can_be_fault_node=True,
        applicable_faults=[
            "cpu_hog", "misconfiguration", "cold_start", "dependency_timeout"
        ]
    ),
    "database_sql": NodeTypeProperties(
        name="database_sql",
        base_latency_range_ms=(5, 50),
        base_availability=0.9999,
        latency_noise_std=0.05,
        typical_layers=[4],
        can_be_fault_node=True,
        applicable_faults=[
            "request_overload", "misconfiguration",
            "connection_pool_exhaustion", "disk_io_saturation"
        ]
    ),
    "database_nosql": NodeTypeProperties(
        name="database_nosql",
        base_latency_range_ms=(2, 30),
        base_availability=0.9999,
        latency_noise_std=0.04,
        typical_layers=[4],
        can_be_fault_node=True,
        applicable_faults=["request_overload", "misconfiguration"]
    ),
    "cache": NodeTypeProperties(
        name="cache",
        base_latency_range_ms=(1, 5),
        base_availability=0.99999,
        latency_noise_std=0.02,
        typical_layers=[4],
        can_be_fault_node=True,
        applicable_faults=["cache_miss_storm", "misconfiguration"]
    ),
    "message_queue": NodeTypeProperties(
        name="message_queue",
        base_latency_range_ms=(10, 100),
        base_availability=0.9999,
        latency_noise_std=0.10,
        typical_layers=[4],
        can_be_fault_node=True,
        applicable_faults=["request_overload", "misconfiguration"]
    ),
    "object_storage": NodeTypeProperties(
        name="object_storage",
        base_latency_range_ms=(50, 300),
        base_availability=0.99999,
        latency_noise_std=0.12,
        typical_layers=[4],
        can_be_fault_node=True,
        applicable_faults=["misconfiguration", "disk_io_saturation"]
    ),
    "search_service": NodeTypeProperties(
        name="search_service",
        base_latency_range_ms=(20, 150),
        base_availability=0.999,
        latency_noise_std=0.10,
        typical_layers=[3, 4],
        can_be_fault_node=True,
        applicable_faults=["cpu_hog", "request_overload", "misconfiguration"]
    ),
    "ml_inference": NodeTypeProperties(
        name="ml_inference",
        base_latency_range_ms=(100, 1000),
        base_availability=0.995,
        latency_noise_std=0.20,
        typical_layers=[3, 4],
        can_be_fault_node=True,
        applicable_faults=["cpu_hog", "memory_leak", "cold_start"]
    ),
    "external_api": NodeTypeProperties(
        name="external_api",
        base_latency_range_ms=(100, 2000),
        base_availability=0.99,
        latency_noise_std=0.30,
        typical_layers=[4],
        can_be_fault_node=True,
        applicable_faults=["network_partition", "dependency_timeout"]
    ),
}


# Default node type distribution (sums to 100)
DEFAULT_NODE_TYPE_DISTRIBUTION = {
    "api_gateway": 2,
    "web_service": 35,
    "lambda_function": 15,
    "database_sql": 10,
    "database_nosql": 8,
    "cache": 8,
    "message_queue": 7,
    "object_storage": 5,
    "search_service": 3,
    "ml_inference": 4,
    "external_api": 3,
}


# Semantic name prefixes for generating realistic service names
SERVICE_NAME_PREFIXES = {
    "api_gateway": ["api_gateway", "edge_gateway", "ingress"],
    "web_service": [
        "user_service", "auth_service", "product_service", "order_service",
        "payment_service", "inventory_service", "shipping_service", "notification_service",
        "cart_service", "review_service", "recommendation_service", "search_service",
        "analytics_service", "billing_service", "subscription_service", "profile_service",
        "catalog_service", "checkout_service", "wishlist_service", "promotion_service",
        "loyalty_service", "support_service", "content_service", "media_service",
        "report_service", "audit_service", "config_service", "feature_service",
        "rate_limiter", "session_service", "email_service", "sms_service",
        "webhook_service", "integration_service", "sync_service"
    ],
    "lambda_function": [
        "image_resizer", "email_sender", "pdf_generator", "data_transformer",
        "event_processor", "notification_handler", "webhook_handler", "file_processor",
        "log_aggregator", "metrics_collector", "alert_trigger", "scheduler",
        "cleanup_worker", "migration_worker", "backup_worker"
    ],
    "database_sql": [
        "users_db", "orders_db", "products_db", "inventory_db",
        "payments_db", "analytics_db", "audit_db", "config_db",
        "billing_db", "subscriptions_db"
    ],
    "database_nosql": [
        "sessions_store", "cart_store", "recommendations_store",
        "activity_store", "preferences_store", "events_store",
        "logs_store", "metrics_store"
    ],
    "cache": [
        "session_cache", "product_cache", "user_cache", "config_cache",
        "rate_limit_cache", "auth_cache", "search_cache", "api_cache"
    ],
    "message_queue": [
        "order_queue", "notification_queue", "event_bus", "task_queue",
        "email_queue", "webhook_queue", "analytics_queue"
    ],
    "object_storage": [
        "media_storage", "document_storage", "backup_storage",
        "asset_storage", "upload_storage"
    ],
    "search_service": [
        "product_search", "user_search", "content_search"
    ],
    "ml_inference": [
        "recommendation_engine", "fraud_detector", "sentiment_analyzer", "image_classifier"
    ],
    "external_api": [
        "payment_gateway_ext", "shipping_provider_ext", "sms_provider_ext"
    ],
}


def get_node_type_for_layer(layer: int, rng: np.random.Generator) -> str:
    """
    Get an appropriate node type for a given layer.

    Args:
        layer: The layer number (0 = frontend, higher = backend)
        rng: Random number generator

    Returns:
        A node type name appropriate for the layer
    """
    # Filter node types that can be in this layer
    candidates = []
    weights = []

    for node_type, props in NODE_TYPE_CONFIGS.items():
        if layer in props.typical_layers:
            candidates.append(node_type)
            weights.append(DEFAULT_NODE_TYPE_DISTRIBUTION.get(node_type, 1))

    if not candidates:
        # Fallback: allow any node type
        candidates = list(NODE_TYPE_CONFIGS.keys())
        weights = [DEFAULT_NODE_TYPE_DISTRIBUTION.get(nt, 1) for nt in candidates]

    # Normalize weights
    weights = np.array(weights, dtype=float)
    weights /= weights.sum()

    return rng.choice(candidates, p=weights)


def generate_node_name(node_type: str, node_id: int, rng: np.random.Generator) -> str:
    """
    Generate a realistic service name for a node.

    Args:
        node_type: The type of the node
        node_id: Unique identifier for the node
        rng: Random number generator

    Returns:
        A descriptive service name
    """
    prefixes = SERVICE_NAME_PREFIXES.get(node_type, [node_type])
    prefix = rng.choice(prefixes)
    return f"{prefix}_{node_id:03d}"
