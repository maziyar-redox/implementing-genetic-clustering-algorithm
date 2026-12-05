import numpy as np

from modules.models import FogNode, IoTApplication


def generate_fog_nodes(seed: int = 42):
    rng = np.random.default_rng(seed)

    configurations = {
        1: (200, 10, 50, 0, 40),
        2: (100, 51, 80, 41, 69),
        3: (50, 81, 110, 70, 89),
        4: (25, 111, 130, 90, 99),
    }

    nodes = []

    for layer, config in configurations.items():
        count, cpu_min, cpu_max, pos_min, pos_max = config

        for _ in range(count):
            nodes.append(
                FogNode(
                    id=len(nodes),
                    layer=layer,
                    cpu=float(rng.integers(cpu_min, cpu_max + 1)),
                    memory=float(rng.integers(1, 128)),
                    bandwidth=float(rng.integers(10, 1000)),
                    x=float(rng.uniform(pos_min, pos_max)),
                    y=float(rng.uniform(pos_min, pos_max)),
                )
            )

    return nodes

def generate_applications(count=40, seed=42):
    rng = np.random.default_rng(seed)

    applications = []

    for i in range(count):
        applications.append(
            IoTApplication(
                id=i,
                cpu=float(rng.integers(12, 134)),
                memory=float(rng.integers(1, 32)),
                bandwidth=float(rng.integers(1, 100)),
                x=float(rng.uniform(0, 40)),
                y=float(rng.uniform(0, 40)),
                max_delay=30.0,
            )
        )

    return applications
