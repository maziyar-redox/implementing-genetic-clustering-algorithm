import numpy as np


def select_fog_layer(nodes, applications):
    """
    Select the lowest fog layer with enough
    aggregate resources for all requests.
    """

    required = np.sum(
        [app.resources for app in applications],
        axis=0,
    )

    for layer in range(1, 5):
        layer_nodes = [
            node for node in nodes
            if node.layer == layer
        ]

        if not layer_nodes:
            continue

        available = np.sum(
            [node.resources for node in layer_nodes],
            axis=0,
        )

        if np.all(available >= required):
            return layer_nodes

    return None


def allocate_nodes(applications, clusters, chromosome):
    """
    Assign actual fog nodes to applications.

    Each fog node has a remaining resource capacity.
    """

    allocations = {}

    for cluster_id, cluster in clusters.items():
        remaining = {
            node.id: np.array(
                node.resources,
                dtype=float,
            )
            for node in cluster
        }

        app_indices = np.where(
            chromosome == cluster_id
        )[0]

        for index in app_indices:
            app = applications[index]

            demand = np.array(
                app.resources,
                dtype=float,
            )

            candidates = []

            for node in cluster:
                available = remaining[node.id]

                if np.all(available >= demand):
                    distance = np.linalg.norm(
                        np.array([app.x, app.y])
                        - np.array([node.x, node.y])
                    )

                    if distance <= app.max_delay:
                        candidates.append(
                            (distance, node)
                        )

            if not candidates:
                allocations[app.id] = None
                continue

            # Choose the closest feasible node.
            _, selected_node = min(
                candidates,
                key=lambda item: item[0],
            )

            remaining[selected_node.id] -= demand

            allocations[app.id] = selected_node.id

    return allocations
