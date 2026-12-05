import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def cluster_fog_nodes(nodes, n_clusters=8, seed=42):
    """
    Group fog nodes using their resource characteristics
    and geographical positions.
    """

    features = np.array([
        [
            node.cpu,
            node.memory,
            node.bandwidth,
            node.x,
            node.y,
        ]
        for node in nodes
    ])

    scaler = StandardScaler()
    normalized = scaler.fit_transform(features)

    model = KMeans(
        n_clusters=n_clusters,
        random_state=seed,
        n_init="auto",
    )

    labels = model.fit_predict(normalized)

    clusters = {
        i: [
            node
            for node, label in zip(nodes, labels)
            if label == i
        ]
        for i in range(n_clusters)
    }

    return clusters


def paper_jaccard_distance(cluster_a, cluster_b):
    """
    Equation (4) in the paper:
    Average pairwise Euclidean distance.
    """

    a = np.array([
        node.resources for node in cluster_a
    ])

    b = np.array([
        node.resources for node in cluster_b
    ])

    distances = np.linalg.norm(
        a[:, None, :] - b[None, :, :],
        axis=2,
    )

    return float(distances.mean())


def get_cluster_centers(clusters):
    """
    Calculate geographical centers of fog clusters.
    """

    centers = []

    for cluster in clusters.values():
        positions = np.array([
            [node.x, node.y]
            for node in cluster
        ])

        centers.append(positions.mean(axis=0))

    return np.array(centers)
