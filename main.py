import matplotlib.pyplot as plt

from modules.allocation import (
    allocate_nodes,
    select_fog_layer,
)
from modules.clustering import cluster_fog_nodes
from modules.dataset import (
    generate_applications,
    generate_fog_nodes,
)
from modules.genetic_algorithm import GeneticAlgorithm


def main():
    # 1. Generate simulation data.
    nodes = generate_fog_nodes()

    applications = generate_applications(
        count=40
    )

    print(f"Fog nodes: {len(nodes)}")
    print(f"IoT applications: {len(applications)}")

    # 2. Select the appropriate layer.
    selected_nodes = select_fog_layer(
        nodes,
        applications,
    )

    if selected_nodes is None:
        print("Insufficient fog resources.")
        print("Forwarding requests to cloud.")
        return

    print(
        f"Selected fog layer: "
        f"L{selected_nodes[0].layer}"
    )

    # 3. Cluster fog nodes.
    clusters = cluster_fog_nodes(
        selected_nodes,
        n_clusters=8,
    )

    print(f"Number of clusters: {len(clusters)}")

    # 4. Optimize resource allocation.
    ga = GeneticAlgorithm(
        applications=applications,
        clusters=clusters,
        population_size=40,
        generations=100,
        mutation_rate=0.05,
        crossover_rate=0.8,
    )

    result = ga.optimize()

    print("\nOptimization completed")

    print(f"Best WCD cost: {result['cost']:.4f}")

    # 5. Allocate actual fog nodes.
    allocations = allocate_nodes(
        applications,
        clusters,
        result["solution"],
    )

    # 6. Display results.
    successful = 0

    for app in applications:
        node_id = allocations[app.id]

        if node_id is None:
            print(
                f"Application {app.id}: "
                "No feasible fog node"
            )
            continue

        successful += 1

        print(
            f"Application {app.id} "
            f"-> Fog node {node_id}"
        )

    print(
        f"\nSuccessfully allocated: "
        f"{successful}/{len(applications)}"
    )

    plt.plot(result["history"])

    plt.xlabel("Generation")
    plt.ylabel("Best WCD Cost")

    plt.title("Genetic Algorithm Convergence")

    plt.grid()
    plt.show()


if __name__ == "__main__":
    main()
