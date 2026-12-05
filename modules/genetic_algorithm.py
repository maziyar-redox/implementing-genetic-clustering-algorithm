import numpy as np


class GeneticAlgorithm:

    def __init__(
        self,
        applications,
        clusters,
        population_size=40,
        generations=100,
        mutation_rate=0.05,
        crossover_rate=0.8,
        seed=42,
    ):
        self.applications = applications
        self.clusters = clusters

        self.population_size = population_size
        self.generations = generations

        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate

        self.rng = np.random.default_rng(seed)

        self.n_apps = len(applications)
        self.n_clusters = len(clusters)

        self.centers = self._get_centers()
        self.capacities = self._get_capacities()

    def _get_centers(self):
        centers = []

        for cluster in self.clusters.values():
            positions = np.array([
                [node.x, node.y]
                for node in cluster
            ])

            centers.append(positions.mean(axis=0))

        return np.array(centers)

    def _get_capacities(self):
        capacities = []

        for cluster in self.clusters.values():
            resources = np.array([
                node.resources
                for node in cluster
            ])

            capacities.append(resources.sum(axis=0))

        return np.array(capacities)

    def _get_application_resources(self):
        return np.array([
            app.resources
            for app in self.applications
        ])

    def fitness(self, chromosome):
        """
        Lower fitness is better.
        """

        demands = self._get_application_resources()

        used = np.zeros_like(self.capacities)

        total_distance = 0.0
        penalty = 0.0

        for i, cluster_id in enumerate(chromosome):
            app = self.applications[i]

            center = self.centers[cluster_id]

            position = np.array(app.position)

            distance = np.linalg.norm(
                position - center
            )

            total_distance += distance

            used[cluster_id] += demands[i]

            # Delay constraint.
            if distance > app.max_delay:
                penalty += (
                    distance - app.max_delay
                ) * 100

        # Resource capacity constraints.
        excess = np.maximum(
            used - self.capacities,
            0,
        )

        penalty += np.sum(excess) * 100

        return total_distance + penalty

    def initialize_population(self):
        return self.rng.integers(
            0,
            self.n_clusters,
            size=(
                self.population_size,
                self.n_apps,
            ),
        )

    def roulette_selection(self, population, costs):
        # Convert minimization costs into positive
        # selection probabilities.
        fitness_values = (
            1.0 / (1.0 + costs - costs.min())
        )

        probabilities = (
            fitness_values / fitness_values.sum()
        )

        indices = self.rng.choice(
            len(population),
            size=2,
            replace=True,
            p=probabilities,
        )

        return population[indices[0]], population[indices[1]]

    def crossover(self, parent_a, parent_b):
        child_a = parent_a.copy()
        child_b = parent_b.copy()

        if self.rng.random() > self.crossover_rate:
            return child_a, child_b

        mask = self.rng.random(
            self.n_apps
        ) < 0.5

        child_a[mask] = parent_b[mask]
        child_b[mask] = parent_a[mask]

        return child_a, child_b

    def mutate(self, chromosome):
        child = chromosome.copy()

        for i in range(self.n_apps):
            if self.rng.random() < self.mutation_rate:
                child[i] = self.rng.integers(
                    0,
                    self.n_clusters,
                )

        return child

    def optimize(self):
        population = self.initialize_population()

        best_solution = None
        best_cost = float("inf")

        history = []

        for generation in range(self.generations):

            costs = np.array([
                self.fitness(chromosome)
                for chromosome in population
            ])

            # Preserve the best solution.
            best_index = np.argmin(costs)

            if costs[best_index] < best_cost:
                best_cost = costs[best_index]

                best_solution = (
                    population[best_index].copy()
                )

            history.append(best_cost)

            # Generate offspring.
            offspring = []

            while len(offspring) < self.population_size:
                parent_a, parent_b = (
                    self.roulette_selection(
                        population,
                        costs,
                    )
                )

                child_a, child_b = self.crossover(
                    parent_a,
                    parent_b,
                )

                child_a = self.mutate(child_a)
                child_b = self.mutate(child_b)

                offspring.extend([
                    child_a,
                    child_b,
                ])

            offspring = np.array(
                offspring[:self.population_size]
            )

            # Merge old population and offspring.
            merged = np.vstack([
                population,
                offspring,
            ])

            merged_costs = np.array([
                self.fitness(chromosome)
                for chromosome in merged
            ])

            # Keep the best population.
            indices = np.argsort(merged_costs)

            population = merged[
                indices[:self.population_size]
            ]

        return {
            "solution": best_solution,
            "cost": best_cost,
            "history": history,
        }
