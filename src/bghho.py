"""Binary Genetic Harris Hawks Optimisation for feature selection."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


@dataclass
class BinaryGeneticHarrisHawksOptimizer:
    """BGHHO optimizer for binary feature-mask selection."""

    num_hawks: int = 10
    max_iter: int = 20
    alpha: float = 0.99
    beta: float = 0.01
    mutation_rate: float = 0.02
    crossover_rate: float = 0.8
    random_state: int = 42
    fitness_classifier: str = "random_forest"
    validation_size: float = 0.2
    _rng: np.random.Generator = field(init=False, repr=False)
    _n_features: int = field(default=0, init=False, repr=False)
    _fitness_cache: dict[bytes, float] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.num_hawks < 2:
            raise ValueError("num_hawks must be at least 2.")
        if self.max_iter < 1:
            raise ValueError("max_iter must be at least 1.")
        if self.fitness_classifier not in {"random_forest", "logistic_regression"}:
            raise ValueError(
                "Unsupported fitness classifier name. Use 'random_forest' or 'logistic_regression'."
            )
        self._rng = np.random.default_rng(self.random_state)

    @staticmethod
    def _sigmoid(values: np.ndarray) -> np.ndarray:
        values = np.clip(values, -60, 60)
        return 1.0 / (1.0 + np.exp(-values))

    def _to_binary(self, positions: np.ndarray) -> np.ndarray:
        probabilities = self._sigmoid(positions)
        return (self._rng.random(probabilities.shape) < probabilities).astype(int)

    def _build_classifier(self):
        if self.fitness_classifier == "random_forest":
            return RandomForestClassifier(
                n_estimators=50,
                max_depth=10,
                n_jobs=-1,
                random_state=self.random_state,
                class_weight="balanced_subsample",
            )
        if self.fitness_classifier == "logistic_regression":
            return LogisticRegression(
                max_iter=300,
                solver="liblinear",
                random_state=self.random_state,
                class_weight="balanced",
            )
        raise ValueError(
            "Unsupported fitness classifier name. Use 'random_forest' or 'logistic_regression'."
        )

    def _fitness(
        self,
        mask: np.ndarray,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> float:
        selected_count = int(mask.sum())
        if selected_count == 0:
            return 1e9

        key = np.ascontiguousarray(mask).tobytes()
        if key in self._fitness_cache:
            return self._fitness_cache[key]

        selected_indices = np.flatnonzero(mask)
        classifier = self._build_classifier()
        classifier.fit(X_train[:, selected_indices], y_train)
        predictions = classifier.predict(X_val[:, selected_indices])
        validation_accuracy = accuracy_score(y_val, predictions)

        error_rate = 1.0 - validation_accuracy
        feature_ratio = selected_count / self._n_features
        fitness = (self.alpha * error_rate) + (self.beta * feature_ratio)
        self._fitness_cache[key] = float(fitness)
        return float(fitness)

    def _crossover(self, parent_a: np.ndarray, parent_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._n_features < 2 or self._rng.random() > self.crossover_rate:
            return parent_a.copy(), parent_b.copy()
        point = int(self._rng.integers(1, self._n_features))
        child_a = np.concatenate([parent_a[:point], parent_b[point:]])
        child_b = np.concatenate([parent_b[:point], parent_a[point:]])
        return child_a, child_b

    def _mutate(self, mask: np.ndarray) -> np.ndarray:
        mutation_mask = self._rng.random(self._n_features) < self.mutation_rate
        mutated = mask.copy()
        mutated[mutation_mask] = 1 - mutated[mutation_mask]
        return mutated

    def optimize(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float, list[float]]:
        """Run BGHHO using only train/validation data split from the supplied training set."""
        self._n_features = X.shape[1]
        self._fitness_cache.clear()
        if self._n_features == 0:
            raise ValueError("BGHHO received zero features.")

        X_fit, X_val, y_fit, y_val = train_test_split(
            X,
            y,
            test_size=self.validation_size,
            random_state=self.random_state,
            stratify=y,
        )

        positions = self._rng.uniform(-1.0, 1.0, size=(self.num_hawks, self._n_features))
        population = self._to_binary(positions)
        population_fitness = np.array(
            [self._fitness(mask, X_fit, y_fit, X_val, y_val) for mask in population]
        )

        best_index = int(np.argmin(population_fitness))
        best_solution = population[best_index].copy()
        best_fitness = float(population_fitness[best_index])
        convergence_curve: list[float] = []

        for iteration in range(self.max_iter):
            escape_energy = 2.0 * (1.0 - ((iteration + 1) / self.max_iter))
            best_position = np.where(best_solution == 1, 1.0, -1.0)

            for i in range(self.num_hawks):
                random_hawk = positions[int(self._rng.integers(0, self.num_hawks))]
                if abs(escape_energy) >= 1.0:
                    q = self._rng.random()
                    if q < 0.5:
                        positions[i] = random_hawk - self._rng.random() * np.abs(
                            random_hawk - 2.0 * self._rng.random() * positions[i]
                        )
                    else:
                        mean_position = positions.mean(axis=0)
                        positions[i] = (best_position - mean_position) - self._rng.random(
                            self._n_features
                        ) * self._rng.uniform(-1.0, 1.0, self._n_features)
                else:
                    jump_strength = 2.0 * (1.0 - self._rng.random())
                    if self._rng.random() >= 0.5:
                        positions[i] = best_position - escape_energy * np.abs(
                            jump_strength * best_position - positions[i]
                        )
                    else:
                        positions[i] = best_position - escape_energy * np.abs(
                            best_position - positions[i]
                        )

            positions = np.clip(positions, -6.0, 6.0)
            candidate_population = self._to_binary(positions)

            offspring: list[np.ndarray] = []
            shuffled_indices = self._rng.permutation(self.num_hawks)
            for a, b in zip(shuffled_indices[::2], shuffled_indices[1::2]):
                child_a, child_b = self._crossover(candidate_population[a], candidate_population[b])
                offspring.extend([self._mutate(child_a), self._mutate(child_b)])
            if len(offspring) < self.num_hawks:
                offspring.append(self._mutate(candidate_population[shuffled_indices[-1]]))

            candidate_population = np.vstack(offspring[: self.num_hawks])
            candidate_population[0] = best_solution.copy()
            candidate_fitness = np.array(
                [self._fitness(mask, X_fit, y_fit, X_val, y_val) for mask in candidate_population]
            )

            replace_mask = candidate_fitness < population_fitness
            population[replace_mask] = candidate_population[replace_mask]
            population_fitness[replace_mask] = candidate_fitness[replace_mask]

            current_best_index = int(np.argmin(population_fitness))
            if population_fitness[current_best_index] < best_fitness:
                best_fitness = float(population_fitness[current_best_index])
                best_solution = population[current_best_index].copy()

            convergence_curve.append(best_fitness)
            print(
                f"BGHHO iteration {iteration + 1}/{self.max_iter} - "
                f"best fitness: {best_fitness:.6f}, selected features: {int(best_solution.sum())}"
            )

        if int(best_solution.sum()) == 0:
            raise ValueError("Selected feature count is zero after BGHHO optimization.")

        return best_solution, best_fitness, convergence_curve

    @staticmethod
    def get_selected_feature_indices(best_solution: np.ndarray) -> list[int]:
        """Return selected feature indices from a binary solution."""
        return np.flatnonzero(best_solution).astype(int).tolist()

    @staticmethod
    def get_selected_feature_names(best_solution: np.ndarray, feature_names: list[str]) -> list[str]:
        """Return selected feature names from a binary solution."""
        return [feature_names[index] for index in np.flatnonzero(best_solution)]
