"""Main training pipeline for BGHHO CICIoT2023 DDoS detection."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

try:
    from imblearn.over_sampling import SMOTE
except ImportError:  # pragma: no cover
    SMOTE = None

try:
    from . import config
    from .bghho import BinaryGeneticHarrisHawksOptimizer
    from .data_loader import load_csv_files
    from .evaluation import evaluate_model, plot_convergence_curve, plot_training_history
    from .models import build_mlp_model, get_callbacks
    from .preprocessing import preprocess_data
    from .utils import ensure_dir, save_json, set_random_seed
except ImportError:  # pragma: no cover
    import config
    from bghho import BinaryGeneticHarrisHawksOptimizer
    from data_loader import load_csv_files
    from evaluation import evaluate_model, plot_convergence_curve, plot_training_history
    from models import build_mlp_model, get_callbacks
    from preprocessing import preprocess_data
    from utils import ensure_dir, save_json, set_random_seed


def _print_class_distribution(y: np.ndarray, title: str) -> None:
    unique, counts = np.unique(y, return_counts=True)
    distribution = {int(label): int(count) for label, count in zip(unique, counts)}
    print(f"{title}: {distribution}")


def main() -> None:
    """Run the complete research pipeline."""
    base_dir = Path(__file__).resolve().parents[1]
    dataset_dir = base_dir / config.DATASET_DIR
    results_dir = ensure_dir(base_dir / config.RESULTS_DIR)

    set_random_seed(config.RANDOM_STATE)

    try:
        df = load_csv_files(dataset_dir)
        total_original_rows = int(df.shape[0])
        total_original_features = int(max(df.shape[1] - 1, 0))

        X_train, X_test, y_train, y_test, feature_names, scaler = preprocess_data(
            df,
            test_size=config.TEST_SIZE,
            random_state=config.RANDOM_STATE,
        )

        joblib.dump(scaler, results_dir / "scaler.joblib")
        print(f"Saved scaler to {results_dir / 'scaler.joblib'}")

        rows_used_after_filtering = int(len(y_train) + len(y_test))

        if config.USE_SMOTE:
            if SMOTE is None:
                raise ImportError(
                    "imbalanced-learn is not installed. Install dependencies with "
                    "'pip install -r requirements.txt' or set USE_SMOTE = False."
                )
            _print_class_distribution(y_train, "Training class distribution before SMOTE")
            smote = SMOTE(random_state=config.RANDOM_STATE)
            X_train, y_train = smote.fit_resample(X_train, y_train)
            _print_class_distribution(y_train, "Training class distribution after SMOTE")
        else:
            _print_class_distribution(y_train, "Training class distribution")

        optimizer = BinaryGeneticHarrisHawksOptimizer(
            num_hawks=config.NUM_HAWKS,
            max_iter=config.MAX_ITER,
            alpha=config.ALPHA,
            beta=config.BETA,
            mutation_rate=config.MUTATION_RATE,
            crossover_rate=config.CROSSOVER_RATE,
            random_state=config.RANDOM_STATE,
            fitness_classifier=config.FITNESS_CLASSIFIER,
        )

        best_solution, best_fitness, convergence_curve = optimizer.optimize(X_train, y_train)
        selected_indices = optimizer.get_selected_feature_indices(best_solution)
        selected_features = optimizer.get_selected_feature_names(best_solution, feature_names)

        if not selected_indices:
            raise ValueError("Selected feature count is zero. Cannot train the deep learning model.")

        with (results_dir / "selected_features.txt").open("w", encoding="utf-8") as file:
            file.write("\n".join(selected_features))
        save_json(selected_indices, results_dir / "selected_feature_indices.json")

        X_train_selected = X_train[:, selected_indices]
        X_test_selected = X_test[:, selected_indices]

        model = build_mlp_model(input_dim=X_train_selected.shape[1])
        history = model.fit(
            X_train_selected,
            y_train,
            epochs=config.EPOCHS,
            batch_size=config.BATCH_SIZE,
            validation_split=config.VALIDATION_SPLIT,
            callbacks=get_callbacks(),
            verbose=1,
        )

        metrics = evaluate_model(model, X_test_selected, y_test, results_dir)
        model.save(results_dir / "ddos_mlp_model.keras")
        plot_convergence_curve(convergence_curve, results_dir)
        plot_training_history(history, results_dir)

        print("\nFinal Summary")
        print("=============")
        print(f"Dataset directory: {dataset_dir}")
        print(f"Total original rows loaded: {total_original_rows}")
        print(f"Rows used after Benign/DDoS filtering: {rows_used_after_filtering}")
        print(f"Total original features: {total_original_features}")
        print(f"Cleaned numeric features: {len(feature_names)}")
        print(f"Selected features: {len(selected_features)}")
        print(f"Selected feature names: {selected_features}")
        print(f"Best BGHHO fitness: {best_fitness:.6f}")
        print(f"Accuracy: {metrics['accuracy']:.6f}")
        print(f"Precision: {metrics['precision']:.6f}")
        print(f"Recall: {metrics['recall']:.6f}")
        print(f"F1-score: {metrics['f1_score']:.6f}")
        print(f"ROC-AUC: {metrics['roc_auc']:.6f}")

    except FileNotFoundError as exc:
        print(f"Dataset error: {exc}")
        print("Implementation is ready. Add CICIoT2023 CSV files to the dataset folder and run again.")
    except MemoryError as exc:
        print(f"Memory error: {exc}")
    except ImportError as exc:
        print(f"Dependency error: {exc}")
    except ValueError as exc:
        print(f"Configuration or data error: {exc}")


if __name__ == "__main__":
    main()
