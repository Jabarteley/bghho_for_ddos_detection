"""Project configuration.

For quick testing on a workstation, set:
SAMPLE_SIZE = 50000
NUM_HAWKS = 5
MAX_ITER = 5
EPOCHS = 10

For stronger research experiments, increase these values and use more data.
"""

DATASET_DIR = "dataset"
RESULTS_DIR = "results"

TEST_SIZE = 0.2
RANDOM_STATE = 42

# Use None to train on all loaded rows. For the full multi-part CICIoT2023 CSV
# release, start with a bounded sample such as 50000 to avoid memory pressure.
SAMPLE_SIZE = None
USE_SMOTE = False

NUM_HAWKS = 10
MAX_ITER = 20
ALPHA = 0.99
BETA = 0.01
MUTATION_RATE = 0.02
CROSSOVER_RATE = 0.8
FITNESS_CLASSIFIER = "random_forest"

EPOCHS = 30
BATCH_SIZE = 64
VALIDATION_SPLIT = 0.2
