# -------------------------------
# Configurations for Data Drift Tool
# -------------------------------

# Dataset paths
OLD_FILE_PATH = "../data/old_dataset.csv"
NEW_FILE_PATH = "../data/new_dataset.csv"

# Drift thresholds
KS_THRESHOLD = 0.05
KL_THRESHOLD = 0.05
PRIOR_THRESHOLD = 0.1

# Reports folder
REPORTS_FOLDER = "../reports"
HISTORY_FILE = f"{REPORTS_FOLDER}/history.csv"

