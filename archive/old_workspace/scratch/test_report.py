import sklearn.metrics
import numpy as np

# Scenario: Partially supervised dataset where all specialist labels are -1 
# (i.e. only severity is known).
y_true = [-1, -1, -1]
y_pred = [0, 1, 2] # Predictions for specialist even though it's masked
labels = list(range(13))
names = [str(x) for x in labels]

print(f"len(y_true) = {len(y_true)}")
print(f"len(y_pred) = {len(y_pred)}")
print(f"Unique y_true = {np.unique(y_true)}")
print(f"Unique y_pred = {np.unique(y_pred)}")

report = sklearn.metrics.classification_report(
    y_true, y_pred, labels=labels, target_names=names, output_dict=True, zero_division=0
)

import json
print("Report dict:")
print(json.dumps(report, indent=2))
