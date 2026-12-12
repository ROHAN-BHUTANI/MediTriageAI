import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# Mock test
np.random.seed(42)
subjects = np.random.randint(1000, 2000, size=5000)
acuity = np.random.choice([1, 2, 3, 4, 5], size=5000, p=[0.05, 0.33, 0.54, 0.07, 0.01])
df = pd.DataFrame({'subject_id': subjects, 'acuity': acuity})

sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)
fold_assignments = np.zeros(len(df), dtype=int)

for fold, (_, val_idx) in enumerate(sgkf.split(df, df['acuity'], df['subject_id'])):
    fold_assignments[val_idx] = fold

df['fold'] = fold_assignments
# 0..13 -> train (14 folds = 70%), 14..16 -> val (3 folds = 15%), 17..19 -> test (3 folds = 15%)
df['split'] = 'train'
df.loc[df['fold'].isin([14, 15, 16]), 'split'] = 'val'
df.loc[df['fold'].isin([17, 18, 19]), 'split'] = 'test'

print(df['split'].value_counts(normalize=True))
print("Overlap train/val:", set(df[df.split=='train'].subject_id) & set(df[df.split=='val'].subject_id))
print("Overlap train/test:", set(df[df.split=='train'].subject_id) & set(df[df.split=='test'].subject_id))
print("Overlap val/test:", set(df[df.split=='val'].subject_id) & set(df[df.split=='test'].subject_id))
print("Crosstab:\n", pd.crosstab(df['split'], df['acuity'], normalize='index'))
