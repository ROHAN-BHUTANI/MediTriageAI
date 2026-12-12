import sys
import time
from pathlib import Path
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import MediTriageDataset
from src.model import MediTriageTransformer

torch.set_num_threads(12)
val_df = pd.read_parquet("data/mimic_iv_ed/splits/val.parquet")
tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
encoder = AutoModel.from_pretrained("xlm-roberta-base")
model = MediTriageTransformer(encoder)
model.eval()

samples = val_df.iloc[:128]
texts = samples["chiefcomplaint"].tolist()
labels = (samples["mimic_esi"] - 1).tolist()
rows = [
    {"text": t, "label_specialist_id": -1, "label_severity_id": l}
    for t, l in zip(texts, labels)
]
ds = MediTriageDataset(rows, tokenizer, max_length=32)
loader = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=False)

batch = next(iter(loader))
t0 = time.time()
with torch.no_grad():
    sp, sv = model(batch["input_ids"], batch["attention_mask"])
t1 = time.time()
print(f"Eval time for 128 samples: {t1 - t0:.2f}s ({128/(t1-t0):.2f} samples/sec)")
