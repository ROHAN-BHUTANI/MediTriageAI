"""Benchmark training throughput on the current system."""
import time
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModel
from src.dataset import MediTriageDataset
from src.model import MediTriageTransformer, JointLoss

train_df = pd.read_parquet("data/mimic_iv_ed/splits/train.parquet")
print(f"Total train rows: {len(train_df)}")

# Benchmark with 32 samples
tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
encoder = AutoModel.from_pretrained("xlm-roberta-base")
model = MediTriageTransformer(encoder)
model.train()

samples = train_df.iloc[:32]
texts = samples["chiefcomplaint"].tolist()
labels = (samples["mimic_esi"] - 1).tolist()

rows = [{
    "text": t,
    "label_specialist_id": -1,
    "label_severity_id": l
} for t, l in zip(texts, labels)]

ds = MediTriageDataset(rows, tokenizer, max_length=64)
loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False)

batch = next(iter(loader))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
loss_fn = JointLoss()

t0 = time.time()
spec_l, sev_l = model(batch["input_ids"], batch["attention_mask"])
loss = loss_fn(spec_l, sev_l, batch["labels_specialist"], batch["labels_severity"])["joint_loss"]
loss.backward()
optimizer.step()
t1 = time.time()

print(f"Time for 1 batch of 32 (max_len 64): {t1 - t0:.2f} seconds ({32/(t1-t0):.2f} samples/sec)")
