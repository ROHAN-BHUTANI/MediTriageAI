"""Forensic inspection of checkpoint - READ ONLY."""
import torch
import json

ckpt = torch.load('results/xlm_roberta_large/checkpoint.pt', map_location='cpu', weights_only=False)

print('=== CHECKPOINT TOP-LEVEL KEYS ===')
if isinstance(ckpt, dict):
    for k in sorted(ckpt.keys()):
        if k in ('state_dict', 'model_state_dict'):
            sd = ckpt[k]
            print(f'  {k}: dict with {len(sd)} keys')
            sorted_keys = sorted(sd.keys())
            for sk in sorted_keys[:30]:
                print(f'    {sk}: {sd[sk].shape}')
            if len(sorted_keys) > 40:
                print(f'    ... ({len(sorted_keys) - 40} more keys) ...')
                for sk in sorted_keys[-10:]:
                    print(f'    {sk}: {sd[sk].shape}')
            elif len(sorted_keys) > 30:
                for sk in sorted_keys[30:]:
                    print(f'    {sk}: {sd[sk].shape}')
        elif isinstance(ckpt[k], dict):
            print(f'  {k}: dict with {len(ckpt[k])} entries')
            if len(ckpt[k]) < 20:
                for sk, sv in ckpt[k].items():
                    print(f'    {sk}: {sv}')
        else:
            print(f'  {k}: {ckpt[k]}')
else:
    print(f'Checkpoint is not a dict, type: {type(ckpt)}')

# Detailed architecture analysis
print('\n=== ARCHITECTURE ANALYSIS ===')
if isinstance(ckpt, dict):
    sd = ckpt.get('state_dict', ckpt.get('model_state_dict', ckpt))
    
    # Check for E-PATH specific keys
    epath_keys = [k for k in sd.keys() if any(x in k for x in ['dces', 'dccf', 'dcrr', 'ctb', 'dcp', 'amco', 'aces', 'routing', 'gate', 'consistency', 'orthogonality', 'diversity'])]
    print(f'\nE-PATH specific keys found: {len(epath_keys)}')
    for k in epath_keys[:20]:
        print(f'  {k}: {sd[k].shape}')
    
    # Check for classifier heads
    classifier_keys = [k for k in sd.keys() if 'classifier' in k]
    print(f'\nClassifier head keys: {len(classifier_keys)}')
    for k in classifier_keys:
        print(f'  {k}: {sd[k].shape}')
    
    # Check backbone type
    has_roberta = any('roberta' in k for k in sd.keys())
    has_bert = any('bert' in k and 'roberta' not in k for k in sd.keys())
    has_albert = any('albert' in k for k in sd.keys())
    has_distilbert = any('distilbert' in k for k in sd.keys())
    
    print(f'\nBackbone detection:')
    print(f'  roberta keys: {has_roberta}')
    print(f'  bert keys (non-roberta): {has_bert}')
    print(f'  albert keys: {has_albert}')
    print(f'  distilbert keys: {has_distilbert}')
    
    # Hidden size
    for k, v in sd.items():
        if 'word_embeddings.weight' in k:
            print(f'\nEmbedding shape: {v.shape}')
            print(f'  vocab_size: {v.shape[0]}')
            print(f'  hidden_size: {v.shape[1]}')
            break
    
    # Layer count
    layer_indices = set()
    for k in sd:
        if 'encoder.layer.' in k or 'encoder.encoder.layer.' in k:
            parts = k.split('.')
            for part in parts:
                if part.isdigit():
                    layer_indices.add(int(part))
                    break
    if layer_indices:
        print(f'  num_hidden_layers: {max(layer_indices) + 1}')
    
    # Total parameters
    total_params = sum(v.numel() for v in sd.values())
    print(f'\nTotal parameters: {total_params:,}')
