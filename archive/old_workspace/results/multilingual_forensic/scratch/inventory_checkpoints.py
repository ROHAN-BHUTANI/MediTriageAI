"""Comprehensive checkpoint inventory and inspection - READ ONLY."""
import os
import sys
import json
import hashlib
import datetime
import torch

sys.stdout.reconfigure(encoding='utf-8')

candidates = [
    'results/xlm_roberta_large/checkpoint.pt',
    'results/emergent_path_triage/checkpoint.pt'
]

inventory = []

for rel_path in candidates:
    abs_path = os.path.abspath(rel_path)
    if not os.path.exists(abs_path):
        print(f"File not found: {abs_path}")
        continue

    size = os.path.getsize(abs_path)
    mtime = datetime.datetime.fromtimestamp(os.path.getmtime(abs_path)).isoformat()
    
    # Compute SHA256
    h = hashlib.sha256()
    with open(abs_path, 'rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    sha256 = h.hexdigest()

    # Load checkpoint safely
    try:
        # Load CPU
        ckpt = torch.load(abs_path, map_location='cpu', weights_only=False)
        top_keys = list(ckpt.keys()) if isinstance(ckpt, dict) else ['[NOT A DICT]']
        
        # Check model state dict
        if 'model_state_dict' in ckpt:
            sd = ckpt['model_state_dict']
        elif 'state_dict' in ckpt:
            sd = ckpt['state_dict']
        elif isinstance(ckpt, dict):
            sd = ckpt
        else:
            sd = {}

        sd_keys = list(sd.keys()) if isinstance(sd, dict) else []
        sd_key_count = len(sd_keys)
        
        # Check for E-PATH components
        epath_prefixes = ['dces', 'dcrr', 'ctb', 'dcp', 'amco', 'dccf', 'routing', 'thought', 'evidence', 'consistency']
        epath_found_keys = [k for k in sd_keys if any(p in k.lower() for p in epath_prefixes)]
        
        # Heads check
        head_keys = [k for k in sd_keys if any(h in k.lower() for h in ['classifier', 'head', 'specialist', 'severity', 'fc', 'linear'])]
        head_shapes = {k: list(sd[k].shape) for k in head_keys if hasattr(sd[k], 'shape')}
        
        # Embeddings check / backbone check
        embed_shapes = {k: list(sd[k].shape) for k in sd_keys if 'embeddings' in k and hasattr(sd[k], 'shape')}
        
        # Check config & metadata
        model_config = ckpt.get('config', {}) if isinstance(ckpt, dict) else {}
        backbone_name = ckpt.get('backbone_name', 'N/A') if isinstance(ckpt, dict) else 'N/A'
        model_short_name = ckpt.get('model_short_name', 'N/A') if isinstance(ckpt, dict) else 'N/A'
        epoch = ckpt.get('epoch', None) if isinstance(ckpt, dict) else None
        global_step = ckpt.get('global_step', None) if isinstance(ckpt, dict) else None
        version = ckpt.get('version', None) if isinstance(ckpt, dict) else None
        timestamp = ckpt.get('timestamp', None) if isinstance(ckpt, dict) else None
        exp_id = ckpt.get('experiment_id', None) if isinstance(ckpt, dict) else None
        ds_manifest_hash = ckpt.get('dataset_manifest_hash', None) if isinstance(ckpt, dict) else None
        config_hash = ckpt.get('config_hash', None) if isinstance(ckpt, dict) else None
        
        has_optimizer = 'optimizer_state_dict' in ckpt or 'optimizer' in ckpt
        has_scheduler = 'scheduler_state_dict' in ckpt or 'scheduler' in ckpt
        
        # Calculate total params
        total_params = sum(p.numel() for p in sd.values() if hasattr(p, 'numel')) if isinstance(sd, dict) else 0

        # Check layer depth
        layer_indices = set()
        for k in sd_keys:
            if 'layer.' in k:
                parts = k.split('layer.')[1].split('.')
                if parts[0].isdigit():
                    layer_indices.add(int(parts[0]))
        num_layers = max(layer_indices) + 1 if layer_indices else 0

        # Sample representative keys
        first_keys = sd_keys[:5]
        last_keys = sd_keys[-5:]

        # Metadata file alongside
        meta_file = os.path.join(os.path.dirname(abs_path), 'metadata.json')
        meta_content = {}
        if os.path.exists(meta_file):
            try:
                with open(meta_file, 'r', encoding='utf-8') as mf:
                    meta_content = json.load(mf)
            except Exception as e:
                meta_content = {'error': str(e)}

        # Metrics file alongside
        metrics_file = os.path.join(os.path.dirname(abs_path), 'metrics.json')
        metrics_summary = {}
        if os.path.exists(metrics_file):
            try:
                with open(metrics_file, 'r', encoding='utf-8') as mef:
                    mdata = json.load(mef)
                    metrics_summary = {
                        'specialist_macro_f1': mdata.get('specialist_macro_f1'),
                        'severity_macro_f1': mdata.get('severity_macro_f1'),
                        'n_test_rows': mdata.get('n_test_rows'),
                        'train_time_seconds': mdata.get('train_time_seconds'),
                        'evaluated_at': mdata.get('evaluated_at')
                    }
            except Exception as e:
                metrics_summary = {'error': str(e)}

        entry = {
            'relative_path': rel_path,
            'absolute_path': abs_path,
            'file_size_bytes': size,
            'sha256': sha256,
            'last_modified': mtime,
            'top_level_keys': top_keys,
            'model_short_name': model_short_name,
            'backbone_name': backbone_name,
            'model_config': str(model_config),
            'epoch': epoch,
            'global_step': global_step,
            'version': str(version),
            'timestamp': str(timestamp),
            'experiment_id': str(exp_id),
            'dataset_manifest_hash': str(ds_manifest_hash),
            'config_hash': str(config_hash),
            'has_optimizer': has_optimizer,
            'has_scheduler': has_scheduler,
            'total_parameters': total_params,
            'state_dict_key_count': sd_key_count,
            'num_encoder_layers': num_layers,
            'embedding_shapes': embed_shapes,
            'head_shapes': head_shapes,
            'epath_component_keys_count': len(epath_found_keys),
            'epath_keys_found': epath_found_keys,
            'first_5_keys': first_keys,
            'last_5_keys': last_keys,
            'metadata_json': meta_content,
            'metrics_json_summary': metrics_summary
        }
        inventory.append(entry)

    except Exception as e:
        inventory.append({
            'relative_path': rel_path,
            'absolute_path': abs_path,
            'file_size_bytes': size,
            'sha256': sha256,
            'last_modified': mtime,
            'error': str(e)
        })

print(json.dumps(inventory, indent=2, ensure_ascii=False))
