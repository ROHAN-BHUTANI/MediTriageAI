#!/usr/bin/env python3
"""
MediTriageAI Repository Inventory & Classification Engine
Phase 3A: Repository Hygiene / Structural Cleanup Baseline
"""

import os
import sys
import hashlib
import json
import subprocess
import glob
import re
from collections import defaultdict
from pathlib import Path

REPO_ROOT = os.path.abspath('.')

def compute_sha256(filepath):
    try:
        h = hashlib.sha256()
        with open(filepath, 'rb') as f:
            while chunk := f.read(65536):
                h.update(chunk)
        return h.hexdigest()
    except Exception as e:
        return f"ERROR: {e}"

def get_git_tracked_files():
    try:
        out = subprocess.check_output(['git', 'ls-files'], text=True, cwd=REPO_ROOT)
        return set(line.replace('\\', '/') for line in out.splitlines() if line.strip())
    except Exception as e:
        print(f"Warning: git ls-files failed: {e}")
        return set()

def get_git_ignored_files():
    try:
        out = subprocess.check_output(['git', 'status', '--ignored', '--porcelain'], text=True, cwd=REPO_ROOT)
        ignored = set()
        for line in out.splitlines():
            if line.startswith('!! '):
                p = line[3:].strip().replace('\\', '/')
                ignored.add(p)
        return ignored
    except Exception as e:
        print(f"Warning: git ignored failed: {e}")
        return set()

def is_git_ignored_path(path_str):
    try:
        res = subprocess.run(['git', 'check-ignore', path_str], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=REPO_ROOT)
        return res.returncode == 0
    except Exception:
        return False

print("Scanning repository...")
tracked_set = get_git_tracked_files()
ignored_set = get_git_ignored_files()

# Index all text files for reference search
print("Indexing text files for cross-referencing...")
text_index = {}
searchable_exts = {'.py', '.json', '.yaml', '.yml', '.md', '.txt', '.csv', '.sh', '.ps1', '.ini', '.cff', '.html', '.css', '.js'}

for root, dirs, files in os.walk(REPO_ROOT):
    # skip .git and .venv
    rel_root = os.path.relpath(root, REPO_ROOT).replace('\\', '/')
    if rel_root == '.git' or rel_root.startswith('.git/') or rel_root == '.venv' or rel_root.startswith('.venv/'):
        continue
    for f in files:
        rel_path = os.path.normpath(os.path.join(rel_root, f)).replace('\\', '/')
        ext = os.path.splitext(f)[1].lower()
        if ext in searchable_exts:
            full_p = os.path.join(REPO_ROOT, rel_path)
            try:
                if os.path.getsize(full_p) < 10 * 1024 * 1024:  # under 10MB
                    with open(full_p, 'r', encoding='utf-8', errors='ignore') as fh:
                        text_index[rel_path] = fh.read()
            except Exception:
                pass

print(f"Indexed {len(text_index)} text files.")

def find_references(file_rel_path):
    basename = os.path.basename(file_rel_path)
    stem = os.path.splitext(basename)[0]
    refs = {
        'source': [],
        'tests': [],
        'configs': [],
        'docs': [],
        'scripts': [],
        'other': []
    }
    
    # Don't search if trivial name like __init__
    if stem in {'__init__', 'conftest', 'test', 'base', 'types', 'registry', 'pipeline', 'plugins', 'factory', 'utils'}:
        # Search by relative path or module path
        search_terms = [file_rel_path]
        if file_rel_path.endswith('.py'):
            mod_path = file_rel_path[:-3].replace('/', '.')
            search_terms.append(mod_path)
    else:
        search_terms = [basename, stem, file_rel_path]
        if file_rel_path.endswith('.py'):
            mod_path = file_rel_path[:-3].replace('/', '.')
            search_terms.append(mod_path)
            
    for doc_path, content in text_index.items():
        if doc_path == file_rel_path:
            continue
        # Check if any search term matches
        matched = False
        for term in search_terms:
            if len(term) >= 4 and term in content:
                matched = True
                break
        if matched:
            if doc_path.startswith(('meditriage/', 'src/', 'models/', 'reconstruction/', 'ref/', 'analysis/')):
                refs['source'].append(doc_path)
            elif doc_path.startswith(('tests/', 'meditriage/tests/')):
                refs['tests'].append(doc_path)
            elif doc_path.startswith(('config/', 'configs/')) or doc_path.endswith(('.yaml', '.yml', '.json', '.env', '.ini')):
                refs['configs'].append(doc_path)
            elif doc_path.startswith('docs/') or doc_path.endswith('.md'):
                refs['docs'].append(doc_path)
            elif doc_path.startswith('scripts/'):
                refs['scripts'].append(doc_path)
            else:
                refs['other'].append(doc_path)
                
    return refs

# Walk all repository files
print("Inventorying all files in repository...")
all_files = []
sha_map = defaultdict(list)

for root, dirs, files in os.walk(REPO_ROOT):
    rel_root = os.path.relpath(root, REPO_ROOT).replace('\\', '/')
    if rel_root == '.git' or rel_root.startswith('.git/'):
        continue
    if rel_root == '.venv' or rel_root.startswith('.venv/'):
        continue
        
    for f in files:
        rel_p = os.path.normpath(os.path.join(rel_root, f)).replace('\\', '/')
        full_p = os.path.join(REPO_ROOT, rel_p)
        size = os.path.getsize(full_p)
        sha = compute_sha256(full_p) if size < 100 * 1024 * 1024 else "LARGE_FILE_NOT_HASHED_AUTOMATICALLY"
        if size >= 100 * 1024 * 1024:
            # compute sha anyway for precision
            print(f"Computing sha for large file: {rel_p} ({size / (1024*1024):.1f} MB)...")
            sha = compute_sha256(full_p)
            
        tracked = rel_p in tracked_set
        ignored = is_git_ignored_path(rel_p)
        
        entry = {
            'path': rel_p,
            'name': f,
            'extension': os.path.splitext(f)[1].lower(),
            'size': size,
            'sha256': sha,
            'tracked': tracked,
            'ignored': ignored,
            'git_status': 'tracked' if tracked else ('ignored' if ignored else 'untracked')
        }
        all_files.append(entry)
        if sha and not sha.startswith('ERROR'):
            sha_map[sha].append(rel_p)

print(f"Total non-venv files collected: {len(all_files)}")

# Detect duplicates
duplicate_groups = {}
for sha, paths in sha_map.items():
    if len(paths) > 1 and sha != 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855':  # exclude 0-byte empty files from exact duplicate groups or keep them distinct
        duplicate_groups[sha] = paths

print(f"Found {len(duplicate_groups)} exact duplicate content groups across {sum(len(p) for p in duplicate_groups.values())} files.")

# Classification logic
def classify_file(entry):
    p = entry['path']
    ext = entry['extension']
    name = entry['name']
    
    # Check caches first
    if '/__pycache__/' in p or p.startswith('__pycache__/') or ext in {'.pyc', '.pyo'}:
        return 'O. CACHE', 'SAFE TO DELETE', 'Python bytecode cache'
    if p.startswith('.pytest_cache/') or '/.pytest_cache/' in p:
        return 'O. CACHE', 'SAFE TO DELETE', 'Pytest cache'
    if p.startswith('.ruff_cache/') or '/.ruff_cache/' in p:
        return 'O. CACHE', 'SAFE TO DELETE', 'Ruff linter cache'
    if p.startswith('analysis/cache/'):
        return 'O. CACHE', 'SAFE TO DELETE', 'Analysis intermediate cache'
    if p.startswith('results/multilingual_cache/'):
        return 'O. CACHE', 'SAFE TO KEEP', 'Translation cache for multilingual pipeline'
    if name in {'Thumbs.db', '.DS_Store'}:
        return 'N. TEMPORARY', 'SAFE TO DELETE', 'OS metadata artifact'
        
    # Protected production items
    if p == 'meditriage/data/processed/dataset.parquet':
        return 'K. DATASET', 'PROTECTED', 'Authoritative frozen production dataset'
    if p in {'results/xlm_roberta_large/checkpoint.pt', 'results/emergent_path_triage/checkpoint.pt'}:
        return 'J. CHECKPOINT', 'PROTECTED', 'Authoritative research checkpoint'
    if p in {'results/xlm_roberta_large/checkpoint.pt.sha256', 'results/emergent_path_triage/checkpoint.pt.sha256'}:
        return 'I. REQUIRED_RESEARCH_ARTIFACT', 'PROTECTED', 'Checkpoint verification hash'
        
    # Multilingual pipeline source
    if p.startswith('meditriage/multilingual/'):
        return 'E. MULTILINGUAL_PIPELINE', 'PROTECTED', 'Multilingual pipeline source (required for rescue phase)'
        
    # Model architecture source
    if p.startswith('models/emergent_path_triage/') or p.startswith('meditriage/models/') or p.startswith('models/'):
        return 'F. MODEL_ARCHITECTURE', 'PROTECTED', 'E-PATH and model architecture definitions'
        
    # Forensic artifacts
    if p.startswith('results/multilingual_forensic/'):
        if p.startswith('results/multilingual_forensic/scratch/'):
            return 'M. FORENSIC_ARTIFACT', 'KEEP BUT REVIEW LATER', 'Forensic audit scratch helper'
        return 'M. FORENSIC_ARTIFACT', 'PROTECTED', 'Authoritative forensic audit report/artifact'
        
    # Data pipeline & builder
    if p.startswith(('meditriage/builder/', 'src/transforms/')):
        return 'D. DATA_PIPELINE', 'PROTECTED', 'Production data pipeline / builder implementation'
        
    # Temporary dataset build chunks
    if p.startswith('meditriage/data/build_temp/'):
        return 'N. TEMPORARY', 'KEEP BUT REVIEW LATER', 'Intermediate parquet chunk generated during dataset build'
    if p.startswith('meditriage/data/smoke_gate_temp/'):
        return 'N. TEMPORARY', 'KEEP BUT REVIEW LATER', 'Intermediate log/artifacts from smoke gate run'
    if p.startswith('tmp_preflight/'):
        return 'N. TEMPORARY', 'SAFE TO DELETE', 'Empty preflight test log directory'
        
    # Datasets
    if p.startswith(('datasets/raw/', 'data/processed/', 'meditriage/data/processed/', 'meditriage/data/raw/')) or p in {'data/clinical_triage_clean.csv', 'data/clinical_triage_hinglish.csv', 'data/ood_queries.csv', 'test.parquet'}:
        return 'K. DATASET', 'PROTECTED', 'Raw, processed, or reference dataset artifact'
    if p == 'datasets_bundle.tar.gz':
        return 'K. DATASET', 'KEEP BUT REVIEW LATER', '1GB raw datasets archive bundle'
    if p.startswith(('datasets/licenses/', 'datasets/metadata/')):
        return 'I. REQUIRED_RESEARCH_ARTIFACT', 'PROTECTED', 'Dataset license and provenance metadata'
    if p.startswith('datasets/download_logs/'):
        return 'I. REQUIRED_RESEARCH_ARTIFACT', 'SAFE TO KEEP', 'Dataset acquisition execution log'
    if p.startswith('datasets/'):
        return 'D. DATA_PIPELINE', 'SAFE TO KEEP', 'Dataset download and management scripts'
        
    # Training source
    if p.startswith('meditriage/training/'):
        return 'G. TRAINING', 'PROTECTED', 'Production training pipeline modules'
        
    # Evaluation source
    if p.startswith('meditriage/evaluation/'):
        return 'H. EVALUATION', 'PROTECTED', 'Production evaluation pipeline modules'
        
    # Tests
    if p.startswith(('tests/', 'meditriage/tests/')):
        return 'C. TEST', 'PROTECTED', 'Automated test suite'
        
    # Configurations
    if p.startswith(('config/', 'configs/')) or p in {'pytest.ini', 'environment.yml', 'requirements.txt', '.gitignore', '.env.example', 'EXPERIMENT_TEMPLATE.yaml'}:
        return 'B. CONFIGURATION', 'PROTECTED', 'System / pipeline / environment configuration'
        
    # Core source
    if p.startswith(('src/', 'reconstruction/', 'ref/', 'analysis/')):
        if p.startswith('analysis/results/'):
            return 'I. REQUIRED_RESEARCH_ARTIFACT', 'SAFE TO KEEP', 'Analysis results artifact'
        return 'A. CORE_SOURCE', 'SAFE TO KEEP', 'Supporting core engine / analysis / reference module'
        
    # Scripts
    if p.startswith('scripts/paper/'):
        return 'I. REQUIRED_RESEARCH_ARTIFACT', 'SAFE TO KEEP', 'Paper artifact generation scripts'
    if p.startswith('scripts/'):
        return 'A. CORE_SOURCE', 'SAFE TO KEEP', 'CLI utility / execution script'
        
    # Research artifacts / results / paper
    if p.startswith(('paper_artifacts/', 'dashboard_web/')):
        return 'I. REQUIRED_RESEARCH_ARTIFACT', 'SAFE TO KEEP', 'Paper publication artifact / web dashboard'
    if p.startswith('results/'):
        return 'I. REQUIRED_RESEARCH_ARTIFACT', 'PROTECTED', 'Experiment / evaluation results artifact'
    if p.startswith('experiments/'):
        return 'I. REQUIRED_RESEARCH_ARTIFACT', 'SAFE TO KEEP', 'Experiment run log / artifact'
    if p.startswith('logs/') or p == 'analysis.log':
        if p == 'analysis.log' and entry['size'] == 0:
            return 'N. TEMPORARY', 'SAFE TO DELETE', 'Empty 0-byte log file'
        return 'I. REQUIRED_RESEARCH_ARTIFACT', 'SAFE TO KEEP', 'Pipeline execution log'
        
    # Root scratch
    if p.startswith('scratch/'):
        return 'N. TEMPORARY', 'KEEP BUT REVIEW LATER', 'Root scratch analysis script / audit data'
        
    # Documentation
    if p.startswith('docs/') or p.endswith('.md') or p in {'LICENSE', 'CITATION.cff', 'VERSION', 'repository_statistics.json'}:
        return 'L. DOCUMENTATION', 'SAFE TO KEEP', 'Documentation / metadata / paper draft'
        
    return 'R. UNKNOWN', 'KEEP BUT REVIEW LATER', 'Unclassified file'

# Perform classification and reference finding
print("Classifying files and resolving dependencies...")
classified_items = []
category_counts = defaultdict(int)
action_counts = defaultdict(int)

for entry in all_files:
    cat, action, purpose = classify_file(entry)
    refs = find_references(entry['path'])
    
    # Check duplicate status
    sha = entry['sha256']
    is_dup = sha in duplicate_groups
    dup_with = [p for p in duplicate_groups.get(sha, []) if p != entry['path']]
    
    item = {
        'path': entry['path'],
        'tracked': entry['tracked'],
        'git_status': entry['git_status'],
        'file_type': entry['extension'],
        'size_bytes': entry['size'],
        'sha256': entry['sha256'],
        'category': cat,
        'purpose': purpose,
        'referenced_by_source': len(refs['source']) > 0,
        'referenced_by_tests': len(refs['tests']) > 0,
        'referenced_by_configuration': len(refs['configs']) > 0,
        'referenced_by_docs': len(refs['docs']) > 0,
        'references_breakdown': {k: len(v) for k, v in refs.items()},
        'sample_references': {k: v[:3] for k, v in refs.items() if len(v) > 0},
        'required_for_reproducibility': cat in {'J. CHECKPOINT', 'K. DATASET', 'B. CONFIGURATION', 'I. REQUIRED_RESEARCH_ARTIFACT', 'M. FORENSIC_ARTIFACT', 'E. MULTILINGUAL_PIPELINE', 'F. MODEL_ARCHITECTURE', 'D. DATA_PIPELINE', 'G. TRAINING', 'H. EVALUATION', 'C. TEST'},
        'is_duplicate': is_dup,
        'duplicate_paths': dup_with,
        'proposed_action': action
    }
    classified_items.append(item)
    category_counts[cat] += 1
    action_counts[action] += 1

print("\nCategory Summary:")
for cat, count in sorted(category_counts.items()):
    print(f"  {cat:30s}: {count:>5d}")

print("\nProposed Action Summary:")
for act, count in sorted(action_counts.items()):
    print(f"  {act:25s}: {count:>5d}")

# Save JSON artifact
json_output_path = 'results/multilingual_forensic/17_repository_inventory.json'
print(f"\nWriting {json_output_path}...")
with open(json_output_path, 'w', encoding='utf-8') as f:
    json.dump({
        'summary': {
            'total_files': len(classified_items),
            'tracked_files': sum(1 for x in classified_items if x['tracked']),
            'untracked_files': sum(1 for x in classified_items if not x['tracked']),
            'category_counts': dict(category_counts),
            'action_counts': dict(action_counts),
            'duplicate_groups_count': len(duplicate_groups),
            'duplicate_files_count': sum(len(p) for p in duplicate_groups.values())
        },
        'duplicate_groups': {sha: paths for sha, paths in duplicate_groups.items()},
        'inventory': classified_items
    }, f, indent=2)

print("JSON inventory complete.")
