"""Run all required full-data Lab 06 studies in isolated training processes."""
import json
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root.parent))
    sys.path.insert(0, str(root / '.runtime'))
    from lab06.src.studies import Studies
    studies = Studies(root)
    for name in ['baseline', 'profile', 'workers', 'batches', 'schedules', 'accumulation', 'resume']:
        print('START STUDY', name, flush=True)
        getattr(studies, name)()
        print('COMPLETE STUDY', name, flush=True)
    (root/'results/full_complete.json').write_text(json.dumps({
        'completed_studies': ['baseline','profile','workers','batches','schedules','accumulation','resume'],
        'training_rows': 55000, 'validation_rows': 5000, 'test_rows': 10000,
        'test_used_for_hyperparameter_selection': False
    }, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
