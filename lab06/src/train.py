"""Standalone YAML-driven entry point; safe for Windows worker spawning."""
import argparse
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root.parent))
    sys.path.insert(0,str(root/'.runtime'))
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=root/'config.yaml')
    args = parser.parse_args()
    import yaml
    from lab06.src.pipeline import train_run
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    train_run(root,config)


if __name__ == '__main__':
    main()
