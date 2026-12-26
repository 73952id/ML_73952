"""Print and save actual installed package versions for Lab 01."""
import importlib.metadata as metadata
import platform
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
if (LAB/'.runtime').exists():
    sys.path.insert(0, str(LAB/'.runtime'))


def main():
    lines = ['Python: ' + platform.python_version()]
    for line in (ROOT/'requirements.txt').read_text().splitlines():
        if '==' not in line:
            continue
        name, expected = line.split('==', 1)
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError:
            actual = 'NOT INSTALLED'
        lines.append(f'{name}: {actual} (required: {expected})')
    text = '\n'.join(lines) + '\n'
    (LAB/'results').mkdir(exist_ok=True)
    (LAB/'results/versions.txt').write_text(text, encoding='utf-8')
    print(text, end='')


if __name__ == '__main__':
    main()
