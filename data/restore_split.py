"""Recreate the historical split using an explicit file list. Run at repository root."""
from pathlib import Path
import gzip
import shutil

def main():
    root = Path('data/PlantVillage-Dataset/raw/color')
    dest = Path('data/PlantVillage/split')
    if dest.exists():
        raise FileExistsError('Move the existing split first')
    with gzip.open(Path(__file__).with_name('split.tsv.gz'), 'rt', encoding='utf8') as f:
        items = [line.rstrip('\n').split('\t') for line in f]
    seen = set()
    for split, rel in items:
        p = Path(rel)
        if (split not in ('train', 'val', 'test') or p.anchor or '..' in p.parts
                or len(p.parts) != 2 or rel in seen or not (root/p).is_file()):
            raise ValueError(f'Missing, duplicate or invalid file: {rel}')
        seen.add(rel)
    for split, rel in items:
        target = dest / split / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / rel, target)
    print(f'Copied {len(items)} photos')

if __name__ == '__main__':
    main()
