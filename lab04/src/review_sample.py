"""Independent assistant audit of the existing 50-row Adult worksheet."""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re

import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results'
DICTIONARY = 'https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.names'


def main():
    worksheet = OUT/'review_50.csv'
    original_bytes = worksheet.read_bytes()
    sample = pd.read_csv(worksheet, dtype=str, keep_default_na=False)
    assert len(sample) == 50 and sample.row_id.is_unique
    config = yaml.safe_load((OUT/'config.yaml').read_text())
    response = requests.get(DICTIONARY, timeout=30)
    response.raise_for_status()
    dictionary = response.text
    numeric = [c for c, t in config['schema'].items() if t == 'integer']
    domains = {}
    for column, categories in config['allowed_categories'].items():
        if column == 'income':
            domains[column] = {'<=50K', '>50K'}
            assert '>50K, <=50K.' in dictionary
        else:
            match = re.search(r'^'+re.escape(column)+r': (.+)\.$', dictionary, re.M)
            assert match, column
            domains[column] = {v.strip() for v in match.group(1).split(',')}
        assert domains[column] == set(categories)-{'?'}, column
    # Read the already-cached original ARFF directly: no OpenML download,
    # preprocessing or changes to its cache.
    cache = next((ROOT.parent/'data/openml').rglob('1595261.gz'))
    columns = []
    with gzip.open(cache, 'rt', encoding='utf-8') as stream:
        for line in stream:
            if line.lower().startswith('@attribute'):
                name = line.split()[1]
                columns.append('income' if name == 'class' else name)
            if line.strip().lower() == '@data':
                break
        raw = pd.read_csv(stream, names=columns, dtype=str, skipinitialspace=True, keep_default_na=False)
    assert raw.shape == (48842, 15)
    # The dictionary does not enumerate numeric education codes. Verify the
    # pairing independently against the complete original source table.
    mapping = raw.groupby('education')['education-num'].agg(lambda s: sorted(set(s)))
    assert mapping.map(len).eq(1).all()
    education_codes = {label: int(values[0]) for label, values in mapping.items()}
    missing_columns = {'workclass','occupation','native-country'}
    def normalized(value): return '' if value in {'', '?'} else value.strip()
    results = []
    for row in sample.to_dict('records'):
        issues, notes = [], []
        source = raw.loc[int(row['row_id'])]
        source_match = all(normalized(row[c]) == normalized(source[c]) for c in columns)
        if not source_match: issues.append('source record differs')
        type_ok = all(re.fullmatch(r'\d+', row[c]) is not None for c in numeric)
        if not type_ok: issues.append('non-integer numeric field')
        missing = [c for c in columns if normalized(row[c]) == '']
        missing_ok = set(missing) <= missing_columns
        if not missing_ok: issues.append('missing required field')
        category_ok = all(normalized(row[c]) in domains[c] for c in domains if normalized(row[c]))
        if not category_ok: issues.append('category outside dictionary')
        ranges_ok = type_ok and all(lo <= int(row[c]) <= hi for c,(lo,hi) in config['ranges'].items())
        if not ranges_ok: issues.append('manual numeric range violation')
        weight_ok = type_ok and int(row['fnlwgt']) > 1
        if not weight_ok: issues.append('fnlwgt violates source extraction condition >1')
        education_ok = type_ok and int(row['education-num']) == education_codes.get(row['education'])
        if not education_ok: issues.append('education/code mismatch')
        if missing: notes.append('Allowed missing: '+', '.join(missing)+'.')
        if type_ok and (int(row['hours-per-week']) < 10 or int(row['hours-per-week']) > 80):
            notes.append(f"{row['hours-per-week']} hours/week is unusual but inside 1–99.")
        if row['relationship'] == 'Own-child' and row['marital-status'].startswith('Married'):
            notes.append('Own-child is a household relationship; marriage is not a dictionary contradiction.')
        if row['relationship'] == 'Own-child' and int(row['age']) >= 30:
            notes.append('Own-child has no child-age restriction in this dictionary.')
        notes.append(f"Education {row['education']} matches code {row['education-num']}.")
        results.append(dict(row_id=int(row['row_id']), status='flagged' if issues else 'pass',
                            source_row_match=source_match, integer_types=type_ok,
                            dictionary_categories=category_ok, manual_ranges=ranges_ok,
                            missing_policy=missing_ok, positive_source_weight=weight_ok,
                            education_code_match=education_ok, missing_fields='; '.join(missing),
                            issues='; '.join(issues), notes=' '.join(notes)))
    table = pd.DataFrame(results)
    table.to_csv(OUT/'review_50_audit.csv', index=False)
    summary = dict(reviewer='AI assistant', method='Independent row-by-row source/dictionary audit plus contextual inspection',
                   dictionary_url=DICTIONARY, dictionary_sha256=hashlib.sha256(response.content).hexdigest(),
                   worksheet_sha256=hashlib.sha256(original_bytes).hexdigest(),
                   source_cache_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),
                   rows=len(table), status_counts=table.status.value_counts().to_dict(),
                   rows_with_allowed_missing=int(table.missing_fields.ne('').sum()),
                   missing_row_ids=table.loc[table.missing_fields.ne(''),'row_id'].tolist(),
                   numeric_ranges_source='Lab 04 manual and saved config.yaml',
                   education_code_reference=education_codes,
                   education_code_reference_source='unique education/code pairs in complete cached OpenML Adult v2; not enumerated in adult.names',
                   limitations='Checks recorded values, source consistency and declared constraints; does not establish true income, identity or real-life correctness. This assistant audit does not replace human-review provenance.')
    (OUT/'review_50_audit.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    assert worksheet.read_bytes() == original_bytes
    print(json.dumps(summary, indent=2))


if __name__ == '__main__': main()
