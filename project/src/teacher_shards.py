"""Identity and coverage checks for the one fixed MERT extraction."""
import hashlib
import json


def manifest_identity(frame):
    rows = [[int(r.track_id), str(r.genre), str(r.split), int(r.artist_id)]
            for r in frame.sort_values('track_id').itertuples()]
    return hashlib.sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()


def validate_catalog(catalog, frame):
    if catalog['manifest_identity_sha256'] != manifest_identity(frame):
        raise ValueError('Canonical manifest identity mismatch')
    expected = set(frame.loc[frame.split.isin(['training', 'validation']), 'track_id'].astype(int))
    seen = []
    parts = {p['id']: p for p in catalog['parts']}
    if len(parts) != len(catalog['parts']) or len(set(catalog['extract_ids'])) != len(catalog['extract_ids']):
        raise ValueError('Duplicate part ID')
    for name in catalog['extract_ids']:
        part = parts[name]
        if part['split'] not in ['training', 'validation']:
            raise ValueError('Test/excluded/metadata extraction is forbidden')
        ids = part['track_ids']
        actual = frame.loc[frame.track_id.isin(ids)]
        if len(actual) != len(ids) or not actual.split.eq(part['split']).all():
            raise ValueError('Shard track IDs or split mismatch')
        seen.extend(ids)
    if len(seen) != len(set(seen)) or set(seen) != expected:
        raise ValueError('Missing or duplicated train/validation tracks')
    return parts
