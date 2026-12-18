"""
Loads BDI-II item scores from data/bdi_items.csv.
"""
import csv
from .constants import BDI_PATH, classify_severity, classify_group


def load_bdi(path=None):
    """Return {subject_id: {'id', 'total_score', 'severity', 'group', 'answers'}}."""
    profiles = {}
    with open(path or BDI_PATH, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            sid = row['subject_id']
            answers = {q: {'score': int(row[f'item_{q}'])} for q in range(1, 22)}
            total = sum(a['score'] for a in answers.values())
            assert total == int(row['bdi_total']), sid
            profiles[sid] = {'id': sid, 'total_score': total, 'severity': classify_severity(total),
                             'group': classify_group(total), 'answers': answers}
    return profiles
