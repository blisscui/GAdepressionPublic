"""
Loads trial records and BDI-II scores for each participant.
"""
import os
import re
import csv
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from .constants import (
    DATA_ROOT, normalize_emotion_name, METRICS,
    classify_severity, classify_group
)
from .bdi_parser import load_bdi
from .statistical_utils import calculate_metric


@dataclass
class SubjectData:
    """Container for a single subject's data."""
    id: str
    bdi_score: Optional[int] = None
    bdi_severity: Optional[str] = None
    group: Optional[str] = None
    bdi_answers: Optional[dict] = None
    trial_records: List[dict] = field(default_factory=list)
    
    def get_generation_values(self, emotion: str) -> List[float]:
        """Get shapeVals_mean values for an emotion, sorted by generation."""
        trials = [t for t in self.trial_records 
                  if normalize_emotion_name(t['testName']) == emotion]
        if not trials:
            return []
        sorted_trials = sorted(trials, key=lambda t: t['generation_col'])
        return [t['shapeVals_mean'] for t in sorted_trials]
    
    def get_metric(self, emotion: str, metric: str) -> Optional[float]:
        """Calculate a specific metric for an emotion."""
        values = self.get_generation_values(emotion)
        if len(values) < 2:
            return None
        return calculate_metric(values, metric)
    
    def get_all_metrics(self, emotion: str) -> Optional[dict]:
        """Calculate all metrics for an emotion."""
        values = self.get_generation_values(emotion)
        if len(values) < 2:
            return None
        return {m: calculate_metric(values, m) for m in METRICS}


def parse_trial_records_csv(filepath: str) -> List[dict]:
    """Parse a trial_records CSV file into a list of dicts."""
    records = []
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                record = {
                    'emotion_row': int(row.get('emotion_row', 0)),
                    'generation_col': int(row.get('generation_col', 0)),
                    'testName': row.get('testName', '').strip(),
                    'shapeVals_mean': float(row.get('shapeVals_mean', 0)),
                    'texVals_mean': float(row.get('texVals_mean', 0)),
                }
                records.append(record)
            except (ValueError, KeyError) as e:
                continue
    return records


def discover_subject_folders(data_root: str = None) -> Dict[str, str]:
    """
    Discover subject data folders.
    Returns: {subject_id: folder_path}
    """
    if data_root is None:
        data_root = DATA_ROOT
    
    subjects = {}
    if not os.path.exists(data_root):
        raise FileNotFoundError(f"Data root not found: {data_root}")
    
    for folder_name in os.listdir(data_root):
        folder_path = os.path.join(data_root, folder_name)
        if not os.path.isdir(folder_path):
            continue
        
        match = re.match(r'(S)(\d+)$', folder_name)
        if match:
            subject_id = f"S{int(match.group(2)):02d}"
            subjects[subject_id] = folder_path
    
    return subjects


def find_trial_records_file(folder_path: str) -> Optional[str]:
    """Find the trial_records CSV file in a subject folder."""
    for fname in os.listdir(folder_path):
        if fname.endswith('_trial_records.csv'):
            return os.path.join(folder_path, fname)
    return None


def load_all_subjects(data_root: str = None, bdi_path: str = None) -> Dict[str, SubjectData]:
    """
    Load all subject data: trial records + BDI scores.
    
    Returns:
        dict: {subject_id: SubjectData}
    """
    # Load BDI profiles
    bdi_profiles = load_bdi(bdi_path)
    
    # Discover subject folders
    subject_folders = discover_subject_folders(data_root)
    
    subjects = {}
    
    for subject_id, folder_path in sorted(subject_folders.items()):
        # Find and parse trial records
        trial_file = find_trial_records_file(folder_path)
        if trial_file is None:
            print(f"  Warning: No trial records found for {subject_id}")
            continue
        
        trial_records = parse_trial_records_csv(trial_file)
        if not trial_records:
            print(f"  Warning: Empty trial records for {subject_id}")
            continue
        
        # Create subject
        subj = SubjectData(id=subject_id, trial_records=trial_records)
        
        # Join with BDI data
        bdi = bdi_profiles.get(subject_id)
        if bdi:
            subj.bdi_score = bdi['total_score']
            subj.bdi_severity = bdi['severity']
            subj.group = bdi['group']
            subj.bdi_answers = bdi['answers']
        else:
            print(f"  Warning: No BDI data for {subject_id}")
        
        subjects[subject_id] = subj
    
    print(f"Loaded {len(subjects)} subjects ({sum(1 for s in subjects.values() if s.bdi_score is not None)} with BDI data)")
    
    # Print group distribution
    low_risk = sum(1 for s in subjects.values() if s.group == 'Low Risk')
    at_risk = sum(1 for s in subjects.values() if s.group == 'At Risk')
    print(f"  Low Risk (BDI < 14): {low_risk}")
    print(f"  At Risk (BDI >= 14): {at_risk}")
    
    return subjects
