"""Mechanical3D: provisional A/B/C triage from the sampled geometry audit.
No downloads, no changes to source data, no final train/val/test split.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def unique_index(rows, field):
    result = {}
    for row in rows:
        key = row[field]
        if not key or key in result:
            raise ValueError(f'Empty or duplicate {field}: {key}')
        result[key] = row
    return result


def number(row, key):
    try:
        v = float(row[key])
        return v if math.isfinite(v) else None
    except (TypeError, ValueError, KeyError):
        return None


def classify(row):
    n, ok, planned, support = (number(row, k) for k in
        ('sampled_frames', 'frames_ok', 'pairs_planned', 'pairs_support_ge_100'))
    error = number(row, 'median_pair_abs_rel')
    overlap = number(row, 'median_pair_common_valid_fraction')
    basic = str(row.get('basic_ok', '')).strip().lower() in ('true', '1')
    if (not basic or n != 17 or ok != n or planned != 24 or support is None
            or not 0 <= support <= planned or error is None or error < 0
            or overlap is None or not 0 <= overlap <= 1):
        return 'C', ['incomplete_or_invalid_audit']
    if support >= 18 and error <= .05 and overlap >= .70:
        return 'A', []
    if support >= 12 and error <= .10 and overlap >= .50:
        label, thresholds = 'B', (18, .05, .70)
    else:
        label, thresholds = 'C', (12, .10, .50)
    reasons = []
    if support < thresholds[0]: reasons.append('low_pair_support')
    if error > thresholds[1]: reasons.append('high_relative_error')
    if overlap < thresholds[2]: reasons.append('low_common_coverage')
    return label, reasons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    out = args.root / 'outputs'
    plan = json.loads((out/'uco3d_sequence_download_plan_v3.json').read_text(encoding='utf-8-sig'))
    samples = unique_index(plan['sequences'], 'sequence_id')
    audit = unique_index(read_csv(out/'uco3d_audit_sequences_all.csv'), 'sequence_id')
    if len(samples) != 292 or set(samples) != set(audit):
        raise RuntimeError('Audit IDs do not match the 292 sequences of V3.')
    required = {'sequence_id','category','super_category','basic_ok','sampled_frames','frames_ok',
                'pairs_planned','pairs_support_ge_100','median_pair_abs_rel','median_pair_common_valid_fraction'}
    if not required <= set(next(iter(audit.values()))):
        raise RuntimeError('Unexpected audit CSV schema.')
    result, groups, categories = [], defaultdict(list), defaultdict(Counter)
    for sid, sample in samples.items():
        row = audit[sid]
        if any(row[k] != sample[k] for k in ('category','super_category')):
            raise RuntimeError(f'Category mismatch: {sid}')
        label, reasons = classify(row)
        result.append(dict(row, quality_tier=label, review_reasons=';'.join(reasons)))
        groups[label].append(sid)
        categories[row['category']][label] += 1
    result.sort(key=lambda r:(r['quality_tier'],r['category'],r['sequence_id']))
    path = out/'uco3d_sequence_triage_v1.csv'
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(result[0]))
        w.writeheader(); w.writerows(result)
    report = {
        'status':'provisional_triage_not_training_approval',
        'source':'V3 plan and sampled geometry audit all',
        'thresholds':{'A':{'min_supported_pairs':18,'max_median_abs_rel':.05,'min_median_overlap':.70},
                      'B_or_better':{'min_supported_pairs':12,'max_median_abs_rel':.10,'min_median_overlap':.50}},
        'counts':{k:len(groups[k]) for k in 'ABC'},
        'sequence_ids':{k:sorted(groups[k]) for k in 'ABC'},
        'categories':{cat:{k:counts[k] for k in 'ABC'} for cat,counts in sorted(categories.items())},
        'caveats':'Heuristic thresholds, 17 sampled frames and 24 directional pairs per sequence; no metric accuracy, distortion or explicit occlusion validation. Do not delete or permanently reject C. A/B require actual per-frame and per-pair validation for MVS.'}
    jp = out/'uco3d_sequence_triage_v1.json'
    jp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print('MECHANICAL3D - PROVISIONAL SEQUENCE TRIAGE')
    print('Plan/audit IDs matched:',len(samples))
    print('A - priority:',len(groups['A']))
    print('B - conditional:',len(groups['B']))
    print('C - review:',len(groups['C']))
    print('\nCATEGORY                       A    B    C')
    for cat,counts in sorted(categories.items()):
        print(f'{cat:28s} {counts["A"]:4d} {counts["B"]:4d} {counts["C"]:4d}')
    print('\nREVIEW C:')
    for row in result:
        if row['quality_tier']=='C':
            print(row['category'],row['sequence_id'],row['review_reasons'])
    print('\nReports:',path,jp,sep='\n')
    print('No original data modified. No final split created.')

if __name__=='__main__':
    main()
