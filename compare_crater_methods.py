"""Compare standard, tiled, and hybrid evaluation folders on the same validation set.

Example:
python compare_crater_methods.py \
  --standard results/baseline_conf_010 \
  --tiled results/tiled_conf_010 \
  --hybrid runs/crater/evaluation_hybrid_val

Reports fixed-threshold instance mask matching, NOT mAP.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def load_report(path: Path) -> tuple[dict, dict]:
    summary_file = path / 'summary.json'
    groups_file = path / 'metrics_by_group.csv'
    if not summary_file.is_file() or not groups_file.is_file():
        raise FileNotFoundError(f'Expected summary.json and metrics_by_group.csv inside {path}')
    summary = json.loads(summary_file.read_text())
    with groups_file.open(newline='', encoding='utf-8') as stream:
        groups = {(r['group_type'], r['group']): r for r in csv.DictReader(stream)}
    return summary, groups


def f1(precision, recall):
    if precision is None or recall is None or precision + recall == 0:
        return None
    return 2 * precision * recall / (precision + recall)


def fmt_pct(number):
    return f'{100 * number:.1f}%' if number is not None else 'n/a'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--standard', type=Path, required=True)
    parser.add_argument('--tiled', type=Path, required=True)
    parser.add_argument('--hybrid', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=Path('results/hybrid_comparison'))
    args = parser.parse_args()
    reports = {name: load_report(path) for name, path in (
        ('standard', args.standard), ('tiled', args.tiled), ('hybrid', args.hybrid))}
    summaries = {name: report[0] for name, report in reports.items()}
    for key in ('split', 'images_evaluated', 'ground_truth_instances', 'mask_match_iou_threshold'):
        values = {name: s.get(key) for name, s in summaries.items()}
        if len(set(values.values())) != 1:
            raise ValueError(f'Not directly comparable: {key} differs: {values}')
    confidences = {name: s.get('confidence_threshold') for name, s in summaries.items()}
    if len(set(confidences.values())) > 1:
        print('WARNING: full-image confidence thresholds differ:', confidences)
    print('NOTE: hybrid applies a separate, typically higher threshold to tiled candidates.')
    summary_rows = []
    group_rows = []
    group_names = [('size', 'small'), ('size', 'medium'), ('size', 'large'),
                   ('edge', 'interior'), ('edge', 'edge_touching'),
                   ('catalog_truncation', 'complete'),
                   ('catalog_truncation', 'truncated')]
    for method, (summary, groups) in reports.items():
        p = summary['precision_at_fixed_threshold']
        r = summary['recall_at_fixed_threshold']
        row = {'method': method, 'precision': p, 'recall': r,
               'f1': round(f1(p, r), 4) if f1(p, r) is not None else None,
               'predictions': summary['predicted_instances'],
               'matched': summary['matched_instances'],
               'false_positives': summary['false_positives'],
               'false_negatives': summary['false_negatives']}
        summary_rows.append(row)
        for group_type, group in group_names:
            data = groups.get((group_type, group))
            group_rows.append({'method': method, 'group_type': group_type,
                               'group': group, 'recall': data['recall'] if data else '',
                               'matched_gt': data['matched_gt'] if data else '',
                               'total_gt': data['total_gt'] if data else ''})
        print(f'{method:10s} precision {fmt_pct(p):>6s} | recall {fmt_pct(r):>6s} | '
              f'F1 {fmt_pct(row["f1"]):>6s} | FP {row["false_positives"]:>5d} | '
              f'small recall {fmt_pct(float(groups[("size", "small")]["recall"]))}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in [('comparison_summary.csv', summary_rows),
                           ('comparison_by_group.csv', group_rows)]:
        with (args.output_dir / filename).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print('Saved comparison tables in:', args.output_dir.resolve())


if __name__ == '__main__':
    main()
