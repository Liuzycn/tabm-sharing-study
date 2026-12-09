import argparse
from collections import defaultdict
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import zipfile

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
from scipy.stats import t
from sklearn.metrics import roc_auc_score

from model import MASKS

METRIC_VERSION = '1.0'
CONTRAST_FAMILIES = {
    'E1_FIXED': 'Fixed',
    'E3_LR_CONFIRM': 'LR tuned',
    'E4_REG_CONFIRM': 'Reg tuned',
}
SUMMARY_FIELDS = (
    'experiment_family',
    'stage_role',
    'dataset_id',
    'mask',
    'candidate',
    'split',
    'metric',
)
REPORT = (
    '# Full CPU experiment evidence\n'
    '\n'
    'Completed {jobs} planned training entries, {runs} unique successful runs.\n'
    'Validation selected checkpoints and hyperparameters; '
    'only frozen final runs accessed test.\n'
    '\n'
    'Tables: analysis/. Figures A-C: figures/ (PNG and SVG). '
    'Source IDs are embedded in tables.\n'
    'Official baseline reference values are published per-seed upstream results, '
    'not invented paper averages.\n'
    'CPU FP32 reproduction differs from original A100 BF16 execution. '
    'Concurrent CPU wall times are not GPU cost estimates.\n'
    'Three-seed intervals are approximate; '
    'no equivalence claim follows from nonsignificance.\n'
    'Pilot and synthetic results are excluded. '
    'No practical-effect threshold was invented.\n'
    'The team retains responsibility for scientific interpretation '
    'and final course conclusions.\n'
)


def fingerprint(value):
    text = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def hashes_match(folder, hashes):
    folder = Path(folder)
    return all(
        (folder / name).is_file() and file_hash(folder / name) == digest
        for name, digest in hashes.items()
    )


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n'
    )
    temporary.replace(path)


def primary_key(task):
    return 'ensemble_rmse' if task == 'regression' else 'ensemble_accuracy'


def loss_keys(task):
    return (
        ('member_mse_mean', 'ensemble_mse')
        if task == 'regression'
        else ('member_nll_mean', 'ensemble_nll')
    )


def pick(rows, **conditions):
    return [
        row
        for row in rows
        if all(row[key] == value for key, value in conditions.items())
    ]


def compute_metrics(predictions, y, task, *, epsilon=1e-15, correlation_rtol=1e-12):
    p = np.asarray(predictions, dtype=np.float64)
    y = np.asarray(y)
    expected_ndim = 2 if task == 'regression' else 3
    if p.ndim != expected_ndim or y.shape != (len(p),) or min(p.shape) < 1:
        raise ValueError(
            'Expected aligned [N,K] regression or [N,K,C] probabilities and [N] labels'
        )
    if not (np.isfinite(p).all() and np.isfinite(y).all()):
        raise ValueError('Nonfinite predictions/labels')
    pairs = np.triu_indices(p.shape[1], 1)
    if task == 'regression':
        metrics, notes = regression_metrics(p, y, pairs, correlation_rtol)
    else:
        metrics, notes = classification_metrics(p, y, pairs, epsilon)
    return {
        name: None if value is None else float(value) for name, value in metrics.items()
    }, notes


def regression_metrics(p, y, pairs, correlation_rtol):
    k = p.shape[1]
    errors = p - y[:, None]
    ensemble_error = p.mean(axis=1) - y
    member_mse = np.square(errors).mean()
    ensemble_mse = np.square(ensemble_error).mean()
    ambiguity = np.square(p - p.mean(axis=1, keepdims=True)).mean()
    centered = errors - errors.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    tolerance = correlation_rtol * np.maximum(1.0, np.linalg.norm(errors, axis=0))
    valid = norms > tolerance
    valid_pairs = valid[pairs[0]] & valid[pairs[1]]
    a, b = pairs[0][valid_pairs], pairs[1][valid_pairs]
    corr = (centered[:, a] * centered[:, b]).sum(axis=0) / (norms[a] * norms[b])
    corr = np.clip(corr, -1, 1)
    has_corr = len(corr) > 0
    metrics = dict(
        ensemble_mse=ensemble_mse,
        ensemble_rmse=np.sqrt(ensemble_mse),
        ensemble_mae=np.abs(ensemble_error).mean(),
        member_mse_mean=member_mse,
        ambiguity=ambiguity,
        ensemble_gain=member_mse - ensemble_mse,
        ambiguity_identity_residual=ensemble_mse - (member_mse - ambiguity),
        residual_correlation_mean=float(corr.mean()) if has_corr else None,
        residual_correlation_median=float(np.median(corr)) if has_corr else None,
        residual_correlation_std=float(corr.std()) if has_corr else None,
        valid_pairs=len(corr),
        invalid_pairs=len(pairs[0]) - len(corr),
    )
    if not valid.all():
        reason = 'constant_or_near_constant_residual'
    elif k == 1:
        reason = 'no_member_pairs'
    else:
        reason = None
    notes = {
        'residual_correlation': dict(
            undefined_reason=reason,
            rtol=correlation_rtol,
            replication_unit='training_seed',
            pair_std_ddof=0,
        )
    }
    return metrics, notes


def classification_metrics(p, y, pairs, epsilon):
    n, k, c = p.shape
    bad = c < 2 or not np.issubdtype(y.dtype, np.integer) or y.min() < 0 or y.max() >= c
    bad = (
        bad
        or (p < 0).any()
        or (p > 1).any()
        or not np.allclose(p.sum(-1), 1, atol=1e-6)
    )
    if bad:
        raise ValueError('Invalid classification labels/probabilities')
    mean = p.mean(1)
    labels = p.argmax(-1)
    member_correct = labels == y[:, None]
    one_hot = np.eye(c)[y]
    member_true = np.take_along_axis(p, y[:, None, None], axis=-1).squeeze(-1)
    ensemble_true = mean[np.arange(n), y]
    member_nll = -np.log(np.clip(member_true, epsilon, 1)).mean()
    ensemble_nll = -np.log(np.clip(ensemble_true, epsilon, 1)).mean()
    accuracy = (mean.argmax(-1) == y).mean()
    binary = c == 2 and len(np.unique(y)) == 2
    metrics = dict(
        ensemble_accuracy=accuracy,
        member_accuracy_mean=member_correct.mean(),
        member_nll_mean=member_nll,
        ensemble_nll=ensemble_nll,
        disagreement=(labels[:, pairs[0]] != labels[:, pairs[1]]).mean()
        if k > 1
        else None,
        ensemble_brier=np.square(mean - one_hot).sum(-1).mean(),
        member_brier_mean=np.square(p - one_hot[:, None]).sum(-1).mean(),
        accuracy_gain=accuracy - member_correct.mean(),
        nll_gain=member_nll - ensemble_nll,
        roc_auc=float(roc_auc_score(y, mean[:, 1])) if binary else None,
    )
    clipped = int((member_true < epsilon).sum() + (ensemble_true < epsilon).sum())
    notes = dict(
        epsilon=epsilon,
        clipping_count=clipped,
        brier_definition='sum_over_full_class_vector',
    )
    if metrics['roc_auc'] is None:
        notes['roc_auc'] = (
            'single_class_split' if len(np.unique(y)) == 1 else 'binary_only_auxiliary'
        )
    if k == 1:
        notes['disagreement'] = 'no_member_pairs'
    return metrics, notes


def generalization_gaps(train_metrics, val_metrics, task):
    member, ensemble = loss_keys(task)
    return {
        'member_gap': val_metrics[member] - train_metrics[member],
        'ensemble_gap': val_metrics[ensemble] - train_metrics[ensemble],
    }


def paired_summary(a, b):
    if set(a) != set(b) or not a:
        raise ValueError('Paired comparisons require identical nonempty seed sets')
    seeds = sorted(a)
    delta = np.array([a[s] - b[s] for s in seeds], dtype=np.float64)
    mean = float(delta.mean())
    std = float(delta.std(ddof=1)) if len(delta) > 1 else None
    half = (
        float(t.ppf(0.975, len(delta) - 1) * std / np.sqrt(len(delta)))
        if std is not None
        else None
    )
    return {
        'seeds': seeds,
        'paired_differences': delta.tolist(),
        'n': len(delta),
        'mean': mean,
        'std_ddof1': std,
        'ci95': None if half is None else [mean - half, mean + half],
        'interval_note': (
            'paired t interval, small-sample approximation; '
            'nonsignificance is not equivalence'
        ),
    }


def write_table(path, rows, empty_fields=('run_id', 'status', 'reason')):
    fields = (
        list(dict.fromkeys(key for row in rows for key in row))
        if rows
        else empty_fields
    )
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, sort_keys=True)
                    if isinstance(v, (dict, list))
                    else v
                    for k, v in row.items()
                }
            )


def collect(config, jobs):
    rows, efficiency, verification, reproduction = [], [], [], []
    verified = set()
    for job in jobs:
        folder = Path(job['directory'])
        first = job['run_id'] not in verified
        if first:
            completion = json.loads((folder / 'completion.json').read_text())
            if not hashes_match(folder, completion['artifact_hashes']):
                raise ValueError(f'Artifact checksum mismatch: {folder}')
            runtime = json.loads((folder / 'runtime.json').read_text())
            counts = json.loads((folder / 'parameter_counts.json').read_text())
            efficiency.append(
                dict(
                    run_id=job['run_id'],
                    dataset_id=job['dataset_id'],
                    mask=job['mask'],
                    seed=job['seed'],
                    parameters=counts['total'],
                    best_epoch=runtime['best_epoch'],
                    global_steps=runtime['global_step'],
                    wall_seconds=completion['actual_wall_seconds'],
                    actual_gpu_seconds=0,
                    device='cpu',
                    precision='fp32',
                    peak_gpu_memory=None,
                    concurrent_cpu_workers=config['execution']['workers'],
                )
            )
        parts = ['train', 'validation'] + (
            [] if job['stage_role'] == 'screening' else ['test']
        )
        for part in parts:
            base = folder / 'test' if part == 'test' else folder
            metric = json.loads((base / f'metrics_{part}.json').read_text())
            if first:
                prediction_path = base / f'predictions_{part}.npz'
                if file_hash(prediction_path) != metric['prediction_hash']:
                    raise ValueError(f'Prediction checksum mismatch: {prediction_path}')
                with np.load(prediction_path, allow_pickle=False) as saved:
                    actual, _ = compute_metrics(
                        saved['member_prediction'],
                        saved['y_true'],
                        job['effective_config']['training']['task'],
                    )
                if actual != metric['metrics']:
                    raise ValueError(
                        f'Metric recomputation mismatch: {prediction_path}'
                    )
                verification.append(
                    dict(
                        run_id=job['run_id'],
                        split=part,
                        metrics_recomputed=True,
                        prediction_hash=metric['prediction_hash'],
                    )
                )
            primary = primary_key(metric['task'])
            row = dict(
                experiment_family=job['experiment_family'],
                stage_role=job['stage_role'],
                dataset_id=job['dataset_id'],
                mask=job['mask'],
                seed=job['seed'],
                candidate=json.dumps(job['candidate'], sort_keys=True),
                run_id=job['run_id'],
                split=part,
                metric=primary,
                value=metric['metrics'][primary],
                checkpoint_hash=metric['checkpoint_hash'],
                prediction_hash=metric['prediction_hash'],
                synthetic_test_only=job['synthetic_test_only'],
                **metric['metrics'],
            )
            rows.append(row)
            if job['experiment_family'] == 'E0_REPRO':
                official = job['effective_config']['official_config']
                key = 'rmse' if metric['task'] == 'regression' else 'accuracy'
                ref = official['reference']['metrics'][
                    'val' if part == 'validation' else part
                ][key]
                reproduction.append(
                    dict(
                        **{
                            k: row[k]
                            for k in ('dataset_id', 'mask', 'seed', 'split', 'run_id')
                        },
                        metric=key,
                        official_published_seed_result=ref,
                        local_cpu_reproduction=row['value'],
                        difference=row['value'] - ref,
                        reference_path=official['reference_path'],
                        note=(
                            'Official architecture/hyperparameters; '
                            'CPU FP32, final-only test; '
                            'not original A100 BF16 execution'
                        ),
                    )
                )
        verified.add(job['run_id'])
    return rows, efficiency, verification, reproduction, verified


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in SUMMARY_FIELDS)].append(row)
    summaries = []
    for key, group in groups.items():
        values = np.array([r['value'] for r in group])
        summaries.append(
            dict(
                zip(SUMMARY_FIELDS, key),
                n=len(values),
                mean=float(values.mean()),
                sample_std=float(values.std(ddof=1)) if len(values) > 1 else None,
                seeds=[r['seed'] for r in group],
                values=values.tolist(),
                run_ids=[r['run_id'] for r in group],
            )
        )
    return summaries


def paired_contrasts(config, rows):
    contrasts = []
    for family, dataset, part in product(
        CONTRAST_FAMILIES, config['datasets'], ('validation', 'test')
    ):
        group = pick(rows, experiment_family=family, dataset_id=dataset, split=part)
        a = {r['seed']: r['value'] for r in pick(group, mask='SSU')}
        b = {r['seed']: r['value'] for r in pick(group, mask='USS')}
        if a and b:
            direction = (
                'SSU minus USS; regression negative favors SSU, '
                'classification positive favors SSU'
            )
            contrasts.append(
                dict(
                    experiment_family=family,
                    dataset_id=dataset,
                    split=part,
                    direction=direction,
                    **paired_summary(a, b),
                )
            )
    return contrasts


def failed_attempts(run_root):
    failures = []
    for path in Path(run_root).glob('*/*/completion.json'):
        record = json.loads(path.read_text())
        if record['status'] != 'succeeded':
            failures.append(
                dict(
                    run_id=record['run_id'],
                    status=record['status'],
                    reason=record.get('error'),
                    actual_wall_seconds=record['actual_wall_seconds'],
                )
            )
    return failures


def dots(ax, x, values, mean, **style):
    ax.scatter(np.full(len(values), x), values, **style)
    ax.plot(x, mean, '_', color='black', markersize=16)


def save_figure(fig, path_stem, title):
    fig.suptitle(title)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(f'{path_stem}.{ext}', dpi=180)
    plt.close(fig)


def plot_figures(config, rows, contrasts, figures):
    datasets = list(config['datasets'])
    fixed = {
        d: pick(rows, experiment_family='E1_FIXED', dataset_id=d, split='test')
        for d in datasets
    }

    fig, axes = plt.subplots(
        1, len(datasets), figsize=(5 * len(datasets), 4), squeeze=False
    )
    for ax, dataset in zip(axes[0], datasets):
        for i, mask in enumerate(MASKS):
            values = [r['value'] for r in pick(fixed[dataset], mask=mask)]
            if values:
                dots(ax, i, values, np.mean(values), alpha=0.6, color='tab:blue')
        ax.set_xticks(range(8), MASKS, rotation=45)
        ax.set_title(dataset)
        ax.set_ylabel(
            'Test RMSE'
            if config['datasets'][dataset]['task_expected'] == 'regression'
            else 'Test accuracy'
        )
    save_figure(
        fig,
        figures / 'A_positions',
        'A: Fixed settings; dots are independent training seeds',
    )

    regressions = [
        d for d in datasets if config['datasets'][d]['task_expected'] == 'regression'
    ]
    if regressions:
        fig, axes = plt.subplots(
            1, len(regressions), figsize=(6 * len(regressions), 4), squeeze=False
        )
        for ax, dataset in zip(axes[0], regressions):
            masks = [m for m in MASKS if pick(fixed[dataset], mask=m)]
            parts = (
                ('member_mse_mean', 'Member MSE'),
                ('ambiguity', 'Ambiguity D'),
                ('ensemble_mse', 'Ensemble MSE'),
            )
            for j, (metric, label) in enumerate(parts):
                values = [
                    np.mean([r[metric] for r in pick(fixed[dataset], mask=mask)])
                    for mask in masks
                ]
                ax.bar(
                    np.arange(len(masks)) + (j - 1) * 0.25,
                    values,
                    width=0.25,
                    label=label,
                )
            ax.set_xticks(range(len(masks)), masks, rotation=45)
            ax.set_title(dataset)
            ax.set_ylabel('Official target scale squared')
            ax.legend(fontsize=8)
        save_figure(
            fig,
            figures / 'B_decomposition',
            'B: MSE identity decomposition; not a causal diversity claim',
        )

    fig, axes = plt.subplots(
        1, len(datasets), figsize=(5 * len(datasets), 4), squeeze=False
    )
    for ax, dataset in zip(axes[0], datasets):
        group = pick(contrasts, dataset_id=dataset, split='test')
        for i, row in enumerate(group):
            dots(ax, i, row['paired_differences'], row['mean'], alpha=0.7)
        ax.axhline(0, color='gray', linewidth=0.8)
        ax.set_xticks(
            range(len(group)),
            [CONTRAST_FAMILIES[r['experiment_family']] for r in group],
            rotation=20,
        )
        ax.set_title(dataset)
        ax.set_ylabel('Paired test difference: SSU - USS')
    save_figure(
        fig,
        figures / 'C_controls',
        'C: Confirmation seeds only; absolute scores in group_summary.csv',
    )


def analyze(config, jobs, output):
    output = Path(output)
    tables, figures = output / 'analysis', output / 'figures'
    tables.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    rows, efficiency, verification, reproduction, verified = collect(config, jobs)
    contrasts = paired_contrasts(config, rows)
    all_tables = {
        'run_level_metrics': rows,
        'group_summary': summarize(rows),
        'paired_primary_contrasts': contrasts,
        'reproduction_results': reproduction,
        'regularization_results': [
            r for r in rows if r['experiment_family'].startswith('E4')
        ],
        'diversity_decomposition': [r for r in rows if 'ambiguity' in r],
        'efficiency': efficiency,
        'failures_and_exclusions': failed_attempts(config['execution']['run_root']),
    }
    for name, table in all_tables.items():
        write_table(tables / f'{name}.csv', table)
    write_json(
        output / 'verification.json',
        dict(
            status='passed',
            predictions=verification,
            unique_training_runs=len(verified),
            raw_jobs=len(jobs),
            test_frozen_before_access=True,
        ),
    )
    plot_figures(config, rows, contrasts, figures)
    source = tables / 'run_level_metrics.csv'
    write_json(
        figures / 'provenance.json',
        dict(
            source_table=str(source),
            source_table_hash=file_hash(source),
            run_ids=sorted(verified),
            synthetic_test_only=config['execution']['synthetic_test_only'],
        ),
    )
    (output / 'report.md').write_text(REPORT.format(jobs=len(jobs), runs=len(verified)))
    write_evidence(config, output, tables, figures)


def write_evidence(config, output, tables, figures):
    names = (
        'report.md',
        'verification.json',
        'jobs.json',
        'frozen_evaluation.json',
        'evaluation_authorization.json',
        'test_access_log.jsonl',
    )
    files = [
        *tables.glob('*.csv'),
        *figures.glob('*'),
        *(output / name for name in names),
    ]
    evidence = {str(p.relative_to(output)): p for p in files}
    evidence['inputs/resolved.yaml'] = Path(config['execution']['config_path'])
    evidence['inputs/config.yaml'] = Path(config['execution']['protocol_path'])
    evidence['requirements.txt'] = Path(__file__).with_name('requirements.txt')
    evidence.update({f'source/{p.name}': p for p in Path(__file__).parent.glob('*.py')})
    write_json(
        output / 'evidence_hashes.json',
        {name: file_hash(p) for name, p in evidence.items()},
    )
    with zipfile.ZipFile(
        output / 'evidence_bundle.zip', 'w', compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for name, path in evidence.items():
            archive.write(path, name)
        archive.write(output / 'evidence_hashes.json', 'evidence_hashes.json')


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Print existing results without retraining or overwriting them.'
    )
    parser.add_argument(
        '--results', type=Path, default=Path(__file__).parent / 'reports/full'
    )
    args = parser.parse_args(argv)
    with (args.results / 'analysis/group_summary.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    print(
        'Fixed setting, test mean (RMSE: lower is better; accuracy: higher is better):'
    )
    for row in pick(rows, experiment_family='E1_FIXED', split='test'):
        print(
            f'{row["dataset_id"]:12s} {row["mask"]} '
            f'{row["metric"]:18s} {float(row["mean"]):.6f}'
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
