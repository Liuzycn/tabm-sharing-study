import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import importlib.metadata
from itertools import product
import json
import multiprocessing
from pathlib import Path
import platform
import shutil
import sys
import time
import uuid

import tomli
import torch
import yaml

from model import (
    MASKS,
    ROOT,
    UPSTREAM_SHA,
    canonical_model,
    make_model,
    parameter_counts,
    state_hash,
)
from train import TrainConfig, export_split, fit, prepare_trainval
from analysis import (
    analyze,
    file_hash,
    fingerprint,
    generalization_gaps,
    hashes_match,
    write_json,
)

FAMILIES = (
    'E0_REPRO',
    'E1_FIXED',
    'E3_LR_SCREEN',
    'E3_LR_CONFIRM',
    'E4_REG_SCREEN',
    'E4_REG_CONFIRM',
)
REG_MASKS = ('SSS', 'SSU', 'USS', 'UUU')
PREPROCESSING = Path('artifacts/preprocessing')
TUNED_KEYS = (
    'lr',
    'weight_decay',
    'batch_size',
    'max_epochs',
    'patience',
    'gradient_clipping_norm',
)
RUN_FILES = [
    'resolved_config.json',
    'best.pt',
    'last.pt',
    'runtime.json',
    'train_log.jsonl',
    'parameter_groups.json',
    'parameter_counts.json',
    'initial_state.json',
    'metrics_train.json',
    'metrics_validation.json',
    'predictions_train.npz',
    'predictions_validation.npz',
    'generalization_gaps.json',
]
TEST_FILES = ('metrics_test.json', 'predictions_test.npz', 'access.json')


def now():
    return datetime.now(timezone.utc).isoformat()


def load_config(path=None):
    path = Path(path) if path is not None else Path(__file__).with_name('config.yaml')
    config = yaml.safe_load(path.read_text())
    if (
        min(config['workers'], config['threads_per_worker'], *config['model'].values())
        < 1
    ):
        raise ValueError('Model size and CPU worker/thread counts must be positive')
    names = config['datasets']
    if (
        not names
        or not config['seeds']['confirmation']
        or not config['seeds']['screening']
    ):
        raise ValueError('Datasets and training seeds must be nonempty')
    config['source_config'] = str(path.resolve())
    config['datasets'] = {}
    config['training']['batch_size'] = {}
    for name in names:
        base = tomli.loads(
            (ROOT / f'paper/exp/tabm/{name}/0-evaluation/0.toml').read_text()
        )
        data_path = Path(__file__).parent / 'data' / name
        info = json.loads((data_path / 'info.json').read_text())
        config['datasets'][name] = dict(
            data_path=str(data_path),
            task_expected='regression'
            if info['task_type'] == 'regression'
            else 'classification',
            base_lr=base['optimizer']['lr'],
            base_dropout=base['model']['backbone']['dropout'],
            base_weight_decay=base['optimizer']['weight_decay'],
        )
        config['training']['batch_size'][name] = base['batch_size']
    confirm, screen = config['seeds']['confirmation'], config['seeds']['screening']
    regularized = [name for name in names if name in ('california', 'churn')]
    config['experiments'] = {
        'E0_REPRO': dict(
            models=['mlp', 'tabm', 'tabm_packed'], datasets=names, seeds=confirm
        ),
        'E1_FIXED': dict(masks=list(MASKS), datasets=names, seeds=confirm),
        'E3_LR_SCREEN': dict(
            masks=list(MASKS),
            datasets=names,
            seeds=screen,
            lr_factors=config['lr_factors'],
        ),
        'E3_LR_CONFIRM': dict(masks=['SSU', 'USS'], datasets=names, seeds=confirm),
        'E4_REG_SCREEN': dict(
            masks=list(REG_MASKS),
            datasets=regularized,
            seeds=screen,
            candidates=config['regularization'],
        ),
        'E4_REG_CONFIRM': dict(
            masks=list(REG_MASKS), datasets=regularized, seeds=confirm
        ),
    }
    return config


def stage_role(family):
    if family == 'E0_REPRO':
        return 'reproduction'
    if family.endswith('SCREEN'):
        return 'screening'
    return 'confirmation'


def plan(config):
    jobs = []
    for family, experiment in config['experiments'].items():
        masks = experiment.get('masks', experiment.get('models'))
        candidates = experiment.get('lr_factors', experiment.get('candidates', [None]))
        for dataset, mask, seed, candidate in product(
            experiment['datasets'], masks, experiment['seeds'], candidates
        ):
            ds = config['datasets'][dataset]
            training = {
                **config['training'],
                'batch_size': config['training']['batch_size'][dataset],
                'lr': ds['base_lr'],
                'dropout': ds['base_dropout'],
                'weight_decay': ds['base_weight_decay'],
            }
            if family == 'E3_LR_SCREEN':
                training['lr'] *= candidate
            elif family == 'E4_REG_SCREEN':
                training.update(
                    dropout=candidate['dropout'], weight_decay=candidate['weight_decay']
                )
            if family.endswith('CONFIRM'):
                training = None
            jobs.append(
                dict(
                    experiment_family=family,
                    stage_role=stage_role(family),
                    dataset_id=dataset,
                    mask=mask,
                    seed=seed,
                    candidate=candidate,
                    effective_config={'training': training},
                    run_id=None,
                )
            )
    return jobs


def prepare_config(config, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(config['threads_per_worker'])
    sources = {str(p): file_hash(p) for p in Path(__file__).parent.glob('*.py')}
    inputs = {**sources, config['source_config']: file_hash(config['source_config'])}
    config['initializations'], config['official_configs'] = {}, {}
    seeds = sorted({s for e in config['experiments'].values() for s in e['seeds']})
    for name, ds in config['datasets'].items():
        preprocessed = PREPROCESSING / name
        _, metadata = prepare_trainval(
            ds['data_path'], artifact_dir=preprocessed, reuse=preprocessed.exists()
        )
        files = {
            p.name: file_hash(p) for p in Path(ds['data_path']).iterdir() if p.is_file()
        }
        ds.update(
            preprocessing=metadata,
            preprocessing_hash=metadata['preprocessing_hash'],
            split_hash=fingerprint(files),
        )
        inputs.update({str(Path(ds['data_path']) / p): h for p, h in files.items()})
        for filename in ('preprocessor.pkl', 'metadata.json'):
            inputs[str(preprocessed / filename)] = file_hash(preprocessed / filename)
        for seed in seeds:
            model = canonical_model(
                metadata['n_num_features'],
                metadata['cat_cardinalities'],
                metadata['n_classes'],
                seed=seed,
                dropout=ds['base_dropout'],
                **config['model'],
            )
            path = output / 'inputs' / name / f'seed{seed}.pt'
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), path)
            config['initializations'][f'{name}/{seed}'] = dict(
                path=str(path), file_hash=file_hash(path), state_hash=state_hash(model)
            )
            inputs[str(path)] = file_hash(path)
    for job in plan(config):
        if job['experiment_family'] != 'E0_REPRO':
            continue
        name, variant, seed = job['dataset_id'], job['mask'], job['seed']
        path = (
            ROOT
            / f'paper/exp/{variant.replace("_", "-")}/{name}/0-evaluation/{seed}.toml'
        )
        reference = path.with_suffix('') / 'report.json'
        config['official_configs'][f'{name}/{variant}/{seed}'] = dict(
            path=str(path),
            file_hash=file_hash(path),
            config=tomli.loads(path.read_text()),
            reference_path=str(reference),
            reference=json.loads(reference.read_text()),
        )
        inputs[str(path)], inputs[str(reference)] = (
            file_hash(path),
            file_hash(reference),
        )
    for filename in (
        'paper/bin/model.py',
        'paper/lib/deep.py',
        'paper/lib/data.py',
        'paper/lib/metrics.py',
        'paper/lib/util.py',
        'LICENSE',
    ):
        inputs[str(ROOT / filename)] = file_hash(ROOT / filename)
    requirements = Path(__file__).with_name('requirements.txt')
    inputs[str(requirements)] = file_hash(requirements)
    packages = {
        p: importlib.metadata.version(p)
        for p in ('torch', 'numpy', 'scipy', 'scikit-learn', 'delu')
    }
    environment = dict(
        python=sys.version, platform=platform.platform(), packages=packages
    )
    protocol_hash = file_hash(config['source_config'])
    config['execution'] = dict(
        device='cpu',
        workers=config['workers'],
        threads_per_worker=config['threads_per_worker'],
        run_root=str(output / 'runs'),
        config_path=str(output / 'resolved.yaml'),
        protocol_path=config['source_config'],
        protocol_hash=protocol_hash,
        synthetic_test_only=False,
        input_hashes=inputs,
        environment=environment,
        provenance=dict(
            upstream_commit=UPSTREAM_SHA,
            project_commit_or_patch_hash=fingerprint(sources),
            environment_hash=fingerprint(environment),
            protocol_hash=protocol_hash,
        ),
    )
    Path(config['execution']['config_path']).write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    )
    return config


def build_spec(config, row, selected=None):
    ds = config['datasets'][row['dataset_id']]
    seed = row['seed']
    if selected is not None:
        spec = deepcopy(selected['effective_config'])
        spec['training']['seed'] = seed
        spec['initialization'] = config['initializations'][
            f'{row["dataset_id"]}/{seed}'
        ]
        return spec
    if row['experiment_family'] == 'E0_REPRO':
        official = config['official_configs'][
            f'{row["dataset_id"]}/{row["mask"]}/{seed}'
        ]
        c = official['config']
        model = deepcopy(c['model'])
        hyper = dict(
            lr=c['optimizer']['lr'],
            weight_decay=c['optimizer']['weight_decay'],
            batch_size=c['batch_size'],
            max_epochs=c['n_epochs'],
            patience=c['patience'],
            gradient_clipping_norm=c['gradient_clipping_norm'],
            share_training_batches=model.get('share_training_batches', True),
            rng_mode='official',
        )
        track, mask, init = 'official_cpu_reproduction', None, None
    else:
        c = row['effective_config']['training']
        official = None
        model = dict(
            k=config['model']['k'], width=config['model']['width'], dropout=c['dropout']
        )
        hyper = {key: c[key] for key in TUNED_KEYS}
        track, mask = 'controlled', row['mask']
        init = config['initializations'][f'{row["dataset_id"]}/{seed}']
    training = TrainConfig(
        seed=seed, task=ds['task_expected'], eval_batch_size=256, **hyper
    )
    return dict(
        dataset_id=row['dataset_id'],
        track=track,
        mask=mask,
        model=model,
        training=asdict(training),
        initialization=init,
        official_config=official,
        provenance={
            **config['execution']['provenance'],
            'split_hash': ds['split_hash'],
            'preprocessing_hash': ds['preprocessing_hash'],
        },
        threads=config['execution']['threads_per_worker'],
        device='cpu',
        synthetic_test_only=config['execution']['synthetic_test_only'],
    )


def failure_status(error):
    if isinstance(error, TimeoutError):
        return 'timed_out'
    if isinstance(error, KeyboardInterrupt):
        return 'interrupted'
    if isinstance(error, RuntimeError) and 'out of memory' in str(error).lower():
        return 'oom'
    return 'failed'


class Registry:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def successful_attempt(self, run_id):
        for path in sorted(self.root.glob(f'{run_id}/*/completion.json')):
            record = json.loads(path.read_text())
            if record['status'] == 'succeeded' and hashes_match(
                path.parent, record['artifact_hashes']
            ):
                return path.parent
        return None

    @contextmanager
    def attempt(self, config, *, required_artifacts, run_metadata=None):
        run_id = fingerprint(config)
        with (self.root / f'.{run_id}.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if self.successful_attempt(run_id) is not None:
                raise FileExistsError(f'Succeeded run is immutable: {run_id}')
            attempt_id = uuid.uuid4().hex[:12]
            directory = self.root / run_id / attempt_id
            directory.mkdir(parents=True)
            write_json(directory / 'resolved_config.json', config)
            record = dict(
                **(run_metadata or {}),
                run_id=run_id,
                attempt_id=attempt_id,
                status='running',
                started_at=now(),
                finished_at=None,
                actual_gpu_seconds=0,
            )
            write_json(directory / 'completion.json', record)
            start = time.monotonic()
            try:
                yield directory
                missing = [
                    name
                    for name in required_artifacts
                    if not (directory / name).is_file()
                ]
                if missing:
                    raise ValueError(f'Incomplete artifacts: {missing}')
                record['artifact_hashes'] = {
                    name: file_hash(directory / name) for name in required_artifacts
                }
                if run_metadata is not None:
                    record['artifacts']['checkpoint_hash'] = record['artifact_hashes'][
                        'best.pt'
                    ]
                record['status'] = 'succeeded'
            except BaseException as error:
                record.update(status=failure_status(error), error=repr(error))
                raise
            finally:
                elapsed = time.monotonic() - start
                record.update(
                    finished_at=now(), actual_gpu_seconds=0, actual_wall_seconds=elapsed
                )
                write_json(directory / 'completion.json', record)


def load_splits(config, spec, **access):
    name = spec['dataset_id']
    return prepare_trainval(
        config['datasets'][name]['data_path'],
        artifact_dir=PREPROCESSING / name,
        reuse=True,
        **access,
    )


def load_best(model, folder):
    model.load_state_dict(
        torch.load(Path(folder) / 'best.pt', weights_only=False)['model']
    )
    return model


def export(model, split, name, *, row, spec, meta, folder, output, **access):
    return export_split(
        model,
        split,
        output=output,
        split_name=name,
        task=spec['training']['task'],
        run_id=row['run_id'],
        dataset_id=spec['dataset_id'],
        checkpoint_path=Path(folder) / 'best.pt',
        preprocessing_hash=meta['preprocessing_hash'],
        target_mean=meta['mean'],
        target_std=meta['std'],
        batch_size=256,
        stage_role=row['stage_role'],
        synthetic_test_only=spec['synthetic_test_only'],
        **access,
    )


def train_job(config, row, resume):
    spec, run_id = row['effective_config'], row['run_id']
    torch.set_num_threads(spec['threads'])
    registry = Registry(config['execution']['run_root'])
    existing = registry.successful_attempt(run_id)
    if existing is not None:
        return dict(directory=str(existing), reused=True, run_id=run_id)
    previous = sorted(
        registry.root.glob(f'{run_id}/*/last.pt'), key=lambda p: p.stat().st_mtime
    )
    previous = previous[-1].parent if resume and previous else None
    splits, meta = load_splits(config, spec)
    controlled = spec['track'] == 'controlled'
    metadata = dict(
        experiment_family=row['experiment_family'],
        stage_role=row['stage_role'],
        dataset_id=spec['dataset_id'],
        seed=spec['training']['seed'],
        mask=spec['mask'],
        baseline_type=None if controlled else row['mask'],
        init_mode='cloned_base_weights' if controlled else 'official_delu_seed',
        config_hash=run_id,
        provenance=spec['provenance'],
        synthetic_test_only=spec['synthetic_test_only'],
        artifacts={
            'best_checkpoint': 'best.pt',
            'last_checkpoint': 'last.pt',
            'validation_metrics': 'metrics_validation.json',
            'validation_predictions': 'predictions_validation.npz',
            'completion_file': 'completion.json',
        },
        resumed_from=None if previous is None else str(previous),
    )
    with registry.attempt(
        spec, required_artifacts=RUN_FILES, run_metadata=metadata
    ) as folder:
        model = make_model(spec, meta)
        write_json(
            folder / 'initial_state.json',
            dict(
                state_hash=state_hash(model),
                source=spec['initialization'],
                rng_mode=spec['training']['rng_mode'],
            ),
        )
        write_json(folder / 'parameter_counts.json', parameter_counts(model))
        if previous is not None:
            for name in ('last.pt', 'best.pt', 'train_log.jsonl'):
                if (previous / name).exists():
                    shutil.copy2(previous / name, folder / name)
        runtime = fit(
            model,
            splits,
            TrainConfig(**spec['training']),
            folder,
            resume=previous is not None,
            target_mean=meta['mean'],
            target_std=meta['std'],
            synthetic_test_only=spec['synthetic_test_only'],
        )
        load_best(model, folder)
        records = {
            part: export(
                model,
                splits[part],
                name,
                row=row,
                spec=spec,
                meta=meta,
                folder=folder,
                output=folder,
            )
            for part, name in (('train', 'train'), ('val', 'validation'))
        }
        write_json(
            folder / 'generalization_gaps.json',
            generalization_gaps(
                records['train']['metrics'],
                records['val']['metrics'],
                spec['training']['task'],
            ),
        )
    return dict(
        directory=str(folder),
        reused=False,
        run_id=run_id,
        best_epoch=runtime['best_epoch'],
        validation_score=runtime['best_score'],
    )


def select_candidates(rows):
    selected = {}
    for row in rows:
        runtime = json.loads((Path(row['directory']) / 'runtime.json').read_text())
        candidate = dict(
            job_id=row['job_id'],
            run_id=row['run_id'],
            candidate=row['candidate'],
            validation_score=runtime['best_score'],
            effective_config=row['effective_config'],
        )
        group = selected.setdefault(
            f'{row["dataset_id"]}/{row["mask"]}', dict(candidates=[], selected=None)
        )
        group['candidates'].append(candidate)
        if (
            group['selected'] is None
            or candidate['validation_score'] > group['selected']['validation_score']
        ):
            group['selected'] = candidate
    return selected


def evaluate_job(config, row, frozen_path):
    spec, run_id = row['effective_config'], row['run_id']
    torch.set_num_threads(spec['threads'])
    frozen = json.loads(Path(frozen_path).read_text())
    freeze_hash = file_hash(frozen_path)
    folder = Path(row['directory'])
    output = folder / 'test'
    receipt = output / 'evaluation.json'
    if receipt.exists():
        prior = json.loads(receipt.read_text())
        if prior['freeze_hash'] == freeze_hash and hashes_match(
            output, prior['artifact_hashes']
        ):
            return dict(run_id=run_id, directory=str(output), reused=True)
        raise ValueError('Existing test artifacts do not match the frozen evaluation')
    start = time.monotonic()
    access = dict(frozen=frozen_path, manifest_hash=frozen['manifest_hash'])
    splits, meta = load_splits(config, spec, parts=('test',), run_id=run_id, **access)
    model = load_best(make_model(spec, meta), folder)
    output.mkdir(exist_ok=True)
    write_json(
        output / 'access.json',
        dict(
            run_id=run_id,
            accessed_at=now(),
            purpose='final frozen evaluation',
            stage_role=row['stage_role'],
            freeze_hash=freeze_hash,
            checkpoint_hash=file_hash(folder / 'best.pt'),
        ),
    )
    export(
        model,
        splits['test'],
        'test',
        row=row,
        spec=spec,
        meta=meta,
        folder=folder,
        output=output,
        **access,
    )
    write_json(
        receipt,
        dict(
            run_id=run_id,
            freeze_hash=freeze_hash,
            status='succeeded',
            artifact_hashes={n: file_hash(output / n) for n in TEST_FILES},
            actual_gpu_seconds=0,
            actual_wall_seconds=time.monotonic() - start,
        ),
    )
    return dict(run_id=run_id, directory=str(output), reused=False)


def set_spec(row, spec):
    row['effective_config'] = spec
    row['run_id'] = row['config_hash'] = fingerprint(spec)


def freeze_for_test(output, jobs, selections, protocol_hash):
    final_rows = {r['run_id']: r for r in jobs if r['stage_role'] != 'screening'}
    payload = dict(
        jobs=[{k: v for k, v in row.items() if k != 'reused'} for row in jobs],
        selections=selections,
        protocol_hash=protocol_hash,
    )
    manifest_hash = fingerprint(payload)
    approval_path = output / 'evaluation_authorization.json'
    write_json(
        approval_path,
        dict(
            allow_test_evaluation=True,
            manifest_hash=manifest_hash,
            approved_by='explicit experiment.py run invocation',
            authorization_mode=(
                'local run command; configuration frozen before final test'
            ),
        ),
    )
    frozen = dict(
        frozen_payload=payload,
        manifest_hash=manifest_hash,
        approval_file=str(approval_path),
        approval_hash=file_hash(approval_path),
        run_ids=list(final_rows),
    )
    frozen_path = output / 'frozen_evaluation.json'
    if frozen_path.exists() and json.loads(frozen_path.read_text()) != frozen:
        raise ValueError('An existing evaluation freeze differs; do not overwrite it')
    write_json(frozen_path, frozen)
    return frozen_path, final_rows


def execute(config, output, *, resume=False, dry_run=False):
    settings = config['execution']
    if (
        settings['device'] != 'cpu'
        or settings['workers'] < 1
        or settings['threads_per_worker'] < 1
    ):
        raise ValueError(
            'This execution profile supports positive CPU worker/thread counts'
        )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    jobs = plan(config)
    for row in jobs:
        row['job_id'] = fingerprint(
            {
                k: row[k]
                for k in (
                    'experiment_family',
                    'dataset_id',
                    'mask',
                    'seed',
                    'candidate',
                )
            }
        )
        row['synthetic_test_only'] = settings['synthetic_test_only']
        row['status'] = 'planned'
        if row['effective_config']['training'] is not None:
            set_spec(row, build_spec(config, row))
    if dry_run:
        write_json(output / 'plan.json', jobs)
        return dict(
            training_jobs=len(jobs),
            resolved_unique=len({r['run_id'] for r in jobs if r['run_id']}),
            dry_run=True,
        )
    drift = [p for p, h in settings['input_hashes'].items() if file_hash(p) != h]
    if drift:
        raise ValueError(f'Frozen inputs changed: {drift}')
    status = dict(
        status='running',
        started_at=now(),
        raw_training_jobs=len(jobs),
        finished_training_jobs=0,
        stage='training',
        device='cpu',
        actual_gpu_seconds=0,
        synthetic_test_only=settings['synthetic_test_only'],
    )
    start = time.monotonic()

    def save_status(with_jobs=False):
        write_json(output / 'status.json', status)
        if with_jobs:
            write_json(output / 'jobs.json', jobs)

    with (output / '.pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with ProcessPoolExecutor(
                max_workers=settings['workers'],
                mp_context=multiprocessing.get_context('spawn'),
            ) as pool:
                selections = {}
                for family in FAMILIES:
                    group = [r for r in jobs if r['experiment_family'] == family]
                    if not group:
                        continue
                    if family.endswith('CONFIRM'):
                        chosen = selections[family.replace('CONFIRM', 'SCREEN')]
                        for row in group:
                            set_spec(
                                row,
                                build_spec(
                                    config,
                                    row,
                                    chosen[f'{row["dataset_id"]}/{row["mask"]}'][
                                        'selected'
                                    ],
                                ),
                            )
                    unique = {r['run_id']: r for r in group}
                    status.update(family=family, family_unique_jobs=len(unique))
                    save_status(with_jobs=True)
                    futures = [
                        pool.submit(train_job, config, row, resume)
                        for row in unique.values()
                    ]
                    for future in as_completed(futures):
                        result = future.result()
                        for row in group:
                            if row['run_id'] == result['run_id']:
                                row.update(
                                    directory=result['directory'],
                                    status='succeeded',
                                    reused=result['reused'],
                                )
                        status['finished_training_jobs'] = sum(
                            r['status'] == 'succeeded' for r in jobs
                        )
                        status['elapsed_wall_seconds'] = time.monotonic() - start
                        save_status(with_jobs=True)
                        print(
                            json.dumps({**status, 'completed_run': result['run_id']}),
                            flush=True,
                        )
                    if family.endswith('SCREEN'):
                        selections[family] = select_candidates(group)
                        write_json(
                            output / f'{family.lower()}_selected.json',
                            selections[family],
                        )
                frozen_path, final_rows = freeze_for_test(
                    output, jobs, selections, settings['protocol_hash']
                )
                status.update(
                    stage='test_evaluation',
                    unique_training_jobs=len({r['run_id'] for r in jobs}),
                    final_test_jobs=len(final_rows),
                    finished_test_jobs=0,
                )
                save_status()
                evaluated = []
                futures = [
                    pool.submit(evaluate_job, config, row, str(frozen_path))
                    for row in final_rows.values()
                ]
                for future in as_completed(futures):
                    evaluated.append(future.result())
                    status['finished_test_jobs'] = len(evaluated)
                    save_status()
            accesses = [
                json.loads((Path(r['directory']) / 'access.json').read_text())
                for r in evaluated
            ]
            (output / 'test_access_log.jsonl').write_text(
                ''.join(json.dumps(a) + '\n' for a in accesses)
            )
            analyze(config, jobs, output)
            status.update(status='succeeded', stage='complete')
        finally:
            status['elapsed_wall_seconds'] = time.monotonic() - start
            if status['status'] == 'running':
                status['status'] = 'incomplete'
            save_status()
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "TabM sharing-location study: 'plan' only prints the plan, 'run' trains."
        )
    )
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('plan', 'run'):
        command = commands.add_parser(name)
        command.add_argument(
            '--config', type=Path, default=Path(__file__).with_name('config.yaml')
        )
        command.add_argument('--dataset', choices=['california', 'diamond', 'churn'])
        command.add_argument('--mask', choices=MASKS)
        command.add_argument('--seed', type=int)
        if name == 'run':
            command.add_argument('--output', type=Path, required=True)
            command.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    single = [args.dataset is not None, args.mask is not None, args.seed is not None]
    if any(single) and not all(single):
        parser.error('a single run needs --dataset, --mask and --seed together')
    if args.command == 'run' and args.resume:
        if any(single):
            parser.error(
                '--resume uses the saved config; do not pass --dataset/--mask/--seed'
            )
        config = yaml.safe_load((args.output / 'resolved.yaml').read_text())
        if Path(config['source_config']).resolve() != args.config.resolve():
            parser.error('--config differs from the config of the run being resumed')
    else:
        config = load_config(args.config)
        if all(single):
            config['datasets'] = {args.dataset: config['datasets'][args.dataset]}
            config['experiments'] = {
                'E1_FIXED': dict(
                    datasets=[args.dataset], masks=[args.mask], seeds=[args.seed]
                )
            }
        if args.command == 'plan':
            jobs = plan(config)
            print(
                json.dumps(
                    dict(
                        training_jobs=len(jobs),
                        families=dict(Counter(j['experiment_family'] for j in jobs)),
                        training_executed=False,
                    ),
                    indent=2,
                )
            )
            return 0
        if args.output.exists() and any(args.output.iterdir()):
            raise FileExistsError(
                'output directory is not empty; choose a new directory or pass --resume'
            )
        config = prepare_config(config, args.output)
    result = execute(config, args.output, resume=args.resume)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
