from dataclasses import asdict, dataclass
import io
import json
import math
from pathlib import Path
import pickle
import random
import time

import numpy as np
from sklearn.preprocessing import OrdinalEncoder, QuantileTransformer, StandardScaler
import torch
from torch.nn import functional as F

from model import optimizer_groups, reset_training_rng
from analysis import (
    METRIC_VERSION,
    compute_metrics,
    file_hash,
    fingerprint,
    loss_keys,
    primary_key,
    write_json,
)


def require_test_access(frozen_path, expected_manifest_hash, *, run_id=None):
    if frozen_path is None:
        raise PermissionError('Test evaluation requires an approved frozen manifest')
    frozen = json.loads(Path(frozen_path).read_text())
    approval_path = Path(frozen['approval_file'])
    approval = json.loads(approval_path.read_text())
    ok = frozen['manifest_hash'] == expected_manifest_hash and frozen[
        'approval_hash'
    ] == file_hash(approval_path)
    ok = (
        ok
        and approval.get('allow_test_evaluation') is True
        and approval.get('manifest_hash') == expected_manifest_hash
    )
    ok = (
        ok
        and bool(approval.get('approved_by'))
        and (run_id is None or run_id in frozen['run_ids'])
    )
    if not ok:
        raise PermissionError(
            'Frozen manifest / human approval / run membership mismatch'
        )
    return file_hash(frozen_path)


@dataclass
class Split:
    x_num: torch.Tensor | None
    x_cat: torch.Tensor | None
    y: torch.Tensor
    sample_id: np.ndarray

    def batch(self, indices):
        x_num = None if self.x_num is None else self.x_num[indices]
        x_cat = None if self.x_cat is None else self.x_cat[indices]
        return x_num, x_cat

    def original_y(self, task, mean=0.0, std=1.0):
        y = self.y.cpu().numpy()
        return y * std + mean if task == 'regression' else y


def non_constant(values):
    return np.array([len(np.unique(column)) > 1 for column in values.T])


class Preprocessor:
    def __init__(self, policy='noisy-quantile', seed=0):
        if policy not in ('noisy-quantile', 'standard', None):
            raise ValueError(f'Unsupported numerical preprocessing: {policy}')
        self.policy, self.seed = policy, seed
        self.num = self.cat = None
        self.num_mask = self.bin_mask = None
        self.cat_cardinalities = []
        self.fit_split = 'train'

    def fit(self, train):
        if 'x_num' in train:
            values = train['x_num']
            if self.policy == 'noisy-quantile':
                self.num = QuantileTransformer(
                    n_quantiles=max(min(len(values) // 30, 1000), 10),
                    output_distribution='normal',
                    subsample=1_000_000_000,
                    random_state=self.seed,
                )
                noise = (
                    np.random.RandomState(self.seed)
                    .normal(0, 1e-5, values.shape)
                    .astype(values.dtype)
                )
                self.num.fit(values + noise)
            elif self.policy == 'standard':
                self.num = StandardScaler().fit(values)
            transformed = values if self.num is None else self.num.transform(values)
            self.num_mask = non_constant(np.nan_to_num(transformed))
        if 'x_cat' in train:
            self.cat = OrdinalEncoder(
                handle_unknown='use_encoded_value', unknown_value=-1, dtype='int64'
            ).fit(train['x_cat'])
            self.cat_cardinalities = [len(c) for c in self.cat.categories_]
        if 'x_bin' in train:
            self.bin_mask = non_constant(train['x_bin'])
            self.cat_cardinalities += [2] * int(self.bin_mask.sum())
        return self

    def transform(self, raw):
        result = {}
        if 'x_num' in raw:
            values = (
                raw['x_num'] if self.num is None else self.num.transform(raw['x_num'])
            )
            result['x_num'] = np.nan_to_num(values)[:, self.num_mask].astype(np.float32)
        if 'x_cat' in raw:
            values = self.cat.transform(raw['x_cat'])
            for j, categories in enumerate(self.cat.categories_):
                values[values[:, j] == -1, j] = len(categories)
            result['x_cat'] = values
        if 'x_bin' in raw:
            binary = raw['x_bin'][:, self.bin_mask].astype(np.int64)
            result['x_cat'] = (
                np.column_stack([result['x_cat'], binary])
                if 'x_cat' in result
                else binary
            )
        return result


class SavedPreprocessor(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'tabm_study.data' and name == 'Preprocessor':
            return Preprocessor
        return super().find_class(module, name)


def load_raw(
    directory, splits=('train', 'val'), *, frozen=None, manifest_hash=None, run_id=None
):
    if set(splits) - {'train', 'val', 'test'}:
        raise ValueError('Unknown split')
    if 'test' in splits:
        require_test_access(frozen, manifest_hash, run_id=run_id)
    directory = Path(directory)
    keys = [
        key
        for key in ('X_num', 'X_cat', 'X_bin', 'Y')
        if (directory / f'{key}_train.npy').is_file()
    ]
    result = {
        split: {
            key.lower(): np.load(directory / f'{key}_{split}.npy', allow_pickle=False)
            for key in keys
        }
        for split in splits
    }
    for split, arrays in result.items():
        n = len(arrays['y'])
        if n == 0 or any(len(a) != n for a in arrays.values()):
            raise ValueError(f'Empty/misaligned split: {split}')
        for key, value in arrays.items():
            if value.dtype.kind in 'fi' and not np.isfinite(value).all():
                raise ValueError(
                    f'Nonfinite raw data: {split}/{key}; '
                    'review official preprocessing before proceeding'
                )
    return result


def prepare_trainval(
    directory,
    *,
    artifact_dir,
    policy='noisy-quantile',
    seed=0,
    reuse=False,
    parts=('train', 'val'),
    frozen=None,
    manifest_hash=None,
    run_id=None,
):
    if not reuse and parts != ('train', 'val'):
        raise PermissionError('New preprocessing may only fit the training split')
    directory, artifact_dir = Path(directory), Path(artifact_dir)
    info = json.loads((directory / 'info.json').read_text())
    raw = load_raw(
        directory, parts, frozen=frozen, manifest_hash=manifest_hash, run_id=run_id
    )
    regression = info['task_type'] == 'regression'
    processor_path = artifact_dir / 'preprocessor.pkl'
    if reuse:
        metadata = json.loads((artifact_dir / 'metadata.json').read_text())
        expected = dict(
            preprocessing_hash=file_hash(processor_path),
            policy=policy,
            seed=seed,
            dataset_id=directory.name,
        )
        if any(metadata[key] != value for key, value in expected.items()):
            raise ValueError('Saved preprocessing identity mismatch')
        processor = SavedPreprocessor(io.BytesIO(processor_path.read_bytes())).load()
        mean, std = metadata['mean'], metadata['std']
    else:
        if processor_path.exists():
            raise FileExistsError(
                f'Preprocessing artifacts are immutable: {artifact_dir}'
            )
        processor = Preprocessor(policy, seed).fit(raw['train'])
        y_train = (
            raw['train']['y'].astype(np.float32) if regression else raw['train']['y']
        )
        mean, std = (
            (float(y_train.mean()), float(y_train.std())) if regression else (0.0, 1.0)
        )
    if std == 0:
        raise ValueError('Constant regression target; standardization is undefined')
    splits = {}
    for part, arrays in raw.items():
        x = processor.transform(arrays)
        y = (arrays['y'] - mean) / std if regression else arrays['y']
        x_num = torch.as_tensor(x['x_num']) if 'x_num' in x else None
        x_cat = torch.as_tensor(x['x_cat']) if 'x_cat' in x else None
        y = torch.as_tensor(y, dtype=torch.float32 if regression else torch.long)
        sample_id = np.array(
            [f'{directory.name}/{part}/{i}' for i in range(len(arrays['y']))]
        )
        splits[part] = Split(x_num, x_cat, y, sample_id)
    if reuse:
        return splits, metadata
    artifact_dir.mkdir(parents=True, exist_ok=True)
    processor_path.write_bytes(pickle.dumps(processor, protocol=5))
    metadata = dict(
        dataset_id=directory.name,
        task_type=info['task_type'],
        fit_split='train',
        seed=seed,
        policy=policy,
        mean=mean,
        std=std,
        target_scale='official_dataset_target',
        preprocessing_hash=file_hash(processor_path),
        n_num_features=0
        if splits['train'].x_num is None
        else splits['train'].x_num.shape[1],
        cat_cardinalities=processor.cat_cardinalities,
        n_classes=None if regression else len(np.unique(raw['train']['y'])),
        fitted_sample_ids_hash=fingerprint(splits['train'].sample_id.tolist()),
    )
    write_json(artifact_dir / 'metadata.json', metadata)
    return splits, metadata


@dataclass(frozen=True)
class TrainConfig:
    seed: int
    task: str
    lr: float
    weight_decay: float
    batch_size: int
    max_epochs: int
    patience: int
    eval_batch_size: int = 1024
    gradient_clipping_norm: float | None = 1.0
    deterministic: bool = True
    share_training_batches: bool = True
    rng_mode: str = 'controlled'


def member_loss(prediction, target, task):
    k = prediction.shape[1]
    if task == 'regression':
        return F.mse_loss(prediction.squeeze(-1), target[:, None].expand(-1, k))
    return F.cross_entropy(prediction.flatten(0, 1), target.repeat_interleave(k))


def training_step(model, optimizer, split, indices, config):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    prediction = model(*split.batch(indices))
    if config.share_training_batches:
        loss = member_loss(prediction, split.y[indices], config.task)
    elif config.task == 'regression':
        loss = F.mse_loss(prediction.flatten(), split.y[indices])
    else:
        loss = F.cross_entropy(prediction.flatten(0, 1), split.y[indices])
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite training objective')
    loss.backward()
    if config.gradient_clipping_norm is not None:
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), config.gradient_clipping_norm, error_if_nonfinite=True
        )
    optimizer.step()
    return float(loss.detach())


@torch.inference_mode()
def predict(
    model,
    split,
    task,
    *,
    batch_size=1024,
    target_mean=0.0,
    target_std=1.0,
    deadline=None,
):
    model.eval()
    parts = []
    for indices in torch.arange(len(split.y)).split(batch_size):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError('Wall-time limit reached during prediction')
        output = model(*split.batch(indices))
        parts.append(
            (output.squeeze(-1) if task == 'regression' else output.softmax(-1)).cpu()
        )
    predictions = torch.cat(parts).numpy()
    if task == 'regression':
        predictions = predictions * target_std + target_mean
    return predictions


def evaluate(
    model,
    split,
    task,
    *,
    batch_size=1024,
    target_mean=0.0,
    target_std=1.0,
    deadline=None,
):
    predictions = predict(
        model,
        split,
        task,
        batch_size=batch_size,
        target_mean=target_mean,
        target_std=target_std,
        deadline=deadline,
    )
    y = split.original_y(task, target_mean, target_std)
    metrics, notes = compute_metrics(predictions, y, task)
    return predictions, y, metrics, notes


def save_predictions(path, split, predictions, y, metadata):
    text = json.dumps(metadata, sort_keys=True, allow_nan=False)
    np.savez_compressed(
        path,
        sample_id=split.sample_id,
        y_true=y,
        member_prediction=predictions,
        ensemble_prediction=predictions.mean(1),
        metadata=np.array(text),
    )


def fit(
    model,
    splits,
    config,
    output,
    *,
    resume=False,
    stop_after_epoch=None,
    max_seconds=None,
    target_mean=0.0,
    target_std=1.0,
    synthetic_test_only=False,
):
    checks = [
        set(splits) == {'train', 'val'},
        config.task in ('regression', 'classification'),
        min(config.batch_size, config.eval_batch_size, config.patience) >= 1,
        config.max_epochs >= 1 or config.max_epochs == -1,
        max_seconds is None or max_seconds > 0,
        config.rng_mode in ('controlled', 'official'),
    ]
    if not all(checks):
        raise ValueError(
            'Expected train/val only and a complete positive training configuration'
        )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / 'last.pt'
    if checkpoint_path.exists() and not resume:
        raise FileExistsError(
            f'Use explicit resume for existing training state: {output}'
        )
    torch.use_deterministic_algorithms(config.deterministic)
    groups, rows = optimizer_groups(model, config.weight_decay)
    optimizer = torch.optim.AdamW(
        groups, lr=config.lr, weight_decay=config.weight_decay
    )
    write_json(output / 'parameter_groups.json', rows)
    if config.rng_mode == 'controlled':
        generator = reset_training_rng(config.seed)
    else:
        generator = torch.Generator(device='cpu').manual_seed(config.seed)
    config_hash = fingerprint(asdict(config))
    start_epoch, global_step, stale = 0, 0, 0
    best_score, best_epoch, accumulated = -math.inf, -1, 0.0
    if resume:
        state = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        if not state['resumable']:
            raise ValueError(
                'Partial-epoch timeout checkpoint is diagnostic, not resumable'
            )
        if state['config_hash'] != config_hash:
            raise ValueError('Resume configuration mismatch')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        generator.set_state(state['batch_rng'].cpu())
        torch.set_rng_state(state['torch_rng'].cpu())
        np.random.set_state(state['numpy_rng'])
        random.setstate(state['python_rng'])
        start_epoch = state['epoch'] + 1
        global_step, stale = state['global_step'], state['stale']
        best_score, best_epoch = state['best_score'], state['best_epoch']
        accumulated = state['wall_seconds']
    start = time.monotonic()
    deadline = None if max_seconds is None else start + max_seconds

    def save_checkpoint(epoch, *, resumable, best=False):
        state = dict(
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=None,
            scaler=None,
            epoch=epoch,
            global_step=global_step,
            stale=stale,
            best_score=best_score,
            best_epoch=best_epoch,
            config_hash=config_hash,
            torch_rng=torch.get_rng_state(),
            numpy_rng=np.random.get_state(),
            python_rng=random.getstate(),
            cuda_rng=[],
            batch_rng=generator.get_state(),
            wall_seconds=accumulated + time.monotonic() - start,
            rng_schema=config.rng_mode,
            resumable=resumable,
            synthetic_test_only=synthetic_test_only,
        )
        for name in ('last.pt', 'best.pt') if best else ('last.pt',):
            torch.save(state, output / f'{name}.tmp')
            (output / f'{name}.tmp').replace(output / name)

    stop_reason = 'max_epochs'
    epoch_limit = config.max_epochs if config.max_epochs != -1 else 2**63 - 1
    n_train = len(splits['train'].y)
    member_key, ensemble_key = loss_keys(config.task)
    score_key = primary_key(config.task)
    regression = config.task == 'regression'
    for epoch in range(start_epoch, epoch_limit):
        if stale >= config.patience:
            stop_reason = 'early_stopping'
            break
        epoch_start = time.monotonic()
        total_loss = 0.0
        if config.share_training_batches:
            batches = torch.randperm(n_train, generator=generator).split(
                config.batch_size
            )
        else:
            order = torch.rand((model.k, n_train), generator=generator).argsort(dim=1)
            batches = [
                x.transpose(0, 1).flatten()
                for x in order.split(config.batch_size, dim=1)
            ]
        for batch in batches:
            if deadline is not None and time.monotonic() >= deadline:
                save_checkpoint(epoch, resumable=False)
                raise TimeoutError(
                    'Wall-time limit reached; partial epoch is diagnostic only'
                )
            total_loss += training_step(
                model, optimizer, splits['train'], batch, config
            ) * len(batch)
            global_step += 1
        training_seconds = time.monotonic() - epoch_start
        evaluation_start = time.monotonic()
        evaluated = {
            part: evaluate(
                model,
                splits[part],
                config.task,
                batch_size=config.eval_batch_size,
                target_mean=target_mean,
                target_std=target_std,
                deadline=deadline,
            )[2]
            for part in ('train', 'val')
        }
        evaluation_seconds = time.monotonic() - evaluation_start
        val = evaluated['val']
        score = -val[score_key] if regression else val[score_key]
        improved = score > best_score
        if improved:
            best_score, best_epoch, stale = score, epoch, 0
        else:
            stale += 1
        elapsed = accumulated + time.monotonic() - start
        save_checkpoint(epoch, resumable=True, best=improved)
        row = dict(
            epoch=epoch,
            global_step=global_step,
            train_objective=total_loss
            / (n_train * (1 if config.share_training_batches else model.k)),
            train_eval_member_loss=evaluated['train'][member_key],
            train_eval_ensemble_loss=evaluated['train'][ensemble_key],
            val_member_loss=val[member_key],
            val_ensemble_loss=val[ensemble_key],
            val_primary_metric=val[score_key],
            best_epoch=best_epoch,
            lr=config.lr,
            elapsed_wall_seconds=elapsed,
            elapsed_gpu_seconds=0,
            nonfinite_count=0,
            peak_allocated_bytes=0,
            peak_reserved_bytes=0,
            synthetic_test_only=synthetic_test_only,
            train_eval_scope='full',
            training_seconds=training_seconds,
            evaluation_seconds=evaluation_seconds,
            epoch_wall_seconds=time.monotonic() - epoch_start,
            first_epoch=epoch == 0,
        )
        with (output / 'train_log.jsonl').open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        if stop_after_epoch is not None and epoch >= stop_after_epoch:
            stop_reason = 'interrupted'
            break
    result = dict(
        best_epoch=best_epoch,
        best_score=best_score,
        stop_reason=stop_reason,
        global_step=global_step,
        actual_wall_seconds=time.monotonic() - start,
        synthetic_test_only=synthetic_test_only,
    )
    write_json(output / 'runtime.json', result)
    return result


def export_split(
    model,
    split,
    *,
    output,
    split_name,
    task,
    run_id,
    dataset_id,
    checkpoint_path,
    preprocessing_hash,
    target_mean=0.0,
    target_std=1.0,
    batch_size=1024,
    synthetic_test_only=False,
    stage_role=None,
    frozen=None,
    manifest_hash=None,
):
    freeze_hash = None
    if split_name == 'test':
        freeze_hash = require_test_access(frozen, manifest_hash, run_id=run_id)
    elif split_name not in ('train', 'validation'):
        raise PermissionError(
            'This exporter is restricted to train/validation; '
            'test needs the frozen evaluator'
        )
    regression = task == 'regression'
    predictions, y, metrics, notes = evaluate(
        model,
        split,
        task,
        batch_size=batch_size,
        target_mean=target_mean,
        target_std=target_std,
    )
    metadata = dict(
        task=task,
        run_id=run_id,
        dataset_id=dataset_id,
        split=split_name,
        checkpoint_hash=file_hash(checkpoint_path),
        preprocessing_hash=preprocessing_hash,
        prediction_scale='official_dataset_target' if regression else 'probability',
        prediction_dtype=str(predictions.dtype),
        synthetic_test_only=synthetic_test_only,
        stage_role=stage_role,
    )
    if split_name == 'test':
        metadata['test_access_freeze_hash'] = freeze_hash
    prediction_path = Path(output) / f'predictions_{split_name}.npz'
    save_predictions(prediction_path, split, predictions, y, metadata)
    if regression:
        schema_task = 'regression'
    elif predictions.shape[-1] == 2:
        schema_task = 'binary_classification'
    else:
        schema_task = 'multiclass_classification'
    record = dict(
        **{k: v for k, v in metadata.items() if k != 'task'},
        task=schema_task,
        n_samples=len(y),
        k=predictions.shape[1],
        prediction_hash=file_hash(prediction_path),
        metric_version=METRIC_VERSION,
        eval_mode=True,
        metrics=metrics,
        metric_notes=notes,
        primary_metric='rmse' if regression else 'accuracy',
        primary_direction='minimize' if regression else 'maximize',
        units='official_target_units' if regression else 'fraction',
        aggregation='mean_member_predictions'
        if regression
        else 'mean_member_probabilities',
        brier_definition=None if regression else 'sum_over_full_class_vector',
    )
    write_json(Path(output) / f'metrics_{split_name}.json', record)
    return record
