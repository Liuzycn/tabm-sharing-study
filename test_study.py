from copy import deepcopy
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import pickle
import zipfile

import numpy as np
import pytest
import torch
from torch.nn import functional as F
import yaml

from model import (
    MASKS,
    SharingLinear,
    canonical_model,
    from_canonical,
    optimizer_groups,
    parameter_counts,
    reset_training_rng,
    upstream,
)
from train import (
    Preprocessor,
    SavedPreprocessor,
    Split,
    TrainConfig,
    export_split,
    fit,
    load_raw,
    member_loss,
    predict,
    prepare_trainval,
    require_test_access,
    save_predictions,
    training_step,
)
from analysis import compute_metrics, file_hash, fingerprint, paired_summary, write_json
from experiment import (
    TUNED_KEYS,
    Registry,
    execute,
    load_config,
    main,
    plan,
    prepare_config,
    select_candidates,
)

HERE = Path(__file__).resolve().parent
TOL = dict(rtol=1e-12, atol=1e-12)


def tiny_model(seed=0, k=2, width=8, dropout=0.0, n_classes=None, dtype=torch.float32):
    return canonical_model(
        3, [], n_classes, seed=seed, k=k, width=width, dropout=dropout, dtype=dtype
    )


def make_split(x, y, name='synthetic/val'):
    return Split(x, None, y, np.array([f'{name}/{i}' for i in range(len(y))]))


@pytest.fixture(autouse=True)
def deterministic_test():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    np.random.seed(7)


@pytest.fixture
def canonical():
    return tiny_model(seed=13, k=3, width=6, dtype=torch.float64)


@pytest.fixture
def small_data():
    x = torch.randn(24, 3)
    y = x[:, 0] * 0.8 - x[:, 1] * 0.3
    return {
        part: make_split(x.clone(), y.clone(), f'synthetic/{part}')
        for part in ('train', 'val')
    }


def test_plan_is_read_only(monkeypatch, capsys):
    def forbidden(*_args, **_kwargs):
        raise AssertionError(
            'Planning must not read sample values or prepare a training run'
        )

    monkeypatch.setattr('train.load_raw', forbidden)
    monkeypatch.setattr('experiment.prepare_config', forbidden)
    assert main(['plan']) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['training_jobs'] == 253
    assert list(result['families'].values()) == [27, 72, 72, 18, 40, 24]
    assert result['training_executed'] is False
    previous = json.loads((HERE / 'reports/full/jobs.json').read_text())
    current = plan(load_config())
    fields = ('experiment_family', 'dataset_id', 'mask', 'seed', 'candidate')
    assert [{k: r[k] for k in fields} for r in current] == [
        {k: r[k] for k in fields} for r in previous
    ]
    for new, old in zip(current, previous):
        if new['experiment_family'] == 'E0_REPRO' or new['experiment_family'].endswith(
            'CONFIRM'
        ):
            continue
        for field in TUNED_KEYS:
            assert (
                new['effective_config']['training'][field]
                == old['effective_config']['training'][field]
            )
        assert (
            new['effective_config']['training']['dropout']
            == old['effective_config']['model']['dropout']
        )


@pytest.mark.parametrize('name', ['california', 'diamond', 'churn'])
def test_old_preprocessor_remains_readable(name):
    path = HERE / 'artifacts/preprocessing' / name / 'preprocessor.pkl'
    if not path.exists():
        pytest.skip('needs the preprocessors saved by the formal run')
    saved = path.read_bytes()
    assert b'tabm_study.data' in saved
    processor = SavedPreprocessor(io.BytesIO(saved)).load()
    assert isinstance(processor, Preprocessor)
    copied = SavedPreprocessor(io.BytesIO(pickle.dumps(processor))).load()
    raw = load_raw(HERE / 'data' / name, ('val',))['val']
    for key, values in processor.transform(raw).items():
        np.testing.assert_array_equal(values, copied.transform(raw)[key])
    assert path.read_bytes() == saved


def test_new_configuration_uses_flat_sources(tmp_path):
    config = load_config()
    config['model'] = dict(k=2, width=5)
    config['datasets'] = {'california': config['datasets']['california']}
    config['experiments'] = {
        'E1_FIXED': dict(datasets=['california'], masks=['SSU'], seeds=[0])
    }
    prepared = prepare_config(config, tmp_path / 'new')
    hashes = prepared['execution']['input_hashes']
    assert all(
        str(HERE / name) in hashes
        for name in ('model.py', 'train.py', 'experiment.py', 'analysis.py')
    )
    assert all(file_hash(p) == h for p, h in hashes.items())
    assert execute(prepared, tmp_path / 'new', dry_run=True)['training_jobs'] == 1


def test_existing_results_cannot_be_overwritten():
    with pytest.raises(FileExistsError):
        main(['run', '--output', str(HERE / 'reports/full')])


@pytest.mark.parametrize('shared', [True, False])
@pytest.mark.parametrize('shape', [(1, 1, 2, 3), (4, 3, 5, 2)])
def test_T01_T02_shapes(shape, shared):
    b, k, di, do = shape
    layer = SharingLinear(di, do, k=k, share_weight=shared).double()
    assert layer(torch.randn(b, k, di, dtype=torch.float64)).shape == (b, k, do)


@pytest.mark.parametrize('shared', [True, False])
def test_T03_explicit_reference(shared):
    layer = SharingLinear(4, 2, k=3, share_weight=shared).double()
    x = torch.randn(5, 3, 4, dtype=torch.float64)
    expected = torch.stack(
        [
            (x[:, i] * layer.r[i])
            @ (layer.weight if shared else layer.weight[i]).T
            * layer.s[i]
            + layer.bias[i]
            for i in range(3)
        ],
        dim=1,
    )
    torch.testing.assert_close(layer(x), expected, **TOL)


def test_T04_bias_order():
    layer = SharingLinear(1, 1, k=2, share_weight=True).double()
    with torch.no_grad():
        layer.weight.fill_(2)
        layer.r.fill_(3)
        layer.s.fill_(5)
        layer.bias.fill_(7)
    assert torch.equal(
        layer(torch.ones(1, 2, 1).double()), torch.full((1, 2, 1), 37.0).double()
    )


def test_T05_no_double_bias():
    layer = SharingLinear(2, 3, k=4, share_weight=False)
    assert set(dict(layer.named_parameters())) == {'weight', 'r', 's', 'bias'}
    no_bias = SharingLinear(2, 3, k=4, share_weight=False, bias=False)
    assert set(dict(no_bias.named_parameters())) == {'weight', 'r', 's'}


def test_T06_SSS_official_forward_and_gradient(canonical):
    model = from_canonical(canonical, 'SSS')
    x = torch.randn(5, 3, dtype=torch.float64)
    a, b = canonical(x), model(x)
    torch.testing.assert_close(a, b, **TOL)
    a.square().mean().backward()
    b.square().mean().backward()
    for (_, pa), (_, pb) in zip(canonical.named_parameters(), model.named_parameters()):
        torch.testing.assert_close(pa.grad, pb.grad, **TOL)


def test_T07_official_head_axis(canonical):
    head = canonical.output
    x = torch.randn(4, 3, 6, dtype=torch.float64)
    expected = (
        torch.einsum('bki,koi->bko', x, head.weight.transpose(1, 2).contiguous())
        + head.bias
    )
    torch.testing.assert_close(head(x), expected, **TOL)


def test_T08_k_one():
    c = tiny_model(seed=1, k=1, width=4, dtype=torch.float64)
    a, b = from_canonical(c, 'SSS'), from_canonical(c, 'UUU')
    x = torch.randn(3, 3, dtype=torch.float64)
    torch.testing.assert_close(a(x), b(x), **TOL)
    a(x).sum().backward()
    b(x).sum().backward()
    for block_a, block_b in zip(a.backbone.blocks[1:], b.backbone.blocks[1:]):
        torch.testing.assert_close(block_a[0].weight.grad, block_b[0].weight.grad[0])


def test_T09_initial_functions(canonical):
    x = torch.randn(7, 3, dtype=torch.float64)
    for mask in (*MASKS, 'ALL_U_ADAPTER_MATCHED'):
        model = from_canonical(canonical, mask).eval()
        torch.testing.assert_close(model(x), canonical(x), **TOL)
        for block in model.backbone.blocks:
            assert torch.equal(block[0].bias[0], block[0].bias[1])
            assert torch.count_nonzero(block[0].bias) > 0


def test_T10_independent_storage(canonical):
    w = from_canonical(canonical, 'UUU').backbone.blocks[1][0].weight
    before = w[1].clone()
    with torch.no_grad():
        w[0].add_(1)
    assert torch.equal(w[1], before)
    assert w.stride(0) == w.shape[1] * w.shape[2]


def test_T11_adapters(canonical):
    for mask in MASKS:
        for block in from_canonical(canonical, mask).backbone.blocks:
            assert all(
                getattr(block[0], name).requires_grad for name in ('r', 's', 'bias')
            )


def test_T12_gradient_sum(canonical):
    a, b = from_canonical(canonical, 'SSS'), from_canonical(canonical, 'UUU')
    x, y = torch.randn(7, 3, dtype=torch.float64), torch.randn(7, dtype=torch.float64)
    member_loss(a(x), y, 'regression').backward()
    member_loss(b(x), y, 'regression').backward()
    for ba, bb in zip(a.backbone.blocks[1:], b.backbone.blocks[1:]):
        torch.testing.assert_close(ba[0].weight.grad, bb[0].weight.grad.sum(0), **TOL)


def test_T13_adapter_gradients(canonical):
    a, b = from_canonical(canonical, 'SSS'), from_canonical(canonical, 'UUU')
    x = torch.randn(7, 3, dtype=torch.float64)
    a(x).square().mean().backward()
    b(x).square().mean().backward()
    for ba, bb in zip(a.backbone.blocks, b.backbone.blocks):
        for name in ('r', 's', 'bias'):
            torch.testing.assert_close(
                getattr(ba[0], name).grad, getattr(bb[0], name).grad, **TOL
            )


def test_T14_single_update(small_data, monkeypatch):
    model = tiny_model(seed=1, k=3, width=6)
    optimizer = torch.optim.AdamW(model.parameters())
    calls = {'step': 0, 'backward': 0}
    original_step, original_backward = optimizer.step, torch.Tensor.backward

    def counted_step(*args, **kwargs):
        calls['step'] += 1
        return original_step(*args, **kwargs)

    def counted_backward(self, *args, **kwargs):
        calls['backward'] += 1
        return original_backward(self, *args, **kwargs)

    monkeypatch.setattr(optimizer, 'step', counted_step)
    monkeypatch.setattr(torch.Tensor, 'backward', counted_backward)
    training_step(
        model,
        optimizer,
        small_data['train'],
        torch.arange(8),
        TrainConfig(0, 'regression', 0.01, 0, 8, 2, 10),
    )
    assert calls == {'step': 1, 'backward': 1}


def test_T15_parameter_counts():
    c = tiny_model(seed=0, k=32, width=256)
    expected = {3: 270336, 2: 2301952, 1: 4333568, 0: 6365184}
    counts = {mask: parameter_counts(from_canonical(c, mask)) for mask in MASKS}
    for mask, count in counts.items():
        assert count['internal'] == expected[mask.count('S')]
    assert len({counts[m]['total'] for m in ('SSU', 'SUS', 'USS')}) == 1
    assert len({counts[m]['total'] for m in ('SUU', 'USU', 'UUS')}) == 1


def test_T16_optimizer_groups(canonical):
    model = from_canonical(canonical, 'SSU')
    groups, rows = optimizer_groups(model, 0.03)
    flattened = [p for group in groups for p in group['params']]
    assert len(flattened) == len(set(flattened)) == len(list(model.parameters()))
    for row in rows:
        assert row['weight_decay'] == (0 if row['role'] == 'bias' else 0.03)


def test_T17_mse_reduction():
    prediction = torch.randn(4, 3, 1).double()
    y = torch.randn(4).double()
    expected = (
        sum((prediction[n, k, 0] - y[n]) ** 2 for n in range(4) for k in range(3)) / 12
    )
    torch.testing.assert_close(member_loss(prediction, y, 'regression'), expected)


def test_T18_ce_alignment():
    p, y = torch.randn(5, 3, 4).double(), torch.tensor([0, 3, 1, 2, 3])
    expected = torch.stack([F.cross_entropy(p[:, i], y) for i in range(3)]).mean()
    torch.testing.assert_close(member_loss(p, y, 'classification'), expected)


def test_T19_not_loss_of_mean():
    p = torch.tensor([[[-1.0], [1.0]]])
    assert member_loss(p, torch.tensor([0.0]), 'regression') == 1
    assert p.mean(1).square().mean() == 0


def test_T20_probability_aggregation():
    logits = torch.tensor([[[9.0, 0.0], [0.0, 1.0]]])
    probabilities = logits.softmax(-1).numpy()
    m, _ = compute_metrics(probabilities, np.array([0]), 'classification')
    assert m['ensemble_nll'] == pytest.approx(
        -np.log(probabilities.astype(np.float64).mean(1)[0, 0])
    )
    assert not torch.allclose(logits.softmax(-1).mean(1), logits.mean(1).softmax(-1))


def test_T21_target_inverse(canonical):
    split = make_split(torch.randn(7, 3, dtype=torch.float64), torch.zeros(7).double())
    raw = predict(canonical, split, 'regression')
    transformed = predict(canonical, split, 'regression', target_mean=3, target_std=2)
    np.testing.assert_allclose(transformed, raw * 2 + 3, atol=1e-12)


def test_T22_ambiguity_identity():
    m, _ = compute_metrics(np.random.randn(21, 5), np.random.randn(21), 'regression')
    assert abs(m['ambiguity_identity_residual']) < 1e-12


def test_T23_constant_residual():
    y = np.arange(5.0)
    m, notes = compute_metrics(np.stack([y + 2, y - 3], axis=1), y, 'regression')
    assert m['residual_correlation_mean'] is None and m['invalid_pairs'] == 1
    assert (
        notes['residual_correlation']['undefined_reason']
        == 'constant_or_near_constant_residual'
    )


def test_T24_disagreement():
    p = np.array(
        [[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]]
    )
    m, _ = compute_metrics(p, np.array([0, 1]), 'classification')
    assert m['disagreement'] == pytest.approx(1 / 3)


@pytest.mark.parametrize('classes', [2, 4])
def test_T25_brier_nll(classes):
    p = np.full((3, 2, classes), 1 / classes)
    m, _ = compute_metrics(p, np.array([0, 1, 0]), 'classification')
    assert m['ensemble_brier'] == pytest.approx(1 - 1 / classes)
    assert m['ensemble_nll'] == pytest.approx(np.log(classes))
    p[:] = 0
    p[..., -1] = 1
    m, notes = compute_metrics(p, np.zeros(3, dtype=int), 'classification')
    assert np.isfinite(m['ensemble_nll']) and notes['clipping_count'] == 9
    assert m['roc_auc'] is None


def test_T26_eval_determinism(small_data):
    m = tiny_model(seed=0, k=3, width=5, dropout=0.7)
    np.testing.assert_array_equal(
        predict(m, small_data['val'], 'regression'),
        predict(m, small_data['val'], 'regression'),
    )


def test_T27_eval_chunk_invariance(canonical):
    split = make_split(torch.randn(9, 3).double(), torch.randn(9).double())
    np.testing.assert_allclose(
        predict(canonical, split, 'regression', batch_size=2),
        predict(canonical, split, 'regression', batch_size=9),
        **TOL,
    )


def test_T28_train_only_preprocessing():
    train = {
        'x_num': np.arange(120, dtype=np.float32).reshape(40, 3),
        'x_cat': np.array([['b'], ['a']] * 20),
    }
    val = {
        'x_num': np.full((3, 3), 10000, dtype=np.float32),
        'x_cat': np.array([['z'], ['a'], ['b']]),
    }
    pre = Preprocessor(seed=0).fit(train)
    before = deepcopy(pre.num.quantiles_)
    actual = pre.transform(val)
    np.testing.assert_array_equal(before, pre.num.quantiles_)
    assert actual['x_cat'][:, 0].tolist() == [2, 0, 1]
    _, _, official = upstream()
    expected = official.transform_num(
        {'train': train['x_num'], 'val': val['x_num']}, 'noisy-quantile', 0
    )
    np.testing.assert_array_equal(actual['x_num'], expected['val'])


def test_T29_prediction_row_alignment(tmp_path, small_data):
    split = small_data['train']
    p = np.arange(48).reshape(24, 2)
    save_predictions(
        tmp_path / 'p.npz',
        split,
        p,
        split.original_y('regression'),
        {'task': 'regression', 'synthetic_test_only': True},
    )
    saved = np.load(tmp_path / 'p.npz', allow_pickle=False)
    np.testing.assert_array_equal(saved['sample_id'], split.sample_id)
    np.testing.assert_array_equal(saved['y_true'], split.y.numpy())
    np.testing.assert_array_equal(saved['member_prediction'], p)


def test_T30_batch_order(canonical):
    orders = []
    for mask in MASKS:
        from_canonical(canonical, mask)
        orders.append(torch.randperm(50, generator=reset_training_rng(42)))
    assert all(torch.equal(orders[0], x) for x in orders[1:])


def test_T31_validation_selection_only(tmp_path, small_data):
    m = tiny_model(seed=0, k=2, width=8)
    cfg = TrainConfig(0, 'regression', 0.01, 0, 12, 3, 20)
    result = fit(m, small_data, cfg, tmp_path, synthetic_test_only=True)
    rows = [
        json.loads(x) for x in (tmp_path / 'train_log.jsonl').read_text().splitlines()
    ]
    assert (
        result['best_epoch']
        == min(rows, key=lambda r: r['val_primary_metric'])['epoch']
    )
    with pytest.raises(ValueError, match='train/val'):
        fit(m, {**small_data, 'test': object()}, cfg, tmp_path / 'bad')
    assert all('test_metric' not in row for row in rows)


def test_T32_resume(tmp_path, small_data):
    c = tiny_model(seed=1, k=2, width=8, dropout=0.2)
    cfg = TrainConfig(5, 'regression', 0.01, 0.001, 7, 5, 20)
    a, b = from_canonical(c, 'SSU'), from_canonical(c, 'SSU')
    fit(a, small_data, cfg, tmp_path / 'continuous', synthetic_test_only=True)
    fit(
        b,
        small_data,
        cfg,
        tmp_path / 'resumed',
        stop_after_epoch=1,
        synthetic_test_only=True,
    )
    fit(b, small_data, cfg, tmp_path / 'resumed', resume=True, synthetic_test_only=True)
    for pa, pb in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(pa, pb, rtol=0, atol=0)
    with pytest.raises(ValueError, match='mismatch'):
        fit(b, small_data, replace(cfg, lr=0.02), tmp_path / 'resumed', resume=True)


def test_T33_test_gate(tmp_path):
    with pytest.raises(PermissionError):
        require_test_access(None, 'x')
    with pytest.raises(PermissionError):
        load_raw(tmp_path, ('test',))


def test_T34_identity_dedup(tmp_path):
    config = {'seed': 0, 'mask': 'SSU', 'split_hash': 'a', 'code_hash': 'b'}
    registry = Registry(tmp_path)
    with registry.attempt(config, required_artifacts=['result.json']) as folder:
        (folder / 'result.json').write_text('{"synthetic_test_only":true}')
    assert registry.successful_attempt(fingerprint(config)) == folder
    with pytest.raises(FileExistsError):
        with registry.attempt(config, required_artifacts=['result.json']):
            pass
    for key in config:
        assert fingerprint(config) != fingerprint({**config, key: 'changed'})


@pytest.mark.parametrize(
    'error,status',
    [
        (FloatingPointError('nan'), 'failed'),
        (RuntimeError('CUDA out of memory'), 'oom'),
        (TimeoutError('cap'), 'timed_out'),
    ],
)
def test_T35_failure_status(tmp_path, error, status):
    registry = Registry(tmp_path)
    with pytest.raises(type(error)):
        with registry.attempt({'id': status}, required_artifacts=['result']) as folder:
            raise error
    assert json.loads((folder / 'completion.json').read_text())['status'] == status


def test_training_timeout_does_not_evaluate(tmp_path, small_data, monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError('A timed-out batch must not trigger evaluation')

    monkeypatch.setattr('train.predict', forbidden)
    with pytest.raises(TimeoutError):
        fit(
            tiny_model(dropout=0.2),
            small_data,
            TrainConfig(0, 'regression', 0.01, 0.0, 8, 2, 16),
            tmp_path,
            max_seconds=1e-12,
            synthetic_test_only=True,
        )
    state = torch.load(tmp_path / 'last.pt', weights_only=False)
    assert not state['resumable'] and not (tmp_path / 'best.pt').exists()


def test_T40_synthetic_overfit(tmp_path, small_data):
    model = from_canonical(tiny_model(seed=9, k=2, width=16), 'SSU')
    x, y = small_data['train'].batch(torch.arange(24)), small_data['train'].y
    before = member_loss(model(*x), y, 'regression').item()
    fit(
        model,
        small_data,
        TrainConfig(0, 'regression', 0.02, 0, 24, 100, 120),
        tmp_path,
        synthetic_test_only=True,
    )
    assert member_loss(model(*x), y, 'regression').item() < before * 0.1


@pytest.mark.parametrize('classes', [None, 2, 4])
def test_saved_prediction_metrics_recomputable(tmp_path, classes):
    task = 'regression' if classes is None else 'classification'
    model = tiny_model(seed=0, k=2, width=5, n_classes=classes)
    labels = torch.randn(7) if classes is None else torch.arange(7) % classes
    split = make_split(torch.randn(7, 3), labels)
    checkpoint = tmp_path / 'best.pt'
    torch.save(model.state_dict(), checkpoint)
    record = export_split(
        model,
        split,
        output=tmp_path,
        split_name='validation',
        task=task,
        run_id='synthetic_test',
        dataset_id='synthetic',
        checkpoint_path=checkpoint,
        preprocessing_hash='synthetic_identity',
        synthetic_test_only=True,
    )
    saved = np.load(tmp_path / 'predictions_validation.npz', allow_pickle=False)
    recalculated, _ = compute_metrics(saved['member_prediction'], saved['y_true'], task)
    assert record['metrics'] == recalculated
    assert record['synthetic_test_only'] is True


def test_paired_statistics():
    result = paired_summary({0: 1.0, 1: 2.0, 2: 3.0}, {0: 0.0, 1: 0.0, 2: 0.0})
    assert result['n'] == 3 and result['mean'] == 2 and result['std_ddof1'] == 1
    with pytest.raises(ValueError):
        paired_summary({0: 1}, {1: 2})


@pytest.mark.parametrize('arch', ['plain', 'tabm', 'tabm-packed'])
@pytest.mark.parametrize('classes', [None, 2])
def test_official_batches_match_upstream_step_sequence(
    tmp_path, small_data, arch, classes
):
    module, _, _ = upstream()
    extra = {} if arch == 'plain' else dict(k=3, share_training_batches=False)
    model = module.Model(
        n_num_features=3,
        cat_cardinalities=[],
        n_classes=classes,
        bins=None,
        backbone=dict(type='MLP', n_blocks=2, d_block=6, dropout=0.2),
        arch_type=arch,
        **extra,
    )
    if classes:
        for split in small_data.values():
            split.y = (split.y > 0).long()
    initial_rng = torch.get_rng_state()
    expected = deepcopy(model)
    groups, _ = optimizer_groups(expected, 0.01)
    optimizer = torch.optim.AdamW(groups, lr=0.003, weight_decay=0.01)
    generator = torch.Generator().manual_seed(0)
    share = arch == 'plain'
    if share:
        batches = torch.randperm(24, generator=generator).split(7)
    else:
        batches = [
            x.T.flatten()
            for x in torch.rand((3, 24), generator=generator).argsort(1).split(7, dim=1)
        ]
    for indices in batches:
        optimizer.zero_grad()
        prediction = expected(*small_data['train'].batch(indices)).squeeze(-1)
        target = small_data['train'].y[indices]
        if share:
            target = target.repeat_interleave(prediction.shape[1])
        loss = (F.mse_loss if classes is None else F.cross_entropy)(
            prediction.flatten(0, 1), target
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(expected.parameters(), 1.0)
        optimizer.step()
    torch.set_rng_state(initial_rng)
    config = TrainConfig(
        0,
        'regression' if classes is None else 'classification',
        0.003,
        0.01,
        7,
        1,
        16,
        share_training_batches=share,
        rng_mode='official',
    )
    fit(model, small_data, config, tmp_path, synthetic_test_only=True)
    for a, b in zip(expected.parameters(), model.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize('classification', [False, True])
def test_complete_pipeline_freezes_before_test_and_resumes(
    tmp_path, monkeypatch, classification
):
    monkeypatch.chdir(tmp_path)
    config = load_config()
    config['datasets'] = {'synthetic': deepcopy(config['datasets']['california'])}
    data = Path('data/synthetic')
    data.mkdir(parents=True)
    write_json(
        data / 'info.json',
        dict(task_type='binclass' if classification else 'regression'),
    )
    rng = np.random.default_rng(1)
    for part, n in (('train', 32), ('val', 8), ('test', 9)):
        x = rng.normal(size=(n, 3)).astype(np.float32)
        np.save(data / f'X_num_{part}.npy', x)
        np.save(
            data / f'Y_{part}.npy',
            (x[:, 0] > 0).astype(np.int64)
            if classification
            else x[:, 0] - 0.3 * x[:, 1],
        )
    _, meta = prepare_trainval(data, artifact_dir='artifacts/preprocessing/synthetic')
    ds = config['datasets']['synthetic']
    ds.update(
        task_expected='classification' if classification else 'regression',
        data_path=str(data),
        split_hash=fingerprint('synthetic'),
        preprocessing_hash=meta['preprocessing_hash'],
        preprocessing=meta,
        base_lr=0.01,
        base_dropout=0.0,
        base_weight_decay=0.0,
    )
    config['model'].update(k=2, width=5)
    config['training'].update(max_epochs=1, batch_size={'synthetic': 8})
    config['initializations'] = {}
    for seed in (0, 1000):
        path = Path(f'init{seed}.pt')
        torch.save(
            tiny_model(
                seed=seed, k=2, width=5, n_classes=2 if classification else None
            ).state_dict(),
            path,
        )
        config['initializations'][f'synthetic/{seed}'] = dict(
            path=str(path), file_hash=file_hash(path)
        )
    del config['experiments']['E0_REPRO']
    for family, exp in config['experiments'].items():
        exp.update(
            datasets=['synthetic'], seeds=[1000] if family.endswith('SCREEN') else [0]
        )
        if 'lr_factors' in exp:
            exp['lr_factors'] = [1.0]
        if 'candidates' in exp:
            exp['candidates'] = [dict(id='R0', dropout=0.0, weight_decay=0.0)]
    write_json(
        'authorization.json',
        dict(
            allow_full_sweeps=True, allow_test_evaluation=True, synthetic_test_only=True
        ),
    )
    Path('protocol.md').write_text('synthetic_test_only')
    provenance = dict(
        upstream_commit='synthetic_test_only',
        project_commit_or_patch_hash=fingerprint('code'),
        environment_hash=fingerprint('environment'),
    )
    config['execution'] = dict(
        device='cpu',
        workers=2,
        threads_per_worker=1,
        authorization_file='authorization.json',
        protocol_path='protocol.md',
        protocol_hash=file_hash('protocol.md'),
        config_path='config.yaml',
        run_root='artifacts/runs',
        synthetic_test_only=True,
        input_hashes={},
        provenance=provenance,
    )
    Path('config.yaml').write_text(yaml.safe_dump(config))
    result = execute(config, 'results')
    assert result['status'] == 'succeeded'
    assert result['finished_training_jobs'] == 26
    assert result['unique_training_jobs'] == 16
    assert result['finished_test_jobs'] == 8
    frozen_hash = file_hash('results/frozen_evaluation.json')
    with zipfile.ZipFile('results/evidence_bundle.zip') as archive:
        hashes = json.loads(archive.read('evidence_hashes.json'))
        assert archive.testzip() is None
        assert all(
            hashlib.sha256(archive.read(name)).hexdigest() == value
            for name, value in hashes.items()
        )
    provenance = json.loads(Path('results/figures/provenance.json').read_text())
    assert provenance['source_table_hash'] == file_hash(
        'results/analysis/run_level_metrics.csv'
    )
    assert (
        provenance['synthetic_test_only'] is True and len(provenance['run_ids']) == 16
    )
    assert Path('results/figures/A_positions.svg').is_file()
    for row in json.loads(Path('results/jobs.json').read_text()):
        p = Path(row['directory'])
        assert json.loads((p / 'completion.json').read_text())['synthetic_test_only']
        if row['stage_role'] == 'screening':
            assert not (p / 'test').exists()
        else:
            assert (
                json.loads((p / 'test/access.json').read_text())['freeze_hash']
                == frozen_hash
            )
    attempts = len(list(Path('artifacts/runs').glob('*/*/completion.json')))
    result = execute(config, 'results', resume=True)
    assert (
        result['status'] == 'succeeded'
        and file_hash('results/frozen_evaluation.json') == frozen_hash
    )
    assert len(list(Path('artifacts/runs').glob('*/*/completion.json'))) == attempts


def test_selection_ties_follow_candidate_order(tmp_path):
    rows = []
    for i in (0, 1):
        directory = tmp_path / str(i)
        write_json(directory / 'runtime.json', dict(best_score=0.8))
        rows.append(
            dict(
                directory=str(directory),
                dataset_id='synthetic',
                mask='SSU',
                job_id=str(i),
                run_id=str(i),
                candidate=i,
                effective_config={},
            )
        )
    assert select_candidates(rows)['synthetic/SSU']['selected']['candidate'] == 0
