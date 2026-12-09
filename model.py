from copy import deepcopy
from functools import lru_cache
import hashlib
import importlib
import importlib.util
import os
from pathlib import Path
import random
import sys

import delu
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent / 'tabm'
PAPER = ROOT / 'paper'
UPSTREAM_SHA = '28e47ae301c92ec37787dde1ce923a0793f405b4'
MASKS = ('SSS', 'SSU', 'SUS', 'USS', 'SUU', 'USU', 'UUS', 'UUU')


@lru_cache(maxsize=1)
def upstream():
    previous = Path.cwd()
    sys.path.insert(0, str(PAPER))
    try:
        os.chdir(PAPER)
        deep = importlib.import_module('lib.deep')
        data = importlib.import_module('lib.data')
        spec = importlib.util.spec_from_file_location(
            'tabm_paper_model', PAPER / 'bin/model.py'
        )
        model = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(model)
    finally:
        os.chdir(previous)
        sys.path.remove(str(PAPER))
    return model, deep, data


class SharingLinear(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        *,
        k,
        share_weight,
        bias=True,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if min(in_features, out_features, k) < 1:
            raise ValueError('Feature dimensions and k must be positive')
        self.in_features, self.out_features, self.k = in_features, out_features, k
        self.share_weight = share_weight
        shape = (
            (out_features, in_features)
            if share_weight
            else (k, out_features, in_features)
        )
        factory = {'device': device, 'dtype': dtype}
        self.weight = nn.Parameter(torch.empty(shape, **factory))
        self.r = nn.Parameter(torch.ones(k, in_features, **factory))
        self.s = nn.Parameter(torch.ones(k, out_features, **factory))
        self.bias = (
            nn.Parameter(torch.empty(k, out_features, **factory)) if bias else None
        )
        bound = in_features**-0.5
        nn.init.uniform_(self.weight, -bound, bound)
        if bias:
            with torch.no_grad():
                self.bias.copy_(
                    torch.empty(out_features, **factory).uniform_(-bound, bound)
                )

    @classmethod
    def from_upstream(cls, layer, *, share_weight):
        result = cls(
            layer.in_features,
            layer.out_features,
            k=layer.k,
            share_weight=share_weight,
            bias=layer.bias is not None,
            device=layer.weight.device,
            dtype=layer.weight.dtype,
        )
        with torch.no_grad():
            result.weight.copy_(layer.weight)
            result.r.copy_(layer.r)
            result.s.copy_(layer.s)
            if layer.bias is not None:
                result.bias.copy_(layer.bias)
        return result

    def forward(self, x):
        x = x * self.r
        x = (
            x @ self.weight.T
            if self.share_weight
            else torch.einsum('bki,koi->bko', x, self.weight)
        )
        x = x * self.s
        return x if self.bias is None else x + self.bias


def paper_model(n_num_features, cat_cardinalities, n_classes, **options):
    module, _, _ = upstream()
    return module.Model(
        n_num_features=n_num_features,
        cat_cardinalities=cat_cardinalities,
        n_classes=n_classes,
        bins=None,
        **options,
    )


def canonical_model(
    n_num_features,
    cat_cardinalities,
    n_classes,
    *,
    seed,
    k=32,
    width=256,
    dropout=0.1,
    dtype=torch.float32,
):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        backbone = {'type': 'MLP', 'n_blocks': 4, 'd_block': width, 'dropout': dropout}
        model = paper_model(
            n_num_features,
            cat_cardinalities,
            n_classes,
            num_embeddings=None,
            arch_type='tabm',
            k=k,
            share_training_batches=True,
            backbone=backbone,
        )
    return model.to(dtype=dtype)


def from_canonical(canonical, mask):
    if mask not in (*MASKS, 'ALL_U_ADAPTER_MATCHED'):
        raise ValueError(f'Unknown sharing mask: {mask}')
    model = deepcopy(canonical)
    layout = 'UUUU' if mask == 'ALL_U_ADAPTER_MATCHED' else 'S' + mask
    for block, sharing in zip(model.backbone.blocks, layout):
        block[0] = SharingLinear.from_upstream(block[0], share_weight=sharing == 'S')
    model.sharing_mask = mask
    return model


def make_model(spec, metadata):
    features = (
        metadata['n_num_features'],
        metadata['cat_cardinalities'],
        metadata['n_classes'],
    )
    if spec['track'] == 'controlled':
        model = canonical_model(
            *features, seed=spec['training']['seed'], **spec['model']
        )
        model.load_state_dict(
            torch.load(spec['initialization']['path'], weights_only=True)
        )
        return from_canonical(model, spec['mask'])
    delu.random.seed(spec['training']['seed'])
    return paper_model(*features, **spec['model'])


def state_hash(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        value = tensor.detach().cpu().contiguous().numpy()
        digest.update(f'{name}:{value.dtype}:{value.shape}'.encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def parameter_counts(model):
    layers = [
        sum(p.numel() for p in block[0].parameters()) for block in model.backbone.blocks
    ]
    total = sum(p.numel() for p in model.parameters())
    output = sum(p.numel() for p in model.output.parameters())
    return {
        'total': total,
        'input': layers[0],
        'internal': sum(layers[1:]),
        'per_block': layers,
        'output': output,
    }


def optimizer_groups(model, weight_decay):
    _, deep, _ = upstream()
    groups = deep.make_parameter_groups(model)
    order = {p: i for i, p in enumerate(model.parameters())}
    for group in groups:
        group['params'] = sorted(group['params'], key=order.__getitem__)
    memberships = {p: i for i, group in enumerate(groups) for p in group['params']}
    rows = []
    for name, p in model.named_parameters():
        group = memberships[p]
        decay = groups[group].get('weight_decay', weight_decay)
        rows.append(
            dict(
                name=name,
                role=name.rsplit('.', 1)[-1],
                shape=list(p.shape),
                numel=p.numel(),
                group=group,
                weight_decay=decay,
            )
        )
    return groups, rows


def reset_training_rng(seed):
    training_seed = seed + 20_000
    random.seed(training_seed)
    np.random.seed(training_seed)
    torch.manual_seed(training_seed)
    return torch.Generator(device='cpu').manual_seed(seed + 10_000)
