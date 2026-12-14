"""Smoke tests for the training pipeline."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch


def test_mlp_fusion_forward():
    from amrood.models.mlp_fusion import MLPFusionModel
    config = {
        "bacteria_encoder": {"hidden_dims": [32, 16], "dropout": 0.1},
        "drug_encoder": {"hidden_dims": [32, 16], "dropout": 0.1},
        "fusion": {"method": "concat_product", "hidden_dims": [16], "dropout": 0.1},
    }
    model = MLPFusionModel(50, 64, config)
    logits = model(torch.randn(8, 50), torch.randn(8, 64))
    assert logits.shape == (8,)


def test_amr_dataset():
    from amrood.training.dataset import AMRDataset
    ds = AMRDataset(
        np.random.randn(100, 50).astype(np.float32),
        np.random.randn(100, 64).astype(np.float32),
        np.random.randint(0, 2, 100).astype(np.float32),
    )
    assert len(ds) == 100
    item = ds[0]
    assert "bacteria" in item and "drug" in item and "label" in item


def test_training_smoke():
    from amrood.models.mlp_fusion import MLPFusionModel
    from amrood.training.dataset import AMRDataset
    from amrood.training.trainer import Trainer

    bd, dd = 30, 32
    train_ds = AMRDataset(
        np.random.randn(80, bd).astype(np.float32),
        np.random.randn(80, dd).astype(np.float32),
        np.random.randint(0, 2, 80).astype(np.float32),
    )
    val_ds = AMRDataset(
        np.random.randn(20, bd).astype(np.float32),
        np.random.randn(20, dd).astype(np.float32),
        np.random.randint(0, 2, 20).astype(np.float32),
    )
    config = {
        "bacteria_encoder": {"hidden_dims": [16], "dropout": 0.1},
        "drug_encoder": {"hidden_dims": [16], "dropout": 0.1},
        "fusion": {"method": "concat_product", "hidden_dims": [8], "dropout": 0.1},
        "epochs": 3, "batch_size": 32, "learning_rate": 0.01,
        "weight_decay": 0.0, "task": "classification",
        "loss": {"type": "erm"},
        "early_stopping": {"patience": 5, "mode": "max"},
        "scheduler": {"type": "none"},
    }
    model = MLPFusionModel(bd, dd, config)
    trainer = Trainer(model, config, device="cpu")

    with tempfile.TemporaryDirectory() as td:
        result = trainer.train(train_ds, val_ds, save_dir=Path(td))

    assert result is not None
    preds = trainer.predict(val_ds)
    assert preds.shape == (20,)
    assert np.all((preds >= 0) & (preds <= 1))


def test_baseline_model():
    from amrood.models.baselines import BaselineModel
    n = 100
    X_b = np.random.randn(n, 50)
    X_d = np.random.randn(n, 64)
    y = np.random.randint(0, 2, n)
    m = BaselineModel("logistic_regression", "concat")
    m.fit(X_b, X_d, y)
    probs = m.predict_proba(X_b, X_d)
    assert probs.shape == (n,)
    assert np.all((probs >= 0) & (probs <= 1))


def test_group_dro_loss():
    from amrood.models.group_dro import GroupDROLoss
    dro = GroupDROLoss(n_groups=3, eta=0.1)
    loss = dro(torch.rand(16), torch.randint(0, 3, (16,)))
    assert loss.dim() == 0
    assert loss.item() >= 0
