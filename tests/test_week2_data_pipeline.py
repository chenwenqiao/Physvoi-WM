"""Week 2 end-to-end verification test for HDF5 dataset, DINOv2 tokens, and visual projector."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from src.data.dataset import CounterfactualLiftDataset, make_train_val_splits
from src.models.visual_encoder import SpatialAttentionProjector


def main() -> None:
    h5_path = ROOT / "data" / "train_boxes_500.h5"
    tr_idx, va_idx = make_train_val_splits(h5_path, val_ratio=0.2, seed=42)
    ds_tr = CounterfactualLiftDataset(h5_path, indices=tr_idx, augment_constraints=True)
    ds_va = CounterfactualLiftDataset(h5_path, indices=va_idx, augment_constraints=False)

    assert len(ds_tr) == 400 and len(ds_va) == 100
    assert ds_tr.has_dino and ds_va.has_dino

    loader = DataLoader(ds_tr, batch_size=32, shuffle=True)
    batch = next(iter(loader))

    assert batch["dino_tokens"].shape == (32, 256, 384)
    assert batch["dino_cls"].shape == (32, 384)
    assert batch["probe_trace"].shape == (32, 40, 12)
    assert batch["box_dims_dist"].shape == (32, 4)
    assert batch["com_gt"].shape == (32, 2)
    assert batch["direct_target"].shape == (32, 2)
    assert batch["inf_target"].shape == (32, 2)
    assert batch["exp_target"].shape == (32, 2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proj = SpatialAttentionProjector(in_dim=384, z_dim=128).to(device)
    z_vis, geom_pred = proj(batch["dino_tokens"].to(device), batch["dino_cls"].to(device))
    assert z_vis.shape == (32, 128)
    assert geom_pred.shape == (32, 4)
    assert torch.isfinite(z_vis).all() and torch.isfinite(geom_pred).all()

    print(
        f"[Test Week2] ALL PASSED | train={len(ds_tr)} val={len(ds_va)} "
        f"| z_vis={tuple(z_vis.shape)} | geom_pred={tuple(geom_pred.shape)} | device={device}"
    )


if __name__ == "__main__":
    main()
