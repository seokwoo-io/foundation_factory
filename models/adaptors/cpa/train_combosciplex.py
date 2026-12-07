#!/usr/bin/env python
"""Train CPA on Combo Sci-Plex, reproducing theislab/cpa docs/tutorials/combosciplex.ipynb.

No pretrained Combo Sci-Plex checkpoint is public, so the checkpoint this adapter
serves has to be produced with this script (run it with the model's own environment):

    fm-serve download cpa        # fetches the dataset (the checkpoint is reported missing)
    fm-serve build cpa
    <venv>/bin/python models/adaptors/cpa/train_combosciplex.py \
        --data <weights_dir>/cpa/dataset/combo_sciplex_prep_hvg_filtered.h5ad \
        --out  <weights_dir>/cpa/combosciplex

Writes model.pt, CPA_info.json, history.csv (what ``cpa.CPA.load`` reads) and
train_summary.json into ``--out``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

SETUP_KWARGS = dict(
    perturbation_key="condition_ID",
    dosage_key="log_dose",
    control_group="CHEMBL504",
    batch_key=None,
    is_count_data=True,
    categorical_covariate_keys=["cell_type"],
    deg_uns_key="rank_genes_groups_cov",
    deg_uns_cat_key="cov_drug_dose",
    max_comb_len=2,
)

MODEL_KWARGS = dict(
    n_latent=128,
    recon_loss="nb",
    doser_type="logsigm",
    n_hidden_encoder=512,
    n_layers_encoder=3,
    n_hidden_decoder=512,
    n_layers_decoder=3,
    use_batch_norm_encoder=True,
    use_layer_norm_encoder=False,
    use_batch_norm_decoder=True,
    use_layer_norm_decoder=False,
    dropout_rate_encoder=0.1,
    dropout_rate_decoder=0.1,
    variational=False,
)

TRAINER_KWARGS = dict(
    n_epochs_kl_warmup=None,
    n_epochs_pretrain_ae=30,
    n_epochs_adv_warmup=50,
    n_epochs_mixup_warmup=3,
    mixup_alpha=0.1,
    adv_steps=2,
    n_hidden_adv=64,
    n_layers_adv=2,
    use_batch_norm_adv=True,
    use_layer_norm_adv=False,
    dropout_rate_adv=0.3,
    reg_adv=20.0,
    pen_adv=20.0,
    lr=0.0003,
    wd=4e-07,
    adv_lr=0.0003,
    adv_wd=4e-07,
    adv_loss="cce",
    doser_lr=0.0003,
    doser_wd=4e-07,
    do_clip_grad=False,
    gradient_clip_value=1.0,
    step_size_lr=45,
)

SPLIT_KEY = "split_1ct_MEC"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="combo_sciplex_prep_hvg_filtered.h5ad")
    ap.add_argument("--out", required=True, help="output model directory")
    ap.add_argument("--max-epochs", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=434, help="model seed (tutorial: 434)")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--early-stopping-patience", type=int, default=10)
    ap.add_argument("--check-val-every-n-epoch", type=int, default=5)
    ap.add_argument("--cpu", action="store_true", help="train on CPU (slow)")
    args = ap.parse_args()

    import anndata as ad
    import cpa
    import torch

    # Not created up front: the framework treats an existing directory as "weight present",
    # and CPA.save creates it once training has finished.
    out = Path(args.out)

    adata = ad.read_h5ad(args.data)
    adata.X = adata.layers["counts"].copy()
    print(f"[train] data: {adata.n_obs} cells x {adata.n_vars} genes; "
          f"split {adata.obs[SPLIT_KEY].value_counts().to_dict()}", flush=True)

    cpa.CPA.setup_anndata(adata, **SETUP_KWARGS)
    model = cpa.CPA(
        adata,
        split_key=SPLIT_KEY,
        train_split="train",
        valid_split="valid",
        test_split="ood",
        seed=args.seed,
        **MODEL_KWARGS,
    )

    t0 = time.time()
    model.train(
        max_epochs=args.max_epochs,
        use_gpu=not args.cpu and torch.cuda.is_available(),
        batch_size=args.batch_size,
        plan_kwargs=TRAINER_KWARGS,
        early_stopping_patience=args.early_stopping_patience,
        check_val_every_n_epoch=args.check_val_every_n_epoch,
        save_path=str(out),
    )
    seconds = time.time() - t0

    hist = model.epoch_history
    valid = hist[hist["mode"] == "valid"]
    summary = {
        "train_seconds": round(seconds, 1),
        "last_epoch": int(hist["epoch"].max()),
        "max_epochs": args.max_epochs,
        "seed": args.seed,
        "last_valid": {k: (float(v) if isinstance(v, (int, float)) else str(v)) for k, v in valid.iloc[-1].items()}
        if len(valid) else None,
        "cpa_tools": getattr(cpa, "__version__", "unknown"),
        "torch": torch.__version__,
        "setup_kwargs": SETUP_KWARGS,
        "model_kwargs": MODEL_KWARGS,
        "trainer_kwargs": TRAINER_KWARGS,
        "split_key": SPLIT_KEY,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(f"[train] done in {seconds / 60:.1f} min, last epoch {summary['last_epoch']}; saved to {out}", flush=True)
    print(json.dumps(summary["last_valid"], indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
