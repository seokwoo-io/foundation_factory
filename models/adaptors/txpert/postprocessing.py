"""TxPert raw predictions -> standard response."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fm_serve.adaptors import Artifact, InferenceResult
from fm_serve.adaptors.io import save_matrix, top_changes

MAX_INLINE = 25  # perturbations summarised inline; all of them are in summary.json


def _pearson(a, b) -> float | None:
    import numpy as np

    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.std() == 0 or b.std() == 0:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 4)


def build_prediction_result(raw: dict[str, Any], output_dir: Path, top_k: int) -> InferenceResult:
    import numpy as np

    pred, control, genes = raw["predicted"], raw["control"], raw["genes"]
    delta = pred - control[None, :]
    labels = [p["label"] for p in raw["perturbations"]]
    observed, mean_train_delta = raw["observed"], raw["mean_train_delta"]

    summaries = []
    for i, p in enumerate(raw["perturbations"]):
        item = {
            "perturbation": p["label"],
            "split": p["split"],
            "graph_neighbors": p["graph_neighbors"],
            "delta_l2": round(float(np.linalg.norm(delta[i])), 4),
            **top_changes(pred[i], control, genes, k=top_k),
        }
        if len(p["genes"]) > 1:
            item["note"] = "combination: the released K562 checkpoints were trained on single-gene knockdowns only"
        elif p["genes"][0] in genes:
            item["target_gene_delta"] = round(float(delta[i, genes.index(p["genes"][0])]), 4)
        obs = observed.get(p["label"])
        if obs is not None:
            # measured in the bundled Replogle K562 data; for split=train the model was fitted to it
            item["observed"] = {
                "n_cells": p["n_cells"],
                "pearson_delta": _pearson(delta[i], obs),
                "pearson_delta_mean_train_baseline": _pearson(mean_train_delta, obs),
            }
        summaries.append(item)

    artifacts = save_matrix(output_dir, "predicted_delta", delta, rows=labels, cols=genes,
                            description="predicted minus control expression (log1p-normalised), perturbations x genes")
    artifacts += save_matrix(output_dir, "predicted_expression", pred, rows=labels, cols=genes,
                             description="predicted post-perturbation expression (log1p of counts normalised to 4000), perturbations x genes")
    artifacts += save_matrix(output_dir, "control_expression", control[None, :], rows=["K562_control"], cols=genes,
                             description="K562 non-targeting control profile the delta is taken against")
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summaries))
    artifacts.append(Artifact(name="summary", path=str(summary_path), format="json",
                              description="per-perturbation summary for every requested perturbation"))

    return InferenceResult(
        outputs={
            "n_perturbations": len(labels),
            "n_genes": len(genes),
            "perturbations": summaries[:MAX_INLINE],
            "perturbations_truncated": len(summaries) > MAX_INLINE,
        },
        artifacts=artifacts,
        metadata=raw["metadata"],
    )


def build_listing_result(entries: list[dict[str, Any]], output_dir: Path, metadata: dict[str, Any]) -> InferenceResult:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "perturbations.json"
    path.write_text(json.dumps(entries))
    counts: dict[str, int] = {}
    for e in entries:
        counts[e["split"]] = counts.get(e["split"], 0) + 1
    return InferenceResult(
        outputs={
            "n_perturbations": len(entries),
            "counts_by_split": counts,
            "n_measured": sum(e["measured"] for e in entries),
            "n_with_graph_neighbors": sum(e["graph_neighbors"] > 0 for e in entries),
            "examples": {s: [e["gene"] for e in entries if e["split"] == s][:5] for s in counts},
        },
        artifacts=[Artifact(name="perturbations", path=str(path), format="json", shape=[len(entries)],
                            description="[{gene, split, measured, graph_neighbors}] for every gene the model accepts")],
        metadata=metadata,
    )
