"""Layer-wise hidden states and latent-intervention optimisation for Tahoe-x1.

Why this lives inside the adapter
---------------------------------
fm-serve runs each model in its own sandbox process and returns JSON plus file
artifacts. A gradient cannot cross that boundary: there is no way to backprop
from the caller's process into a model held in another one. So the whole
optimisation loop has to run here, next to the weights, and only its result
(the intervention tensor and the trajectory) is returned.

What the hooks see
------------------
``model.transformer_encoder.layers`` is an ``nn.ModuleList`` of ``n_layers``
blocks. A forward hook on block ``i`` yields that block's output, shape
``(batch, seq_len, d_model)``. Token 0 is the CLS position, which is what the
model pools into a cell representation (``cell_emb_style == "cls"``).

One detail matters for interpretation and is verified by
``verify_cls_identity``: the model's returned ``cell_emb`` is **not** the raw
CLS of the last block. It is that CLS *after* the encoder's final norm:

    cell_emb == transformer_encoder.norm(layers[-1] output)[:, 0, :]

(measured max abs difference 0.0; without the norm the difference is ~15).
Hidden activations and the output representation are therefore different
objects, and this module keeps them labelled apart.
"""
from __future__ import annotations

import json
import math
import time
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from fm_serve.adaptors import (
    AdapterError,
    Artifact,
    InferenceRequest,
    InferenceResult,
    InvalidInput,
)
from fm_serve.adaptors.io import save_matrix


# ---------------------------------------------------------------------------
# layer access
# ---------------------------------------------------------------------------


def layer_stack(model: Any) -> torch.nn.ModuleList:
    enc = getattr(model, "transformer_encoder", None)
    layers = getattr(enc, "layers", None)
    if layers is None:
        raise AdapterError(
            "this checkpoint does not expose transformer_encoder.layers; "
            "hidden-state extraction is not supported for it"
        )
    return layers


def final_norm(model: Any) -> Callable[[torch.Tensor], torch.Tensor] | None:
    enc = getattr(model, "transformer_encoder", None)
    if enc is None or not getattr(enc, "use_norm", False):
        return None
    return getattr(enc, "norm", None)


def layer_descriptor(model: Any) -> dict[str, Any]:
    """Structure metadata a caller needs to address layers meaningfully."""
    layers = layer_stack(model)
    return {
        "stack_attribute": "transformer_encoder.layers",
        "n_layers": len(layers),
        "layer_names": [f"transformer_encoder.layers.{i}" for i in range(len(layers))],
        "block_type": type(layers[0]).__name__,
        "d_model": int(model.d_model),
        "hidden_shape": "(batch, seq_len, d_model)",
        "cls_token_index": 0,
        "cell_emb_style": str(model.cell_emb_style),
        "has_final_norm": final_norm(model) is not None,
        "output_embedding_definition": (
            "transformer_encoder.norm(layers[-1])[:, 0, :] when a final norm is "
            "present, otherwise layers[-1][:, 0, :]. The raw CLS of the last "
            "block is NOT the output embedding."
        ),
        "gradients_supported": True,
        "gradient_scope": (
            "gradients flow to an intervention tensor injected by a forward "
            "hook; model weights are frozen with requires_grad_(False) and are "
            "asserted to receive no gradient"
        ),
    }


def resolve_layer(model: Any, spec: Any) -> int:
    """Accept an int index (negative allowed) or a full layer name."""
    n = len(layer_stack(model))
    if isinstance(spec, str) and spec.strip().lstrip("-").isdigit():
        spec = int(spec)
    if isinstance(spec, str):
        name = spec.strip()
        names = [f"transformer_encoder.layers.{i}" for i in range(n)]
        if name in names:
            return names.index(name)
        raise InvalidInput(f"unknown layer {spec!r}; expected one of {names}")
    idx = int(spec)
    if idx < 0:
        idx += n
    if not (0 <= idx < n):
        raise InvalidInput(f"layer index {spec} out of range for {n} layers")
    return idx


# ---------------------------------------------------------------------------
# batching
# ---------------------------------------------------------------------------


def _unwrap(out: Any) -> torch.Tensor:
    return out[0] if isinstance(out, (tuple, list)) else out


def _rewrap(out: Any, tensor: torch.Tensor) -> Any:
    if isinstance(out, (tuple, list)):
        return (tensor,) + tuple(out[1:])
    return tensor


def build_loader(adata: Any, vocab: Any, collator_cfg: Any, request: InferenceRequest):
    from tahoe_x1.utils.util import loader_from_adata

    collator_cfg["do_mlm"] = False
    workers = int(request.param("num_workers", 0))
    return loader_from_adata(
        adata=adata,
        collator_cfg=collator_cfg,
        vocab=vocab,
        batch_size=int(request.param("batch_size", 32)),
        max_length=int(request.param("max_length", collator_cfg["max_length"])),
        gene_ids=adata.var["id_in_vocab"].to_numpy(),
        num_workers=workers,
        prefetch_factor=8 if workers else None,
    )


def _batch_to_device(batch: dict, pad_token_id: int, device: str = "cuda") -> dict:
    genes = batch["gene"].to(device)
    return {
        "genes": genes,
        "values": batch["expr"].to(device),
        "gen_masks": batch["gen_mask"].to(device),
        "key_padding_mask": ~genes.eq(pad_token_id),
        "drug_ids": batch["drug_ids"].to(device) if "drug_ids" in batch else None,
    }


def _autocast(model_cfg: Any):
    mapping = {
        "fp32": torch.float32, "amp_bf16": torch.bfloat16, "amp_fp16": torch.float16,
        "fp16": torch.float16, "bf16": torch.bfloat16,
    }
    dtype = mapping.get(str(model_cfg.get("precision", "amp_bf16")), torch.bfloat16)
    enabled = dtype is not torch.float32
    return torch.amp.autocast(enabled=enabled, dtype=dtype, device_type="cuda")


# ---------------------------------------------------------------------------
# task: hidden_states
# ---------------------------------------------------------------------------


def run_hidden_states(
    model: Any, vocab: Any, model_cfg: Any, collator_cfg: Any,
    adata: Any, info: dict, request: InferenceRequest,
) -> InferenceResult:
    """Extract per-cell activations at one or more layers.

    Sequence positions are pooled to one vector per cell. ``cls`` takes token 0
    (what the model itself pools) and ``mean`` averages non-padding positions.
    Which one was used is recorded, because the two are different quantities.
    """
    desc = layer_descriptor(model)
    requested = request.inputs.get("layers")
    if requested is None:
        requested = [desc["n_layers"] - 1]
    if not isinstance(requested, (list, tuple)):
        requested = [requested]
    idxs = sorted({resolve_layer(model, s) for s in requested})
    pooling = str(request.param("pooling", "cls"))
    if pooling not in ("cls", "mean"):
        raise InvalidInput(f"pooling must be 'cls' or 'mean', got {pooling!r}")
    apply_final_norm = bool(request.param("apply_final_norm", False))
    norm_fn = final_norm(model) if apply_final_norm else None

    layers = layer_stack(model)
    seed = int(request.param("seed", 0))
    torch.manual_seed(seed)
    loader = build_loader(adata, vocab, collator_cfg, request)

    caught: dict[int, torch.Tensor] = {}

    def make_hook(i: int):
        def hook(_m, _inp, out):
            caught[i] = _unwrap(out)
        return hook

    handles = [layers[i].register_forward_hook(make_hook(i)) for i in idxs]
    pooled: dict[int, list[torch.Tensor]] = {i: [] for i in idxs}
    cell_embs: list[torch.Tensor] = []
    t0 = time.time()
    try:
        with torch.no_grad(), _autocast(model_cfg):
            for batch in loader:
                fwd = _batch_to_device(batch, collator_cfg["pad_token_id"])
                out = model(**fwd, skip_decoders=True)
                cell_embs.append(out["cell_emb"].detach().float().cpu())
                mask = fwd["key_padding_mask"]
                for i in idxs:
                    h = caught[i].float()
                    if norm_fn is not None:
                        h = norm_fn(h.to(caught[i].dtype)).float()
                    if pooling == "cls":
                        v = h[:, desc["cls_token_index"], :]
                    else:
                        m = mask.unsqueeze(-1).to(h.dtype)
                        v = (h * m).sum(1) / m.sum(1).clamp_min(1.0)
                    pooled[i].append(v.detach().cpu())
                caught.clear()
    finally:
        for h in handles:
            h.remove()

    artifacts = []
    stats: dict[str, Any] = {}
    rows = list(adata.obs_names)
    for i in idxs:
        mat = torch.cat(pooled[i]).numpy().astype(np.float32)
        if not np.isfinite(mat).all():
            raise AdapterError(f"layer {i} produced non-finite activations")
        artifacts += save_matrix(
            request.output_dir, f"hidden_layer_{i}", mat, rows=rows,
            description=(
                f"activations at transformer_encoder.layers.{i}, pooled by "
                f"{pooling}; one row per cell in input order; NOT L2-normalised"
            ),
        )
        stats[f"layer_{i}"] = {
            "shape": list(mat.shape),
            "mean_norm": float(np.linalg.norm(mat, axis=1).mean()),
            "std": float(mat.std()),
            "min": float(mat.min()),
            "max": float(mat.max()),
        }

    emb = torch.cat(cell_embs).numpy().astype(np.float32)
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-12)
    artifacts += save_matrix(
        request.output_dir, "cell_embeddings", emb, rows=rows,
        description="the model's own output embedding (L2-normalised), for reference",
    )

    return InferenceResult(
        outputs={
            "n_cells": int(emb.shape[0]),
            "layers": idxs,
            "pooling": pooling,
            "applied_final_norm": norm_fn is not None,
            "d_model": desc["d_model"],
            "layer_stats": stats,
        },
        artifacts=artifacts,
        metadata={**info, "layer_structure": desc, "seed": seed,
                  "seconds": round(time.time() - t0, 3)},
    )


def module_tree(model: Any, *, max_depth: int = 3, max_children: int = 24) -> dict[str, Any]:
    """The checkpoint's real module tree, for architecture-aware display.

    Read from the loaded ``nn.Module`` rather than from a diagram, so a caller
    that draws this is drawing what is actually executing. Only names, types,
    parameter counts and declared tensor shapes are reported; no activations,
    so this is cheap and needs no forward pass.

    Depth is capped because a transformer's leaf count is in the thousands and
    a caller that wants one block's interior should ask for that block. A node
    whose children were not expanded says so with ``truncated``.
    """
    import torch.nn as nn

    def shapes(mod: Any) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for name, p in mod.named_parameters(recurse=False):
            out[name] = list(p.shape)
        return out

    def walk(name: str, mod: Any, depth: int) -> dict[str, Any]:
        children = list(mod.named_children())
        node: dict[str, Any] = {
            "name": name,
            "type": type(mod).__name__,
            "n_parameters": sum(p.numel() for p in mod.parameters()),
            "param_shapes": shapes(mod),
            "n_children": len(children),
            "children": [],
            "truncated": False,
        }
        # An nn.ModuleList of identical blocks is reported once with a count:
        # 4 or 24 structurally identical blocks carry no extra information, and
        # expanding them all would bury the parts that differ.
        if isinstance(mod, (nn.ModuleList, nn.Sequential)) and children:
            types = {type(c).__name__ for _, c in children}
            if len(types) == 1 and len(children) > 2:
                node["repeated_block"] = {
                    "count": len(children),
                    "type": next(iter(types)),
                }
                if depth < max_depth:
                    node["children"] = [walk(f"{name}.0", children[0][1], depth + 1)]
                else:
                    node["truncated"] = True
                return node
        if depth >= max_depth:
            node["truncated"] = len(children) > 0
            return node
        for i, (cname, child) in enumerate(children):
            if i >= max_children:
                node["truncated"] = True
                break
            node["children"].append(walk(f"{name}.{cname}" if name else cname, child, depth + 1))
        return node

    root = walk("", model, 0)
    root["name"] = type(model).__name__
    return {
        "root": root,
        "max_depth": max_depth,
        "n_parameters_total": root["n_parameters"],
        "source": "torch nn.Module introspection on the loaded checkpoint",
    }


def verify_cls_identity(
    model: Any, vocab: Any, model_cfg: Any, collator_cfg: Any,
    adata: Any, request: InferenceRequest,
) -> dict[str, Any]:
    """Check that the documented cell_emb identity actually holds.

    Returned as part of ``layer_report`` so a caller can confirm the claim on
    the running checkpoint instead of trusting this docstring.
    """
    layers = layer_stack(model)
    norm_fn = final_norm(model)
    loader = build_loader(adata[: int(request.param("probe_cells", 8))], vocab, collator_cfg, request)
    caught: dict[str, torch.Tensor] = {}

    def hook(_m, _inp, out):
        caught["last"] = _unwrap(out)

    handle = layers[-1].register_forward_hook(hook)
    try:
        with torch.no_grad(), _autocast(model_cfg):
            batch = next(iter(loader))
            fwd = _batch_to_device(batch, collator_cfg["pad_token_id"])
            out = model(**fwd, skip_decoders=True)
            ce = out["cell_emb"].float()
            raw_cls = caught["last"].float()[:, 0, :]
            result = {
                "raw_cls_vs_cell_emb_max_abs_diff": float((raw_cls - ce).abs().max()),
            }
            if norm_fn is not None:
                normed = norm_fn(caught["last"]).float()[:, 0, :]
                result["normed_cls_vs_cell_emb_max_abs_diff"] = float((normed - ce).abs().max())
                result["identity_holds"] = bool(torch.allclose(normed, ce, atol=1e-2))
            else:
                result["identity_holds"] = bool(torch.allclose(raw_cls, ce, atol=1e-2))
    finally:
        handle.remove()
    return result


# ---------------------------------------------------------------------------
# therapeutic objectives
# ---------------------------------------------------------------------------


def _cosine_to_target(emb: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (1.0 - F.cosine_similarity(emb, target.expand_as(emb), dim=-1)).mean()


OBJECTIVES: dict[str, str] = {
    "target_embedding_cosine": (
        "Move the output cell embedding toward a caller-supplied target vector "
        "(cosine distance). The target must come from somewhere defensible - "
        "e.g. the measured embedding of cells in a desired experimental state. "
        "This objective does not know whether the target is therapeutic."
    ),
    "direction_projection": (
        "Move the output embedding along a caller-supplied unit direction, "
        "maximising the projection. Use when a state-transition direction is "
        "known but the endpoint is not."
    ),
}


def build_objective(name: str, target: torch.Tensor | None) -> Callable[[torch.Tensor], torch.Tensor]:
    if name == "target_embedding_cosine":
        if target is None:
            raise InvalidInput("objective 'target_embedding_cosine' needs inputs.target_vector")
        return lambda emb: _cosine_to_target(emb, target)
    if name == "direction_projection":
        if target is None:
            raise InvalidInput("objective 'direction_projection' needs inputs.target_vector")
        unit = F.normalize(target, dim=-1)
        return lambda emb: (-(F.normalize(emb, dim=-1) * unit.expand_as(emb)).sum(-1)).mean()
    raise InvalidInput(
        f"unknown objective {name!r}; supported: {sorted(OBJECTIVES)}"
    )


# ---------------------------------------------------------------------------
# task: optimize_intervention
# ---------------------------------------------------------------------------


def run_optimize_intervention(
    model: Any, vocab: Any, model_cfg: Any, collator_cfg: Any,
    adata: Any, info: dict, request: InferenceRequest,
) -> InferenceResult:
    r"""Optimise an additive intervention at one layer.

    Solves, with the model's weights frozen,

        argmin_{dh}  L_therapeutic(E(x; h_l + dh)) + l1 * ||dh||_1 + l2 * ||dh||_2^2

    subject to an optional L2 norm cap on ``dh``. Only ``dh`` is a parameter;
    the loop asserts that no model parameter receives a gradient, so this
    cannot silently become fine-tuning.

    The intervention is shared across cells and sequence positions by default
    (shape ``(1, 1, d_model)``), which makes it a statement about the layer's
    representation rather than about one cell.
    """
    desc = layer_descriptor(model)
    layer_idx = resolve_layer(model, request.inputs.get("layer", desc["n_layers"] - 1))
    objective_name = str(request.param("objective", "target_embedding_cosine"))

    tv = request.inputs.get("target_vector")
    target = None
    if tv is not None:
        if isinstance(tv, str):
            arr = np.load(tv)
        else:
            arr = np.asarray(tv, dtype=np.float32)
        arr = np.asarray(arr, dtype=np.float32).reshape(-1)
        if arr.shape[0] != desc["d_model"]:
            raise InvalidInput(
                f"target_vector has dim {arr.shape[0]}, model d_model is {desc['d_model']}"
            )
        target = torch.from_numpy(arr).to("cuda")

    loss_fn = build_objective(objective_name, target)

    steps = int(request.param("steps", 100))
    lr = float(request.param("lr", 0.05))
    l1 = float(request.param("l1", 1e-3))
    l2 = float(request.param("l2", 1e-3))
    max_norm = request.param("max_norm", None)
    max_norm = float(max_norm) if max_norm is not None else None
    seed = int(request.param("seed", 0))
    scope = str(request.param("scope", "shared"))
    if scope not in ("shared", "per_position"):
        raise InvalidInput("scope must be 'shared' or 'per_position'")

    torch.manual_seed(seed)
    loader = build_loader(adata, vocab, collator_cfg, request)
    batches = [_batch_to_device(b, collator_cfg["pad_token_id"]) for b in loader]
    if not batches:
        raise InvalidInput("no cells to optimise over")
    max_batches = int(request.param("max_batches", 1))
    batches = batches[:max_batches]

    # Freeze the model. This is the line that keeps this an intervention
    # search rather than fine-tuning.
    for p in model.parameters():
        p.requires_grad_(False)
    n_trainable = sum(1 for p in model.parameters() if p.requires_grad)
    if n_trainable:
        raise AdapterError(f"{n_trainable} model parameters are still trainable; refusing to run")

    seq_len = batches[0]["genes"].shape[1]
    shape = (1, 1, desc["d_model"]) if scope == "shared" else (1, seq_len, desc["d_model"])
    delta = torch.zeros(*shape, device="cuda", dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    layers = layer_stack(model)

    def inject(_m, _inp, out):
        t = _unwrap(out)
        return _rewrap(out, t + delta.to(t.dtype))

    baseline_loss = None
    trajectory: list[dict[str, float]] = []
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    # baseline: the objective with no intervention
    with torch.no_grad(), _autocast(model_cfg):
        embs = [model(**b, skip_decoders=True)["cell_emb"].float() for b in batches]
        baseline_loss = float(loss_fn(torch.cat(embs)))

    handle = layers[layer_idx].register_forward_hook(inject)
    diverged = None
    try:
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            with _autocast(model_cfg):
                embs = [model(**b, skip_decoders=True)["cell_emb"].float() for b in batches]
            emb = torch.cat(embs)
            therapeutic = loss_fn(emb)
            reg_l1 = delta.abs().mean()
            reg_l2 = delta.pow(2).mean()
            loss = therapeutic + l1 * reg_l1 + l2 * reg_l2
            if not torch.isfinite(loss):
                diverged = f"non-finite loss at step {step}"
                break
            loss.backward()
            if delta.grad is None or not torch.isfinite(delta.grad).all():
                diverged = f"non-finite or missing gradient at step {step}"
                break
            gnorm = float(delta.grad.norm())
            # A model parameter receiving a gradient would mean the freeze leaked.
            leaked = [n for n, p in model.named_parameters() if p.grad is not None]
            if leaked:
                raise AdapterError(
                    f"model parameters received gradients ({leaked[:3]}); the freeze leaked"
                )
            opt.step()
            if max_norm is not None:
                with torch.no_grad():
                    n = delta.norm()
                    if float(n) > max_norm:
                        delta.mul_(max_norm / n)
            trajectory.append({
                "step": step,
                "loss": float(loss),
                "therapeutic": float(therapeutic),
                "l1": float(reg_l1),
                "l2": float(reg_l2),
                "grad_norm": gnorm,
                "delta_norm": float(delta.norm()),
            })
    finally:
        handle.remove()

    if not trajectory and diverged:
        raise AdapterError(f"optimisation failed: {diverged}")

    final = trajectory[-1] if trajectory else {}
    improvement = (baseline_loss - final.get("therapeutic", baseline_loss)) if trajectory else 0.0

    # The resulting intervention, plus the embedding it produces.
    handle = layers[layer_idx].register_forward_hook(inject)
    try:
        with torch.no_grad(), _autocast(model_cfg):
            after = torch.cat([model(**b, skip_decoders=True)["cell_emb"].float() for b in batches])
    finally:
        handle.remove()
    with torch.no_grad(), _autocast(model_cfg):
        before = torch.cat([model(**b, skip_decoders=True)["cell_emb"].float() for b in batches])

    d = delta.detach().float().cpu().numpy().astype(np.float32)
    artifacts = save_matrix(
        request.output_dir, "intervention_delta", d.reshape(-1, desc["d_model"]),
        description=(
            f"optimised additive intervention at transformer_encoder.layers.{layer_idx}; "
            "a direction in that layer's activation space, NOT a biological mechanism"
        ),
    )
    emb_before = (before / before.norm(dim=-1, keepdim=True).clamp_min(1e-12)).cpu().numpy()
    emb_after = (after / after.norm(dim=-1, keepdim=True).clamp_min(1e-12)).cpu().numpy()
    artifacts += save_matrix(
        request.output_dir, "embedding_before", emb_before.astype(np.float32),
        description="output embedding without the intervention (L2-normalised)",
    )
    artifacts += save_matrix(
        request.output_dir, "embedding_after", emb_after.astype(np.float32),
        description="output embedding with the intervention applied (L2-normalised)",
    )
    traj_path = request.output_dir / "trajectory.json"
    traj_path.write_text(json.dumps(trajectory, indent=1))
    artifacts.append(
        Artifact(
            name="trajectory",
            path=str(traj_path),
            format="json",
            description="per-step loss, gradient norm and intervention norm",
        )
    )

    shift = float(np.linalg.norm(emb_after - emb_before, axis=1).mean())
    cos = float((emb_after * emb_before).sum(1).mean())

    return InferenceResult(
        outputs={
            "layer": layer_idx,
            "layer_name": f"transformer_encoder.layers.{layer_idx}",
            "objective": objective_name,
            "steps_run": len(trajectory),
            "steps_requested": steps,
            "diverged": diverged,
            "baseline_therapeutic_loss": baseline_loss,
            "final_therapeutic_loss": final.get("therapeutic"),
            "therapeutic_improvement": improvement,
            "final_loss": final.get("loss"),
            "final_grad_norm": final.get("grad_norm"),
            "delta_norm": final.get("delta_norm"),
            "delta_shape": list(d.shape),
            "scope": scope,
            "embedding_shift_l2_mean": shift,
            "embedding_cosine_before_after": cos,
            "n_cells": int(emb_before.shape[0]),
            "model_params_trainable": 0,
        },
        artifacts=artifacts,
        metadata={
            **info,
            "layer_structure": desc,
            "seed": seed,
            "hyperparameters": {"lr": lr, "l1": l1, "l2": l2, "max_norm": max_norm,
                                "steps": steps, "max_batches": max_batches},
            "objective_semantics": OBJECTIVES[objective_name],
            "gpu_peak_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
            "seconds": round(time.time() - t0, 3),
            "interpretation": (
                "The optimised tensor is a direction in one layer's activation "
                "space that improves a stated objective under this model. It is "
                "not a validated biological mechanism and does not by itself "
                "name an intervention."
            ),
        },
    )
