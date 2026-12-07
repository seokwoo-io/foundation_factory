"""Request -> validated list of perturbations for GEARS. Standard library only."""
from __future__ import annotations

from typing import Any, Collection

from fm_serve.adaptors import InferenceRequest, InvalidInput

MAX_GENES_PER_PERTURBATION = 2  # GEARS is trained on single and two-gene perturbations
_EXAMPLE = '[["FEV"], ["FEV", "AHR"]]'


def perturbation_name(genes: list[str]) -> str:
    return "+".join(genes)


def parse_perturbations(request: InferenceRequest, known_genes: Collection[str]) -> list[list[str]]:
    """Validate ``inputs.perturbations`` and return it as a list of gene-symbol lists.

    Each entry is a list of 1-2 gene symbols; a string ("FEV" or "FEV+AHR") is
    accepted as shorthand. Exact repeats of a perturbation are dropped.
    """
    raw = request.require_input("perturbations")
    if isinstance(raw, str) or not isinstance(raw, (list, tuple)) or not raw:
        raise InvalidInput(f"inputs.perturbations must be a non-empty list of gene-symbol lists, e.g. {_EXAMPLE}")

    perturbations: list[list[str]] = []
    seen: set[str] = set()
    for i, item in enumerate(raw):
        if isinstance(item, str):
            item = item.split("+")
        if not isinstance(item, (list, tuple)) or not item or not all(isinstance(g, str) for g in item):
            raise InvalidInput(
                f"inputs.perturbations[{i}] must be a non-empty list of gene symbols (strings), e.g. {_EXAMPLE}"
            )
        genes = [g.strip() for g in item]
        if any(not g for g in genes):
            raise InvalidInput(f"inputs.perturbations[{i}] contains an empty gene symbol")
        if len(genes) > MAX_GENES_PER_PERTURBATION:
            raise InvalidInput(
                f"inputs.perturbations[{i}] has {len(genes)} genes; GEARS supports at most "
                f"{MAX_GENES_PER_PERTURBATION} genes per perturbation"
            )
        if len(set(genes)) != len(genes):
            raise InvalidInput(f"inputs.perturbations[{i}] repeats a gene: {genes}")
        name = perturbation_name(genes)
        if name not in seen:
            seen.add(name)
            perturbations.append(genes)

    unknown = sorted({g for genes in perturbations for g in genes if g not in known_genes})
    if unknown:
        shown = ", ".join(unknown[:50]) + (f", ... ({len(unknown) - 50} more)" if len(unknown) > 50 else "")
        hint = ""
        if "ctrl" in unknown:
            hint = " 'ctrl' is not a perturbation: the control mean is always returned."
        raise InvalidInput(
            f"{len(unknown)} gene(s) are not in the model's perturbation list ({len(known_genes)} genes with "
            f"GO annotations; HGNC symbols, case-sensitive): {shown}. Remove or correct them.{hint}"
        )
    return perturbations


def int_param(request: InferenceRequest, name: str, default: int, minimum: int, maximum: int | None = None) -> int:
    value: Any = request.param(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value:
        raise InvalidInput(f"params.{name} must be an integer, got {value!r}")
    value = int(value)
    if value < minimum or (maximum is not None and value > maximum):
        bound = f">= {minimum}" if maximum is None else f"between {minimum} and {maximum}"
        raise InvalidInput(f"params.{name} must be {bound}, got {value}")
    return value
