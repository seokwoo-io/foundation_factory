"""Request -> list of (id, sequence) ready for the ESM tokenizer."""
from __future__ import annotations

from pathlib import Path

from fm_serve.adaptors import InferenceRequest, InvalidInput

# 20 standard amino acids + ambiguity / rare codes the ESM vocabulary knows.
ALLOWED = set("ACDEFGHIKLMNPQRSTVWYXBUZO")


def read_fasta(path: str) -> list[tuple[str, str]]:
    p = Path(path)
    if not p.is_file():
        raise InvalidInput(f"inputs.fasta_path '{path}' does not exist")
    records: list[tuple[str, list[str]]] = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            records.append((line[1:].split()[0] if line[1:].strip() else f"seq_{len(records)}", []))
        elif records:
            records[-1][1].append(line)
        else:
            raise InvalidInput(f"'{path}' is not FASTA: sequence data before the first '>' header")
    if not records:
        raise InvalidInput(f"'{path}' contains no FASTA records")
    return [(rid, "".join(parts)) for rid, parts in records]


def collect_sequences(request: InferenceRequest, max_residues: int) -> list[tuple[str, str]]:
    inline = request.inputs.get("sequences")
    fasta = request.inputs.get("fasta_path")
    if inline is None and fasta is None:
        raise InvalidInput("provide inputs.sequences (list of strings) or inputs.fasta_path")
    pairs: list[tuple[str, str]] = []
    if inline is not None:
        if not isinstance(inline, list) or not all(isinstance(s, str) for s in inline):
            raise InvalidInput("inputs.sequences must be a list of strings")
        ids = request.inputs.get("ids")
        if ids is not None and len(ids) != len(inline):
            raise InvalidInput(f"inputs.ids has {len(ids)} entries for {len(inline)} sequences")
        pairs += [(str(ids[i]) if ids else f"seq_{i}", s) for i, s in enumerate(inline)]
    if fasta is not None:
        pairs += read_fasta(str(fasta))
    if not pairs:
        raise InvalidInput("no sequences given")
    if len({rid for rid, _ in pairs}) != len(pairs):
        raise InvalidInput("sequence ids must be unique")

    truncate = bool(request.param("truncate", False))
    cleaned: list[tuple[str, str]] = []
    for rid, seq in pairs:
        seq = seq.strip().upper().replace("*", "")
        if not seq:
            raise InvalidInput(f"sequence '{rid}' is empty")
        bad = sorted(set(seq) - ALLOWED)
        if bad:
            raise InvalidInput(f"sequence '{rid}' has characters outside the amino-acid alphabet: {bad}")
        if len(seq) > max_residues:
            if not truncate:
                raise InvalidInput(
                    f"sequence '{rid}' has {len(seq)} residues; the model context is {max_residues}. "
                    "Set params.truncate=true to embed the first residues only, or split the protein into domains."
                )
            seq = seq[:max_residues]
        cleaned.append((rid, seq))
    return cleaned
