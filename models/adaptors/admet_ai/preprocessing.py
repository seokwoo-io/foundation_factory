"""Request -> validated list of SMILES (input order preserved)."""
from __future__ import annotations

from pathlib import Path

from fm_serve.adaptors import InferenceRequest, InvalidInput


def collect_smiles(request: InferenceRequest) -> list[str]:
    inline = request.inputs.get("smiles")
    csv_path = request.inputs.get("smiles_csv_path")
    if inline is None and csv_path is None:
        raise InvalidInput("provide inputs.smiles (list of strings) or inputs.smiles_csv_path")
    smiles: list[str] = []
    if inline is not None:
        if isinstance(inline, str):
            inline = [inline]
        if not isinstance(inline, list) or not all(isinstance(s, str) for s in inline):
            raise InvalidInput("inputs.smiles must be a list of strings")
        smiles += inline
    if csv_path is not None:
        import pandas as pd

        path = Path(str(csv_path))
        if not path.is_file():
            raise InvalidInput(f"inputs.smiles_csv_path '{csv_path}' does not exist")
        column = str(request.param("smiles_column", "smiles"))
        try:
            frame = pd.read_csv(path)
        except Exception as exc:
            raise InvalidInput(f"cannot read CSV '{csv_path}': {type(exc).__name__}: {exc}") from exc
        if column not in frame.columns:
            raise InvalidInput(f"'{csv_path}' has no column '{column}'; columns: {list(frame.columns)[:20]}")
        smiles += [str(s) for s in frame[column].tolist()]
    smiles = [s.strip() for s in smiles]
    if not smiles:
        raise InvalidInput("no SMILES given")
    if any(not s for s in smiles):
        raise InvalidInput("empty SMILES string in the input")
    return smiles


def check_smiles(smiles: list[str]) -> None:
    """Reject invalid SMILES up front so that output rows always match input rows."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    bad = [s for s in smiles if Chem.MolFromSmiles(s) is None]
    if bad:
        shown = ", ".join(repr(s) for s in bad[:5])
        raise InvalidInput(f"{len(bad)} SMILES could not be parsed by RDKit: {shown}" + (" ..." if len(bad) > 5 else ""))
