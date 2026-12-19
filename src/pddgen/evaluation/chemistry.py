"""Evaluator-side chemistry metrics; no model loading or feature extraction."""

from itertools import combinations
from math import comb, fsum, sqrt


def rdkit_version() -> str:
    """Return the version to record alongside the molecular standardization policy."""
    try:
        from rdkit import rdBase
    except ImportError as exc:
        raise RuntimeError("RDKit is required for SMILES evaluation") from exc
    return rdBase.rdkitVersion


def describe_smiles(raw: str) -> dict | None:
    """Describe one complete SMILES, never picking a component from a mixture.

    Preserve isotopes, stereochemistry and tautomer identity in the parent. Use
    achiral Murcko scaffolds and binary Morgan fingerprints (radius 2, 2048 bits).
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator
        from rdkit.Chem.MolStandardize import rdMolStandardize
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except ImportError as exc:
        raise RuntimeError("RDKit with MolStandardize is required for SMILES evaluation") from exc

    # RDKit can accept a prefix before a newline or join dot-separated ring labels.
    if not isinstance(raw, str) or not raw or not raw.isascii() or not raw.isprintable():
        return None
    if " " in raw or "." in raw:
        return None
    params = Chem.SmilesParserParams()
    params.parseName = False
    params.allowCXSMILES = False
    params.sanitize = True
    try:
        mol = Chem.MolFromSmiles(raw, params)
        if mol is None or not mol.GetNumAtoms() or mol.HasQuery():
            return None
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() == 0:  # dummy / wildcard
                return None
            atom.SetAtomMapNum(0)

        parent = rdMolStandardize.Cleanup(mol)
        # Cleanup can disconnect metal salts even without a dot in the input.
        if len(Chem.GetMolFrags(parent)) != 1:
            return None
        parent = rdMolStandardize.Uncharger().uncharge(parent)
        Chem.SanitizeMol(parent)
        Chem.AssignStereochemistry(parent, cleanIt=True, force=True)
    except (ValueError, OverflowError):
        return None

    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=parent, includeChirality=False)
    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    return {
        "parent_id": Chem.MolToSmiles(parent, canonical=True, isomericSmiles=True),
        "scaffold_id": scaffold or None,
        "fingerprint": sorted(morgan.GetFingerprint(parent).GetOnBits()),
    }


def _bits(fingerprint) -> set[int]:
    if not isinstance(fingerprint, (list, set, frozenset)) or not fingerprint:
        raise ValueError("expected a nonempty list or set of fingerprint bits")
    if any(type(bit) is not int or bit < 0 for bit in fingerprint):
        raise ValueError("fingerprint bits must be nonnegative integers")
    return set(fingerprint)


def _similarity(a: set[int], b: set[int]) -> float:
    common = len(a & b)
    return common / (len(a) + len(b) - common)


def tanimoto(a, b) -> float:
    """Jaccard similarity of two nonempty binary fingerprints."""
    return _similarity(_bits(a), _bits(b))


def internal_diversity(fingerprints) -> float | None:
    """Mean Tanimoto distance over i < j, retaining repeated observations."""
    if len(fingerprints) < 2:
        return None
    bits = [_bits(fp) for fp in fingerprints]
    distances = (1.0 - _similarity(a, b) for a, b in combinations(bits, 2))
    return fsum(distances) / comb(len(bits), 2)


def frechet_distance(reference, generated) -> float | None:
    """Standard FCD (squared Gaussian Wasserstein distance) on ChemNet vectors."""
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("NumPy is required for Fréchet distance") from exc

    def matrix(rows):
        values = np.asarray(rows)
        if values.shape == (0,):
            return None
        if values.ndim != 2 or not values.shape[1] or values.dtype.kind not in "iuf":
            raise ValueError("expected a matrix of nonempty numeric ChemNet vectors")
        values = values.astype(np.float64, copy=False)
        if not np.isfinite(values).all():
            raise ValueError("ChemNet vectors must be finite")
        return values

    x, y = matrix(reference), matrix(generated)
    if x is None or y is None:
        return None
    if x.shape[1] != y.shape[1]:
        raise ValueError("reference and generated ChemNet vector dimensions differ")
    if min(len(x), len(y)) < 2:
        return None

    def factor(values, mean):
        # F.T @ F is the unbiased sample covariance. QR caps F at d rows.
        f = (values - mean) / sqrt(len(values) - 1)
        return np.linalg.qr(f, mode="r") if len(f) > f.shape[1] else f

    mx, my = x.mean(axis=0), y.mean(axis=0)
    a, b = factor(x, mx), factor(y, my)
    if len(a) < len(b):
        a, b = b, a
    # The covariance term is min ||A - Q B||_F² over Q.T @ Q = I. This
    # Procrustes form avoids singular inverses and subtracting nearly equal traces.
    u, _, vt = np.linalg.svd(a @ b.T, full_matrices=False)
    residual = a - u @ (vt @ b)
    return float(np.sum((mx - my) ** 2) + np.sum(residual ** 2))
