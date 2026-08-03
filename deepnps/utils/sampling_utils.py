"""Utilities for collecting unique molecules during model sampling."""

from typing import Any, Callable, Dict, List, Optional, Tuple

from rdkit import Chem


class UniqueSamplingError(RuntimeError):
    """Raised when the requested number of unique molecules cannot be collected."""


def canonicalize_generated_smiles(smiles: str) -> Optional[str]:
    """Return canonical isomeric SMILES, or ``None`` for an invalid molecule."""
    try:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return None
        canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
        if not canonical or Chem.MolFromSmiles(canonical) is None:
            return None
        return canonical
    except (TypeError, ValueError, RuntimeError):
        return None


def collect_unique_samples(
    sample_fn: Callable[[int], List[str]],
    num_unique: int,
    batch_size: Optional[int] = None,
    max_attempts: Optional[int] = None,
) -> Tuple[List[str], Dict[str, Any]]:
    """Sample until ``num_unique`` valid canonical molecules have been collected.

    Molecular identity is defined by RDKit canonical isomeric SMILES. The
    first occurrence of each molecule is retained. Sampling happens in
    batches, but the uniqueness set is updated as each result is processed.

    Args:
        sample_fn: Callable accepting a batch size and returning SMILES.
        num_unique: Number of unique valid molecules required.
        batch_size: Raw molecules requested per sampling round. By default,
            this is the smaller of ``num_unique`` and 500.
        max_attempts: Maximum number of raw generated molecules. By default,
            ``max(1000, 100 * num_unique)``.

    Returns:
        A pair containing canonical SMILES in first-seen order and sampling
        statistics.

    Raises:
        ValueError: If a numeric argument is invalid.
        UniqueSamplingError: If the target is not reached before the attempt
            limit, or if the sampler returns an empty batch.
    """
    if num_unique < 0:
        raise ValueError("num_unique must be non-negative")
    if num_unique == 0:
        return [], {
            "requested_unique": 0,
            "unique_collected": 0,
            "raw_generated": 0,
            "valid_generated": 0,
            "invalid_generated": 0,
            "duplicate_generated": 0,
            "rounds": 0,
        }

    if batch_size is None:
        batch_size = min(num_unique, 500)
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    if max_attempts is None:
        max_attempts = max(1000, 100 * num_unique)
    if max_attempts < num_unique:
        raise ValueError("max_attempts must be at least num_unique")

    unique_smiles: List[str] = []
    seen = set()
    raw_generated = 0
    valid_generated = 0
    invalid_generated = 0
    duplicate_generated = 0
    rounds = 0

    while len(unique_smiles) < num_unique and raw_generated < max_attempts:
        request_size = min(batch_size, max_attempts - raw_generated)
        raw_batch = sample_fn(request_size)
        rounds += 1
        if not raw_batch:
            break

        for raw_smiles in raw_batch:
            if raw_generated >= max_attempts:
                break
            raw_generated += 1
            canonical = canonicalize_generated_smiles(raw_smiles)
            if canonical is None:
                invalid_generated += 1
                continue
            valid_generated += 1
            if canonical in seen:
                duplicate_generated += 1
                continue
            seen.add(canonical)
            unique_smiles.append(canonical)
            if len(unique_smiles) == num_unique:
                break

    stats = {
        "requested_unique": num_unique,
        "unique_collected": len(unique_smiles),
        "raw_generated": raw_generated,
        "valid_generated": valid_generated,
        "invalid_generated": invalid_generated,
        "duplicate_generated": duplicate_generated,
        "rounds": rounds,
    }
    if len(unique_smiles) < num_unique:
        raise UniqueSamplingError(
            "Unable to collect {requested_unique} unique valid molecules: "
            "collected {unique_collected} after {raw_generated} raw samples "
            "({duplicate_generated} duplicates, {invalid_generated} invalid). "
            "Increase --max-sampling-attempts if appropriate.".format(**stats)
        )
    return unique_smiles, stats
