"""Mapset-grouped folds, stratified by each mapset's rarest key mode."""

import hashlib
from collections import Counter

import numpy as np


def mapset_folds(set_ids: np.ndarray, keys: np.ndarray, n_folds: int, salt: str) -> np.ndarray:
	"""Each row's fold."""
	set_keys: dict[int, set[int]] = {}
	for set_id, key in zip(set_ids.tolist(), keys.tolist(), strict=True):
		set_keys.setdefault(set_id, set()).add(key)

	sets_with_key = Counter(key for found in set_keys.values() for key in found)
	strata: dict[int, list[int]] = {}

	for set_id, found in set_keys.items():
		stratum = min(found, key=lambda key: (sets_with_key[key], key))
		strata.setdefault(stratum, []).append(set_id)

	fold_of: dict[int, int] = {}
	dealt = 0

	for stratum in sorted(strata):
		for set_id in sorted(strata[stratum], key=lambda s: _order(salt, s)):
			fold_of[set_id] = dealt % n_folds
			dealt += 1

	return np.array([fold_of[s] for s in set_ids.tolist()], dtype=np.int64)


def _order(salt: str, set_id: int) -> bytes:
	return hashlib.blake2b(f"{salt}:{set_id}".encode(), digest_size=8).digest()
