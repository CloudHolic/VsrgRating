"""The pspline response-scale transform G of a fitted CNRM run in NumPy."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np


@dataclass(frozen=True)
class PSpline:
	"""G(x) = 1 - exp(-I(log(1 - x))) with I(s) = int_s^0 q."""

	knots: np.ndarray
	q: np.ndarray
	tail: np.ndarray

	@classmethod
	def from_run(cls, run: Path) -> Self:
		"""The transform in `run`/transform.json."""
		record = json.loads((run / "transform.json").read_text(encoding="utf-8"))
		if record["kind"] != "pspline":
			raise ValueError(f"{run} has a {record['kind']} transform, not pspline")

		knots = np.asarray(record["knots"], dtype=float)
		if knots[-1] != 0.0:
			raise ValueError(f"{run}'s knots end at {knots[-1]}, not 0")

		q = np.exp(np.asarray(record["raw"], dtype=float))
		area = (q[1:] + q[:-1]) / 2.0 * np.diff(knots)
		tail = np.concatenate([np.cumsum(area[::-1])[::-1], [0.0]])

		return cls(knots, q, tail)

	def g(self, x: np.ndarray) -> np.ndarray:
		"""G at responses 0 <= x <= 1."""
		with np.errstate(divide="ignore"):
			s = np.log1p(-np.asarray(x, dtype=float))

		inner = np.maximum(s, self.knots[0])
		j = np.clip(np.searchsorted(self.knots, inner) - 1, 0, self.knots.size - 2)
		q_s = np.interp(inner, self.knots, self.q)
		inside = (q_s + self.q[j + 1]) / 2.0 * (self.knots[j + 1] - inner) + self.tail[j + 1]
		below = self.tail[0] + self.q[0] * (self.knots[0] - s)

		return -np.expm1(-np.where(s < self.knots[0], below, inside))

	def g_inv(self, z: np.ndarray) -> np.ndarray:
		"""The response x with G(x) = z, for 0 <= z <= 1."""
		with np.errstate(divide="ignore"):
			area = -np.log1p(-np.asarray(z, dtype=float))

		inner = np.minimum(area, self.tail[0])
		j = np.clip(np.searchsorted(-self.tail, -inner, side="right") - 1, 0, self.knots.size - 2)

		rest = inner - self.tail[j + 1]
		slope = (self.q[j + 1] - self.q[j]) / (self.knots[j + 1] - self.knots[j])
		root = np.sqrt(np.maximum(self.q[j + 1] ** 2 - 2.0 * slope * rest, 0.0))
		inside = self.knots[j + 1] - 2.0 * rest / (self.q[j + 1] + root)
		below = self.knots[0] - (area - self.tail[0]) / self.q[0]

		return -np.expm1(np.where(area > self.tail[0], below, inside))
