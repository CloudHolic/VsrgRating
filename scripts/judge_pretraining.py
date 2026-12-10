"""Judge the pretraining configurations from their per-seed scores on one part.

uv run scripts/judge_pretraining.py +experiment=judge_stage1 part=valid
uv run scripts/judge_pretraining.py name=judge_pair part=valid paired_seeds=true \
	'+gains.mlm_load=[runs/a,runs/b,runs/c]' '+gains.scratch=[runs/d,runs/e,runs/f]'
"""

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import typer
from scipy import stats

from vsrgrating.config import compose_config
from vsrgrating.tracking import run_output, write_metrics

CONFIGS = ("mlm_load", "mlm", "load", "scratch")
# (minuend, subtrahend, what the difference measures); fixed before any valid score is read.
COMPARISONS = (
	("mlm_load", "scratch", "pretraining"),
	("mlm_load", "load", "mlm"),
	("mlm_load", "mlm", "load"),
	("mlm", "scratch", "mlm_alone"),
	("load", "scratch", "load_alone"),
)
# A difference counts when it clears t*SE overall or on 5K + 6K and falls below -t*SE on
# neither 4K nor 7K.
GAIN_SUBSETS = ("all", "5K+6K")
GUARD_SUBSETS = ("4K", "7K")
SUBSETS = ("all", "5K+6K", "4K", "5K", "6K", "7K", "8K")
CONFIDENCE = 0.95


@dataclass(frozen=True)
class Scores:
	"""One configuration's seeds on one part."""

	totals: dict[str, np.ndarray]
	blocks: dict[str, np.ndarray]
	persons: dict[str, np.ndarray]
	person_ids: dict[str, np.ndarray]
	collapsed: np.ndarray


def main(overrides: Annotated[list[str] | None, typer.Argument()] = None) -> None:
	overrides = overrides or []
	cfg = compose_config("judge_pretraining", overrides)
	part = str(cfg.part)

	names, comparisons = configurations(cfg.gains)
	paired = bool(cfg.paired_seeds)

	scores = {name: read_scores([Path(d) for d in cfg.gains[name]], part) for name in names}
	tags = {f"gains.{name}": ",".join(cfg.gains[name]) for name in names}
	tags["paired_seeds"] = str(paired)

	with run_output(cfg, overrides, part) as out:
		start = time.perf_counter()

		table = compare(scores, comparisons, paired)
		table.write_parquet(out / "judgment.parquet")

		metrics = verdicts(table, comparisons) | {
			f"collapsed.{name}": float(scores[name].collapsed.sum()) for name in names
		}
		metrics["runtime_s"] = time.perf_counter() - start
		write_metrics(out, tags, metrics, {})

	print(table.select("comparison", "subset", "diff", "se", "t_crit", "ratio", "separation"))
	print({k: v for k, v in metrics.items() if not k.startswith("collapsed")})


def configurations(gains: Mapping[str, object]) -> tuple[list[str], list[tuple[str, str, str]]]:
	"""The configurations given and the comparisons among them."""
	if unknown := set(gains) - set(CONFIGS):
		raise ValueError(f"unknown configurations {sorted(unknown)}; pick from {CONFIGS}")

	names = [name for name in CONFIGS if name in gains]
	comparisons = [c for c in COMPARISONS if c[0] in names and c[1] in names]
	if not comparisons:
		raise ValueError(f"nothing to compare among {names}")

	return names, comparisons


def read_scores(runs: list[Path], part: str) -> Scores:
	"""The seeds' `evaluate_gain.py` outputs for `part`."""
	totals: dict[str, list[float]] = {s: [] for s in SUBSETS}
	blocks: dict[str, list[np.ndarray]] = {s: [] for s in SUBSETS}
	persons: dict[str, list[np.ndarray]] = {s: [] for s in SUBSETS}
	ids: dict[str, np.ndarray] = {}
	collapsed = []

	for run in runs:
		folder = run / part

		record = pl.read_parquet(folder / "table.parquet")
		jack = pl.read_parquet(folder / "jackknife.parquet")
		gain = pl.read_parquet(folder / "persons.parquet")

		record_metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
		collapsed.append(float(record_metrics["metrics"]["collapsed_items"]))

		for subset in SUBSETS:
			totals[subset].append(float(record.filter(pl.col("subset") == subset)["total"][0]))
			blocks[subset].append(
				jack.filter(pl.col("subset") == subset).sort("block")["total"].to_numpy()
			)
			rows = gain.filter(pl.col("subset") == subset).sort("person_idx")

			if subset in ids and not np.array_equal(ids[subset], rows["person_idx"].to_numpy()):
				raise ValueError(f"{folder}: persons of {subset} differ between seeds")

			ids[subset] = rows["person_idx"].to_numpy()
			persons[subset].append(rows["gain"].to_numpy())

	return Scores(
		totals={s: np.array(v) for s, v in totals.items()},
		blocks={s: np.stack(v) for s, v in blocks.items()},
		persons={s: np.stack(v) for s, v in persons.items()},
		person_ids=ids,
		collapsed=np.array(collapsed),
	)


def compare(
	scores: dict[str, Scores], comparisons: Sequence[tuple[str, str, str]], paired: bool
) -> pl.DataFrame:
	"""Every comparison on every subset."""
	rows: list[dict[str, float | str]] = []

	for a, b, measure in comparisons:
		collapsed = float(scores[a].collapsed.sum() + scores[b].collapsed.sum())

		for subset in SUBSETS:
			rows.append(
				{"comparison": f"{a} - {b}", "measure": measure, "subset": subset}
				| difference(scores[a], scores[b], subset, paired)
				| {"collapsed": collapsed}
			)

	return pl.DataFrame(rows)


def difference(a: Scores, b: Scores, subset: str, paired: bool) -> dict[str, float | str]:
	"""The seed-mean difference A - B on `subset` and its standard error."""
	if not np.array_equal(a.person_ids[subset], b.person_ids[subset]):
		raise ValueError(f"the two configurations score different persons on {subset}")

	diff = float(a.totals[subset].mean() - b.totals[subset].mean())

	d_block = a.blocks[subset].mean(axis=0) - b.blocks[subset].mean(axis=0)
	g = d_block.size
	var_jack = g / (g - 1) * float(((d_block - d_block.mean()) ** 2).sum())

	d_person = a.persons[subset].mean(axis=0) - b.persons[subset].mean(axis=0)
	var_person = d_person.size * float(d_person.var(ddof=1))

	seed_diffs, paired_wins = "", float("nan")
	if paired:
		if a.totals[subset].size != b.totals[subset].size:
			raise ValueError(
				f"paired seeds need equal counts, got {a.totals[subset].size} and"
				f" {b.totals[subset].size}"
			)

		diffs = a.totals[subset] - b.totals[subset]
		seed_terms = [_seed_term(diffs)]
		seed_diffs = ",".join(f"{d:.0f}" for d in diffs)
		paired_wins = float((diffs > 0).sum())
	else:
		seed_terms = [_seed_term(s.totals[subset]) for s in (a, b)]

	var_seed = sum(term for term, _ in seed_terms)
	var = var_jack + var_person + var_seed
	se = float(np.sqrt(var))

	welch = sum(term**2 / (n - 1) for term, n in seed_terms if n > 1 and term > 0)
	df = var**2 / welch if welch > 0 else float("inf")
	t_crit = float(stats.t.ppf(0.5 + CONFIDENCE / 2, df))

	return {
		"diff": diff,
		"se_jackknife": float(np.sqrt(var_jack)),
		"se_person": float(np.sqrt(var_person)),
		"se_seed": float(np.sqrt(var_seed)),
		"se": se,
		"df": float(df),
		"t_crit": t_crit,
		"ratio": diff / se,
		"seeds_a": float(a.totals[subset].size),
		"seeds_b": float(b.totals[subset].size),
		"separation": _separation(a.totals[subset], b.totals[subset]),
		"paired": float(paired),
		"seed_diffs": seed_diffs,
		"paired_wins": paired_wins,
	}


def verdicts(table: pl.DataFrame, comparisons: Sequence[tuple[str, str, str]]) -> dict[str, float]:
	"""1 when a comparison counts, 0 when it does not, NaN when a configuration has fewer than
	two seeds or a compared run has collapsed items (the judgment is held)."""
	out = {}

	for a, b, measure in comparisons:
		rows = table.filter(pl.col("comparison") == f"{a} - {b}")
		row = {r["subset"]: r for r in rows.iter_rows(named=True)}
		held = row["all"]["collapsed"] > 0 or min(row["all"]["seeds_a"], row["all"]["seeds_b"]) < 2

		gains = any(row[s]["diff"] > row[s]["t_crit"] * row[s]["se"] for s in GAIN_SUBSETS)
		harms = any(row[s]["diff"] < -row[s]["t_crit"] * row[s]["se"] for s in GUARD_SUBSETS)
		out[f"counts.{measure}"] = float("nan") if held else float(gains and not harms)

	return out


def _seed_term(totals: np.ndarray) -> tuple[float, int]:
	n = totals.size
	if n < 2:
		return float("nan"), n

	return float(totals.var(ddof=1)) / n, n


def _separation(a: np.ndarray, b: np.ndarray) -> str:
	if a.min() > b.max():
		return "a"
	if b.min() > a.max():
		return "b"

	return ""


if __name__ == "__main__":
	typer.run(main)
