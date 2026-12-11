"""Probe frozen chart encoders.

uv run --env-file .env scripts/probe_representations.py name=probe_representations
"""

import hashlib
import json
import math
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import torch
import typer
from omegaconf import DictConfig
from scipy.stats import t as student_t
from torch import Tensor
from torch.nn import functional

from vsrgrating.config import compose_config
from vsrgrating.data import locate_dataset
from vsrgrating.encoder.inputs import LayoutInput, chart_stats, layout_input, layouts, tokenize
from vsrgrating.encoder.network import (
	ChartEncoder,
	EncoderConfig,
	Posterior,
	Scaler,
	VectorScaler,
	collate,
	load_chart,
	load_items,
	load_posterior,
	token_batches,
)
from vsrgrating.tracking import run_output, write_metrics

RESPONSE = "acc"
OUTER_FOLDS = 10
INNER_FOLDS = 5
LAMBDAS = 10.0 ** np.arange(-1, 6)
# The representation block's penalty over the statistics block's; inf leaves the statistics alone.
RATIOS = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, math.inf)
CURVE_SIZES = (100, 300, 1000)
CURVE_REPEATS = 5
JACKKNIFE_BLOCKS = 30
DEV_MIN_RESPONSES = 50
COLLAPSED_SIGMA = 0.002
DIFFICULTY_Y = 0.95
CONFIDENCE = 0.95
SPLIT_SALT = "vsrgrating-probe-2026-12-10"
BLOCK_SALT = "vsrgrating-jackknife-2026-11-25"
STATS = "stats"
RANDOM = "random"
# Columns of the label matrix per target; alpha is scored as one rotation-invariant block.
TARGETS = {"beta": [0], "log_sigma": [1], "alpha_norm": [2], "d": [3], "alpha": [4, 5, 6]}
SUMMARIES = ("full", "mean_only")

type Choice = tuple[int | None, float, float]
type Key = tuple[str, str, int]
type Preds = dict[str, np.ndarray]


def main(overrides: Annotated[list[str] | None, typer.Argument()] = None) -> None:
	overrides = overrides or []
	cfg = compose_config("probe_representations", overrides)
	check_new(cfg, RESPONSE)
	start = time.perf_counter()

	device = torch.device("cuda")
	posterior = load_posterior(Path(cfg.posterior_run))
	items = item_table(cfg, posterior)
	inputs, chart_rows = read_inputs(Path(cfg.charts_root), items)

	reprs = encode_all(cfg, inputs, device, start)
	labels_t = labels(Path(cfg.posterior_run), items.filter(pl.col("in_t"))["item_idx"].to_numpy())

	t_rows = np.flatnonzero(items["in_t"].to_numpy())
	set_ids = items["beatmapset_id"].to_numpy()
	keys = items["keys"].to_numpy()

	with run_output(cfg, overrides, RESPONSE) as out:
		oof, chosen, layer_oof = probe_t(chart_rows, reprs, labels_t, set_ids, keys, t_rows, start)
		delta = delta_table(oof, labels_t, set_ids[t_rows], keys[t_rows])
		curve = curve_table(chart_rows, reprs, labels_t, set_ids, keys, t_rows, start)
		dev, dev_items = dev_check(cfg, items, chart_rows, reprs, set_ids, keys, start)

		r2_table(oof, chosen, labels_t).write_parquet(out / "r2.parquet")
		layers_table(layer_oof, labels_t).write_parquet(out / "layers.parquet")
		delta.write_parquet(out / "delta.parquet")
		curve.write_parquet(out / "curve.parquet")
		dev.write_parquet(out / "dev_check.parquet")

		tags = {
			**posterior.tags,
			"device": torch.cuda.get_device_name(device),
			"t_items": str(t_rows.size),
			"dev_check_items": str(dev_items),
		}
		metrics = verdicts(delta, "counts") | verdicts(dev, "dev_counts")
		metrics["runtime_s"] = time.perf_counter() - start
		write_metrics(out, tags, metrics, {})

	print(
		delta.filter(pl.col("summary") == "full").select(
			"config", "target", "delta_rand", "se", "t_crit", "delta_stats", "counts"
		)
	)


def check_new(cfg: DictConfig, label: str) -> None:
	"""Fails before any data is read when the local run already exists."""
	out = Path(cfg.runs_root) / cfg.name / label

	if not cfg.tracking.mlflow and out.exists():
		raise FileExistsError(f"{out} already holds a run")


def item_table(cfg: DictConfig, posterior: Posterior) -> pl.DataFrame:
	"""The posterior's T items, then the dev items with enough train responses."""
	split_dir = Path(cfg.split_root) / posterior.dataset_name / posterior.tags["dataset_hash"]
	table = load_items(posterior, split_dir, Path(cfg.charts_root), ("train", "dev")).table

	dataset = locate_dataset(Path(cfg.dataset_root), posterior.dataset_name)
	if dataset.name != posterior.tags["dataset_hash"]:
		raise ValueError(f"{dataset} is not the dataset the posterior was fitted on")
	counts = pl.read_parquet(dataset / "items.parquet").select("item_idx", "n_train")

	in_t = pl.col("item_idx").is_in(posterior.psi_t["item_idx"].implode())
	dev = (pl.col("part") == "dev") & (pl.col("n_train") >= DEV_MIN_RESPONSES)

	return (
		table.join(counts, on="item_idx", how="left", maintain_order="left")
		.with_columns(in_t.alias("in_t"))
		.filter(pl.col("in_t") | dev)
		.sort("in_t", "item_idx", descending=[True, False])
	)


def read_inputs(
	charts_root: Path, items: pl.DataFrame
) -> tuple[list[list[LayoutInput]], np.ndarray]:
	"""Every item's layout inputs as played, and its chart statistics."""
	inputs, rows = [], []

	for row in items.iter_rows(named=True):
		tokens = tokenize(load_chart(charts_root, row)[0])
		inputs.append([layout_input(tokens, m) for m in layouts(tokens.lanes)])
		rows.append(chart_stats(tokens))

	return inputs, np.stack(rows)


def labels(run: Path, item_idx: np.ndarray) -> np.ndarray:
	"""(items, 7): beta, log sigma, |alpha|, d at DIFFICULTY_Y and alpha, from the fit in `run`."""
	params = pl.DataFrame({"item_idx": item_idx}).join(
		pl.read_parquet(run / "items.parquet"), on="item_idx", how="left", maintain_order="left"
	)
	if params["beta"].null_count():
		raise ValueError(f"{run} lacks {params['beta'].null_count()} of the items")

	alpha = params.select("alpha_1", "alpha_2", "alpha_3").to_numpy()
	beta = params["beta"].to_numpy()
	sigma = params["sigma"].to_numpy()
	if (sigma < COLLAPSED_SIGMA).any():
		raise ValueError(f"{run} has collapsed sigma among the items")

	norm = np.linalg.norm(alpha, axis=1)
	d = (transform_g(run, DIFFICULTY_Y) - beta) / norm

	return np.column_stack([beta, np.log(sigma), norm, d, alpha])


def transform_g(run: Path, y: float) -> float:
	"""G(y) of the pspline transform in `run`/transform.json."""
	record = json.loads((run / "transform.json").read_text(encoding="utf-8"))
	if record["kind"] != "pspline":
		raise ValueError(f"{run} has a {record['kind']} transform, not pspline")

	knots = np.asarray(record["knots"], dtype=float)
	q = np.exp(np.asarray(record["raw"], dtype=float))
	s = math.log1p(-y)

	area = (q[1:] + q[:-1]) / 2.0 * np.diff(knots)
	tail = np.concatenate([np.cumsum(area[::-1])[::-1], [0.0]])

	if s < knots[0]:
		integral = tail[0] + q[0] * (knots[0] - s)
	else:
		j = int(np.clip(np.searchsorted(knots, s) - 1, 0, knots.size - 2))
		integral = (np.interp(s, knots, q) + q[j + 1]) / 2.0 * (knots[j + 1] - s) + tail[j + 1]

	return float(-np.expm1(-integral))


def encode_all(
	cfg: DictConfig, inputs: list[list[LayoutInput]], device: torch.device, start: float
) -> dict[str, list[np.ndarray]]:
	"""Each configuration's per-seed representations."""
	scaler = Scaler.from_dict(torch.load(cfg.scaler, weights_only=True))
	reprs: dict[str, list[np.ndarray]] = {}
	config = None

	for name, paths in cfg.pretrained.items():
		reprs[name] = []

		for path in paths:
			checkpoint = torch.load(path, weights_only=True, map_location="cpu")
			if Scaler.from_dict(checkpoint["scaler"]).digest() != scaler.digest():
				raise ValueError(f"{path} was not pretrained with {cfg.scaler}")

			config = EncoderConfig(**checkpoint["config"])
			encoder = ChartEncoder(config)
			encoder.load_state_dict(checkpoint["encoder"])

			reprs[name].append(
				representations(encoder.to(device), inputs, scaler, cfg.token_budget)
			)
			print(f"encoded {path}, {time.perf_counter() - start:.0f} s", flush=True)

	if config is None:
		raise ValueError("no pretrained encoder given")

	reprs[RANDOM] = []
	for seed in cfg.random_seeds:
		torch.manual_seed(seed)
		encoder = ChartEncoder(config).to(device)

		reprs[RANDOM].append(representations(encoder, inputs, scaler, cfg.token_budget))
		print(f"encoded random seed {seed}, {time.perf_counter() - start:.0f} s", flush=True)

	return reprs


def representations(
	encoder: ChartEncoder, charts: Sequence[Sequence[LayoutInput]], scaler: Scaler, budget: int
) -> np.ndarray:
	"""(charts, layers + 1, 3 * d_model)."""
	device = next(encoder.parameters()).device
	segment = encoder.config.segment
	encoder.eval()

	captured: list[Tensor] = []
	hooks = [encoder.blocks[0].register_forward_pre_hook(lambda _m, args: captured.append(args[0]))]
	hooks += [
		block.register_forward_hook(lambda _m, _a, output: captured.append(output))
		for block in encoder.blocks[:-1]
	]
	hooks.append(encoder.norm.register_forward_hook(lambda _m, _a, output: captured.append(output)))

	n_tokens = np.array([layouts_[0].state.shape[0] for layouts_ in charts])
	n_layouts = np.array([len(layouts_) for layouts_ in charts])
	batches = token_batches(n_tokens, n_layouts, budget, segment, np.random.default_rng(0))
	out = np.empty((len(charts), encoder.config.layers + 1, 3 * encoder.config.d_model))

	try:
		with torch.no_grad():
			for chosen in batches:
				batch = collate([charts[i] for i in chosen], scaler, 0.0, None).to(device)
				captured.clear()
				encoder.encode_layout(batch)

				summary = torch.stack(
					[_summarize(x, batch.token_mask, segment) for x in captured], dim=1
				)
				sums = summary.new_zeros(batch.n_charts, *summary.shape[1:])
				sums.index_add_(0, batch.chart_of_layout, summary)
				counts = torch.bincount(batch.chart_of_layout, minlength=batch.n_charts)

				out[chosen] = (sums / counts[:, None, None]).double().cpu().numpy()
	finally:
		for hook in hooks:
			hook.remove()

	return out


def _summarize(x: Tensor, mask: Tensor, segment: int) -> Tensor:
	"""(layouts, 3 * d) from one layer's (layouts * segments, chunk + 1, d)."""
	b, t = mask.shape
	chunk = min(segment - 1, t)
	segments = math.ceil(t / chunk)

	x = x.reshape(b, segments, chunk + 1, -1)
	notes = x[:, :, 1:].reshape(b, segments * chunk, -1)[:, :t]
	used = functional.pad(mask, (0, segments * chunk - t)).reshape(b, segments, chunk).any(dim=2)

	weight = mask[..., None].to(notes.dtype)
	mean = (notes * weight).sum(dim=1) / weight.sum(dim=1)
	p90 = torch.stack([torch.quantile(notes[i, mask[i]], 0.9, dim=0) for i in range(b)])
	meta = (x[:, :, 0] * used[..., None]).sum(dim=1) / used.sum(dim=1, keepdim=True)

	return torch.cat([mean, p90, meta], dim=-1)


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
		for set_id in sorted(strata[stratum], key=lambda s: _hash(salt, s)):
			fold_of[set_id] = dealt % n_folds
			dealt += 1

	return np.array([fold_of[s] for s in set_ids.tolist()], dtype=np.int64)


def _hash(salt: str, set_id: int) -> bytes:
	return hashlib.blake2b(f"{salt}:{set_id}".encode(), digest_size=8).digest()


def ridge_path(xt: np.ndarray, yt: np.ndarray, xv: np.ndarray) -> np.ndarray:
	"""(lambdas, rows of `xv`, targets): ridge predictions at every LAMBDAS."""
	n, p = xt.shape

	if n >= p:
		e, v = np.linalg.eigh(xt.T @ xt)
		a, b = v.T @ (xt.T @ yt), xv @ v
	else:
		e, u = np.linalg.eigh(xt @ xt.T)
		a, b = u.T @ yt, xv @ (xt.T @ u)

	return np.stack([b @ (a / (e + lam)[:, None]) for lam in LAMBDAS])


def design(
	chart_rows: np.ndarray,
	reprs: np.ndarray | None,
	option: tuple[int | None, float],
	fit_rows: np.ndarray,
	val_rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
	"""The standardized statistics."""
	layer, ratio = option
	scaler = VectorScaler.fit(chart_rows[fit_rows])
	fit_x, val_x = [scaler.apply(chart_rows[fit_rows])], [scaler.apply(chart_rows[val_rows])]

	if layer is not None and reprs is not None:
		block = reprs[:, layer]
		scaler = VectorScaler.fit(block[fit_rows])
		scale = 1.0 / math.sqrt(ratio)
		fit_x.append(scaler.apply(block[fit_rows]) * scale)
		val_x.append(scaler.apply(block[val_rows]) * scale)

	return np.hstack(fit_x), np.hstack(val_x)


def nested(
	chart_rows: np.ndarray,
	reprs: np.ndarray | None,
	y: np.ndarray,
	groups: tuple[np.ndarray, np.ndarray],
	train: np.ndarray,
	test: np.ndarray,
	salt: str,
	layers: Sequence[int],
) -> tuple[dict[str, np.ndarray], dict[str, Choice], dict[str, np.ndarray]]:
	"""Per target, the prediction for `test` of the (layer, lambda, ratio)."""
	set_ids, keys = groups
	options: list[tuple[int | None, float]] = [(None, math.inf)]
	if reprs is not None:
		options += [(layer, r) for layer in layers for r in RATIOS if math.isfinite(r)]

	inner = mapset_folds(set_ids[train], keys[train], INNER_FOLDS, salt)
	sse = np.zeros((len(options), LAMBDAS.size, y.shape[1]))

	for fold in range(INNER_FOLDS):
		fit_rows, val_rows = train[inner != fold], train[inner == fold]
		mean = y[fit_rows].mean(axis=0)

		for o, option in enumerate(options):
			xt, xv = design(chart_rows, reprs, option, fit_rows, val_rows)
			pred = ridge_path(xt, y[fit_rows] - mean, xv) + mean
			sse[o] += ((pred - y[val_rows]) ** 2).sum(axis=1)

	mean = y[train].mean(axis=0)
	paths = []
	for option in options:
		xt, xv = design(chart_rows, reprs, option, train, test)
		paths.append(ridge_path(xt, y[train] - mean, xv) + mean)
	full = np.stack(paths)

	preds, choices, by_layer = {}, {}, {}
	for target, cols in TARGETS.items():
		score = sse[..., cols].sum(axis=-1)
		o, lam = np.unravel_index(np.argmin(score), score.shape)
		preds[target] = full[o, lam][:, cols]
		choices[target] = (options[o][0], float(LAMBDAS[lam]), options[o][1])

		per_layer = []
		for layer in layers if reprs is not None else []:
			allowed = [i for i, (lay, _) in enumerate(options) if lay in (layer, None)]
			sub = score[allowed]
			i, lam = np.unravel_index(np.argmin(sub), sub.shape)
			per_layer.append(full[allowed[i], lam][:, cols])
		by_layer[target] = np.stack(per_layer) if per_layer else np.empty(0)

	return preds, choices, by_layer


def probe_t(
	chart_rows: np.ndarray,
	reprs: dict[str, list[np.ndarray]],
	y: np.ndarray,
	set_ids: np.ndarray,
	keys: np.ndarray,
	t_rows: np.ndarray,
	start: float,
) -> tuple[dict[Key, Preds], dict[Key, list[dict[str, Choice]]], dict[Key, Preds]]:
	"""Out-of-fold predictions on the T items for the statistics alone."""
	groups = (set_ids[t_rows], keys[t_rows])
	outer = mapset_folds(*groups, OUTER_FOLDS, SPLIT_SALT)
	rows = chart_rows[t_rows]
	oof: dict[Key, Preds] = {}
	chosen: dict[Key, list[dict[str, Choice]]] = {}
	layer_oof: dict[Key, Preds] = {}

	runs: list[tuple[str, str, int, np.ndarray | None]] = [("full", STATS, 0, None)]
	for summary in SUMMARIES:
		for config, seeds in reprs.items():
			for seed, rep in enumerate(seeds):
				runs.append((summary, config, seed, _summary(rep, summary)[t_rows]))

	for summary, config, seed, rep in runs:
		layers = range(rep.shape[1]) if rep is not None else range(0)
		preds = {t: np.empty((y.shape[0], len(c))) for t, c in TARGETS.items()}
		fixed = {t: np.empty((len(layers), y.shape[0], len(c))) for t, c in TARGETS.items()}
		choices = []

		for fold in range(OUTER_FOLDS):
			train, test = np.flatnonzero(outer != fold), np.flatnonzero(outer == fold)
			pred, choice, by_layer = nested(
				rows, rep, y, groups, train, test, f"{SPLIT_SALT}:inner:{fold}", layers
			)
			choices.append(choice)

			for target in TARGETS:
				preds[target][test] = pred[target]
				if len(layers):
					fixed[target][:, test] = by_layer[target]

		oof[summary, config, seed] = preds
		chosen[summary, config, seed] = choices
		if len(layers):
			layer_oof[summary, config, seed] = fixed
		print(f"probed {summary} {config} {seed}, {time.perf_counter() - start:.0f} s", flush=True)

	oof["mean_only", STATS, 0] = oof["full", STATS, 0]

	return oof, chosen, layer_oof


def _summary(rep: np.ndarray, summary: str) -> np.ndarray:
	return rep if summary == "full" else rep[..., : rep.shape[-1] // 3]


def r2(y: np.ndarray, pred: np.ndarray, rows: np.ndarray | None = None) -> float:
	"""1 - SSE / SST over all columns of `y`, on `rows` if given."""
	if rows is not None:
		y, pred = y[rows], pred[rows]

	return float(1.0 - ((y - pred) ** 2).sum() / ((y - y.mean(axis=0)) ** 2).sum())


def delta_table(
	oof: dict[Key, Preds],
	y: np.ndarray,
	set_ids: np.ndarray,
	keys: np.ndarray,
	n_blocks: int = JACKKNIFE_BLOCKS,
) -> pl.DataFrame:
	"""Per summary, encoder configuration and target."""
	blocks = mapset_folds(set_ids, keys, n_blocks, BLOCK_SALT)
	rows = []

	for summary in sorted({k[0] for k in oof}):
		configs = sorted({k[1] for k in oof if k[0] == summary} - {STATS, RANDOM})

		for target, cols in TARGETS.items():

			def scores(config: str, s: str = summary, t: str = target, c: list[int] = cols):
				preds = [v[t] for k, v in oof.items() if k[:2] == (s, config)]
				return _scores(y[:, c], preds, blocks, n_blocks)

			stats_full, _ = scores(STATS)
			rand_full, rand_jack = scores(RANDOM)

			for config in configs:
				c_full, c_jack = scores(config)
				rows.append(
					{"summary": summary, "config": config, "target": target}
					| _delta(c_full, c_jack, rand_full, rand_jack, float(stats_full[0]))
				)

	return pl.DataFrame(rows)


def _scores(
	y: np.ndarray, preds: list[np.ndarray], blocks: np.ndarray, n_blocks: int
) -> tuple[np.ndarray, np.ndarray]:
	"""(seeds,) R^2 and (seeds, blocks) R^2 with each jackknife block left out."""
	full = np.array([r2(y, p) for p in preds])
	jack = np.array([[r2(y, p, blocks != g) for g in range(n_blocks)] for p in preds])

	return full, jack


def _delta(
	c_full: np.ndarray,
	c_jack: np.ndarray,
	rand_full: np.ndarray,
	rand_jack: np.ndarray,
	r2_stats: float,
) -> dict[str, float | bool]:
	delta_rand = float(c_full.mean() - rand_full.mean())
	delta_stats = float(c_full.mean() - r2_stats)

	jack = c_jack.mean(axis=0) - rand_jack.mean(axis=0)
	g = jack.size
	var_jack = (g - 1) / g * float(((jack - jack.mean()) ** 2).sum())

	terms = [(x.var(ddof=1) / x.size, x.size) for x in (c_full, rand_full)]
	var_seed = sum(term for term, _ in terms)
	se = math.sqrt(var_seed + var_jack)
	welch = sum(term**2 / (n - 1) for term, n in terms if term > 0)
	df = se**4 / welch if welch > 0 else math.inf
	t_crit = float(student_t.ppf(0.5 + CONFIDENCE / 2, df))
	ratio_t = delta_rand / se if se > 0 else 0.0

	return {
		"r2_c": float(c_full.mean()),
		"r2_rand": float(rand_full.mean()),
		"r2_stats": r2_stats,
		"delta_rand": delta_rand,
		"delta_stats": delta_stats,
		"rem_share_rand": delta_rand / (1.0 - float(rand_full.mean())),
		"rem_share_stats": delta_stats / (1.0 - r2_stats),
		"se_seed": math.sqrt(var_seed),
		"se_jackknife": math.sqrt(var_jack),
		"se": se,
		"df": df,
		"t_crit": t_crit,
		"ratio_t": ratio_t,
		"p_value": float(2.0 * student_t.sf(abs(ratio_t), df)) if se > 0 else 1.0,
		"counts": bool(delta_rand > t_crit * se and delta_stats > 0.0),
	}


def verdicts(table: pl.DataFrame, prefix: str) -> dict[str, float]:
	"""1 when some target of the full summary counts for the configuration, else 0."""
	full = table.filter(pl.col("summary") == "full")
	return {
		f"{prefix}.{config}": float(full.filter(pl.col("config") == config)["counts"].any())
		for config in full["config"].unique().sort()
	}


def curve_table(
	chart_rows: np.ndarray,
	reprs: dict[str, list[np.ndarray]],
	y: np.ndarray,
	set_ids: np.ndarray,
	keys: np.ndarray,
	t_rows: np.ndarray,
	start: float,
) -> pl.DataFrame:
	"""The full summary's differences with each outer training fold."""
	groups = (set_ids[t_rows], keys[t_rows])
	outer = mapset_folds(*groups, OUTER_FOLDS, SPLIT_SALT)
	rows = chart_rows[t_rows]
	out = []

	runs: list[tuple[str, np.ndarray | None]] = [(STATS, None)]
	runs += [(config, rep[t_rows]) for config, seeds in reprs.items() for rep in seeds]

	for size in CURVE_SIZES:
		for repeat in range(CURVE_REPEATS):
			scores: dict[str, list[np.ndarray]] = {}

			for config, rep in runs:
				layers = range(rep.shape[1]) if rep is not None else range(0)
				preds = {t: np.empty((y.shape[0], len(c))) for t, c in TARGETS.items()}

				for fold in range(OUTER_FOLDS):
					salt = f"{SPLIT_SALT}:curve:{size}:{repeat}:{fold}"
					train = _cut(np.flatnonzero(outer != fold), groups[0], size, salt)
					test = np.flatnonzero(outer == fold)
					pred, _, _ = nested(rows, rep, y, groups, train, test, f"{salt}:inner", layers)

					for target in TARGETS:
						preds[target][test] = pred[target]

				r = np.array([r2(y[:, c], preds[t]) for t, c in TARGETS.items()])
				scores.setdefault(config, []).append(r)

			mean = {config: np.mean(r, axis=0) for config, r in scores.items()}
			for config in sorted(set(mean) - {STATS, RANDOM}):
				for i, target in enumerate(TARGETS):
					out.append(
						{
							"size": size,
							"repeat": repeat,
							"config": config,
							"target": target,
							"delta_rand": float(mean[config][i] - mean[RANDOM][i]),
							"delta_stats": float(mean[config][i] - mean[STATS][i]),
						}
					)
			print(f"curve {size} {repeat}, {time.perf_counter() - start:.0f} s", flush=True)

	return pl.DataFrame(out)


def _cut(train: np.ndarray, set_ids: np.ndarray, size: int, salt: str) -> np.ndarray:
	"""Rows of whole mapsets of `train`, in hashed order, until at least `size` rows."""
	order = sorted(set(set_ids[train].tolist()), key=lambda s: _hash(salt, s))
	counts = Counter(set_ids[train].tolist())
	kept, total = set(), 0

	for set_id in order:
		if total >= size:
			break
		kept.add(set_id)
		total += counts[set_id]

	return train[np.isin(set_ids[train], list(kept))]


def dev_check(
	cfg: DictConfig,
	items: pl.DataFrame,
	chart_rows: np.ndarray,
	reprs: dict[str, list[np.ndarray]],
	set_ids: np.ndarray,
	keys: np.ndarray,
	start: float,
) -> tuple[pl.DataFrame, int]:
	"""The full summary fitted on the T items with enough train responses."""
	in_t = items["in_t"].to_numpy()
	t_rows = np.flatnonzero(in_t & (items["n_train"].to_numpy() >= DEV_MIN_RESPONSES))
	dev_rows = np.flatnonzero(~in_t)
	rows = np.concatenate([t_rows, dev_rows])

	y = labels(Path(cfg.full_fit_run), items["item_idx"].to_numpy()[rows])
	groups = (set_ids[rows], keys[rows])
	train, test = np.arange(t_rows.size), np.arange(t_rows.size, rows.size)
	oof: dict[Key, Preds] = {}

	runs: list[tuple[str, int, np.ndarray | None]] = [(STATS, 0, None)]
	runs += [(c, s, rep[rows]) for c, seeds in reprs.items() for s, rep in enumerate(seeds)]

	for config, seed, rep in runs:
		layers = range(rep.shape[1]) if rep is not None else range(0)
		pred, _, _ = nested(
			chart_rows[rows], rep, y, groups, train, test, f"{SPLIT_SALT}:dev", layers
		)
		oof["full", config, seed] = pred
	print(f"dev check, {time.perf_counter() - start:.0f} s", flush=True)

	n_blocks = min(JACKKNIFE_BLOCKS, len(set(set_ids[dev_rows].tolist())))
	table = delta_table(oof, y[test], set_ids[dev_rows], keys[dev_rows], n_blocks)

	return table, int(dev_rows.size)


def r2_table(
	oof: dict[Key, Preds], chosen: dict[Key, list[dict[str, Choice]]], y: np.ndarray
) -> pl.DataFrame:
	"""Each run's out-of-fold R^2 per target."""
	out = []

	for (summary, config, seed), preds in oof.items():
		folds = chosen.get((summary, config, seed), [])

		for target, cols in TARGETS.items():
			picks = [fold[target] for fold in folds]
			found = [layer for layer, _, _ in picks if layer is not None]
			out.append(
				{
					"summary": summary,
					"config": config,
					"seed": seed,
					"target": target,
					"r2": r2(y[:, cols], preds[target]),
					"layer_mode": float(Counter(found).most_common(1)[0][0]) if found else math.nan,
					"stats_alone": float(np.mean([math.isinf(r) for _, _, r in picks]))
					if picks
					else 1.0,
				}
			)

	return pl.DataFrame(out)


def layers_table(layer_oof: dict[Key, Preds], y: np.ndarray) -> pl.DataFrame:
	"""Each run's out-of-fold R^2 per target with the layer held fixed."""
	out = []

	for (summary, config, seed), fixed in layer_oof.items():
		for target, cols in TARGETS.items():
			for layer, pred in enumerate(fixed[target]):
				out.append(
					{
						"summary": summary,
						"config": config,
						"seed": seed,
						"target": target,
						"layer": layer,
						"r2": r2(y[:, cols], pred),
					}
				)

	return pl.DataFrame(out)


if __name__ == "__main__":
	typer.run(main)
