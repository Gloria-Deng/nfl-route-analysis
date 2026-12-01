"""Tiny seeded simulation; extracts definitions only, never runs the NFL pipeline."""
import ast
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from bootstrap_methods import fixed_residual_draws, full_refit_draws, weighted_fwl_draws

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "analysis/bdb27_r8_forward_validated.py"
REPAIR = SOURCE


def definitions(path=SOURCE):
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    names = {"design", "Cell"}
    selected = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    if {n.name for n in selected} != names:
        raise ValueError("Expected exactly the current design/Cell definitions")
    env = {"np": np, "pd": pd, "stats": stats, "NBOOT": 400,
           "RNG": np.random.default_rng(12777)}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            if n.targets[0].id in {"NUM", "CAT"}:
                env[n.targets[0].id] = ast.literal_eval(n.value)
    module = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
    exec(compile(module, str(path), "exec"), env)
    class_source = ast.get_source_segment(text, next(n for n in selected if n.name == "Cell"))
    return env, class_source


def fixture():
    rng = np.random.default_rng(779)
    groups = 16
    sizes = rng.integers(3, 8, size=groups)
    ids = np.repeat(np.arange(groups), sizes)
    z = rng.normal(size=groups)
    player_x = 0.85 * z + 0.5 * rng.normal(size=groups)
    player_error = rng.normal(size=groups)
    context = z[ids] + 0.3 * rng.normal(size=len(ids))
    x = player_x[ids]
    y = 0.15 * x + 1.1 * context + player_error[ids] + 0.4 * rng.normal(size=len(ids))
    # Column names activate the real Cell/design paths; these are not football observations.
    return pd.DataFrame({"nfl_id": ids, "metric": x, "outcome": y, "yards_to_go": context})


def main():
    start = time.perf_counter()
    env, old_class = definitions()
    _, repaired_class = definitions(REPAIR)
    frame = fixture()
    cell = env["Cell"](frame, np.arange(len(frame)), "outcome", "metric")
    seed, draws = 12777, 400
    weights = np.random.default_rng(seed).multinomial(cell.np_, np.full(cell.np_, 1 / cell.np_), size=draws)
    args = cell.x, cell.y, cell.Xc, cell.gid, weights
    legacy = fixed_residual_draws(*args)
    refit = full_refit_draws(*args)
    fwl = weighted_fwl_draws(*args)
    rebuilt = []
    for w in weights:
        # Explicit row replication and a fresh Cell repeat the standardization/design rule.
        rows = np.repeat(np.arange(len(frame)), w[cell.gid])
        sample = frame.iloc[rows].reset_index(drop=True)
        new_cell = env["Cell"](sample, np.arange(len(sample)), "outcome", "metric")
        rebuilt.append(float(np.linalg.lstsq(new_cell.X, new_cell.y, rcond=None)[0][0]))
    env["RNG"] = np.random.default_rng(seed)
    actual_ci = cell.boot_ci(B=draws)
    def summarize(values):
        values = np.asarray(values)
        finite = np.isfinite(values)
        return {"valid_draws": int(finite.sum()), "invalid_draws": int((~finite).sum()),
                "percentiles_2p5_50_97p5": np.percentile(values[finite], [2.5, 50, 97.5]).tolist()}
    report = {
        "scope": "one synthetic example; not a coverage study or an official-data impact estimate",
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "repair_sha256": hashlib.sha256(REPAIR.read_bytes()).hexdigest(),
        "cell_definition_unchanged_by_ball_repair": old_class == repaired_class,
        "data_seed": 779, "bootstrap_seed": seed, "clusters": cell.np_, "rows": cell.n,
        "draws": draws, "context_rank": int(np.linalg.matrix_rank(cell.Xc)),
        "context_columns": cell.Xc.shape[1], "full_sample_beta": cell.fit()["beta"],
        "legacy_actual_boot_ci": list(actual_ci),
        "legacy_replication_matches_actual": bool(np.allclose(actual_ci[:2], np.percentile(legacy, [2.5, 97.5]), rtol=0, atol=1e-12)),
        "fixed_residual": summarize(legacy), "full_refit_fixed_units": summarize(refit),
        "fresh_cell_repeated_preprocessing": summarize(rebuilt),
        "max_abs_fixed_residual_vs_refit": float(np.max(np.abs(legacy - refit))),
        "max_abs_weighted_fwl_vs_full_refit": float(np.max(np.abs(fwl - refit))),
        "official_data_used": False, "production_files_modified": False, "published": False,
        "elapsed_seconds": time.perf_counter() - start,
    }
    output = HERE / "synthetic_results.json"
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
