"""Phase 3: a small histogram CNN (in the spirit of You et al. 2017) on the same inputs as B2D.

Input per county-year: a tensor (10 bands, K steps, 32 bins). Bands are the channels, steps x bins is the image.
Steps: those usable at the TEST year's report (features.available_steps, rule 2) that start on or after
June 1 (baselines.xgb_steps "B2D"; spring steps let B2 recognise 2012). K = 8 at AUG, 11-12 at SEP,
15-16 at OCT, 19 at NOV. All 32 bins are kept: a conv can use bin order, XGBoost could not.

Preprocessing per fold, fitted on the training years only (years < test year):
  rule 3b    every (band, step, bin) cell gets its county mean and one pooled slope removed
             (features.detrend_past, the column-wise code B2D used). An empty histogram (missing cell) is
             NaN before detrending; NaN after detrending -> 0 = "on trend" (counted).
  scale      each band / the std of its detrended training values (one number per band per fold)
  target     anomaly / std of the training anomalies; predictions are scaled back at the end
Model (make_model): 3 conv layers (16, 32, 32 channels) with BatchNorm and ReLU, max-pool over bins only,
mean over bins (the step axis is kept, so timing is kept), Dropout, Linear(32 * K, 1). About 16k parameters.
Training (train_one): MSE, Adam lr 1e-3, weight decay 1e-4, batch 128, a fixed number of epochs.
One model per crop x report x fold, final prediction = mean of 5 seeds (planned 3; changed after the dev run,
before the holdout, see README "Deviations"). JAN = copy of NOV (same steps). E = 14 (Step 2).
Derived, no fitting (Step 3):
  ENS    plain average of CNN and B2D per row
  CNN_L  CNN - m(CNN) + m(B1) per crop x report x year, m = acre-weighted mean prediction of that year's rows
         (INFO): the CNN's county ranking with B1's year level

Run from the repo root:
  .venv/bin/python -m src.cnn test     Step 1 tests (shapes, leakage + planted leak, rows, overfit, speed)
  .venv/bin/python -m src.cnn dev      Step 2: pick E on corn SEP dev folds 2008-2013, then score them
  .venv/bin/python -m src.cnn full     Step 3: every crop x report x test year, 5 seeds. Finished crop x report
                                       parts are kept in results/predictions/CNN_parts and skipped on a restart;
                                       progress in results/logs/cnn_run.log. Then runs `finish`.
  .venv/bin/python -m src.cnn finish   Step 3: CNN.csv, ENS.csv, CNN_L.csv from the parts, and the checks
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from src import evaluate, features
from src.baselines import FIT_REPORTS, TEST_YEARS, write_atomic, xgb_steps
from src.baselines import log as log_line

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
N_BANDS = len(features.BANDS)       # 10, the input channels
N_BINS = features.N_BINS            # 32
CHANNELS = (16, 32, 32)
DROPOUT = 0.25
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH = 128
SEEDS = [0, 1, 2, 3, 4]          # 5, not the planned 3: decided after dev, before the holdout (README)
DEV_YEARS = list(range(2008, 2014))          # may be looked at to pick E and one fix
HOLDOUT_YEARS = list(range(2014, 2026))      # run once with the frozen design
MAX_EPOCHS = 60                              # the epoch curve of Step 2 goes up to here
CLEARLY_WORSE = 0.03     # Step 2: one fix is allowed only if dev OOS R2 is this far below B2D (set beforehand)
PRED_BATCH = 4096
DEV_FOLDER = "results/predictions/CNN_dev"   # a sub-folder: load_predictions only reads the top folder
EPOCHS = 14                                  # E, picked in Step 2 (lowest mean validation MSE on dev folds)
PARTS_FOLDER = "results/predictions/CNN_parts"
WEIGHTS_FOLDER = "results/models/cnn_corn_SEP"   # saved weights for Step 4 (*.pt is git-ignored)
SEED_SD_FILE = "results/05_seed_level_sd.csv"


def log(message):
    """Timestamped line on screen and in results/logs/cnn_run.log."""
    log_line("CNN", message)


# ---------- data ----------

def load_data():
    """Everything build_tensors needs, loaded once: master, report dates, histograms X (N, 30, 10, 32),
    and {"fips_year": row of X}."""
    X, keys = features.load_histograms()
    return {"master": features.load_master(), "report_dates": features.load_report_dates(),
            "X": X, "key_row": {key: i for i, key in enumerate(keys)}}


def cut_data(data, year):
    """The same data with every year >= `year` deleted (master rows and histograms). The report calendar is
    kept whole: release dates are announced ahead of the season, they are not data."""
    keys = [key for key in data["key_row"] if int(key.split("_")[1]) < year]
    rows = [data["key_row"][key] for key in keys]
    return {"master": data["master"][data["master"]["year"] < year].reset_index(drop=True),
            "report_dates": data["report_dates"], "X": data["X"][rows],
            "key_row": {key: i for i, key in enumerate(keys)}}


def cnn_steps(year, report, report_dates):
    """Steps the CNN uses: usable at this year's report and starting on or after June 1 (B2D's rule)."""
    return xgb_steps("B2D", year, features.available_steps(year, report, report_dates))


def fold_index(data, crop, test_year):
    """One fold's rows (features.fold_rows: the same rows as every Phase 2 model) and each row's index in X.
    Raises KeyError if a row has no histogram."""
    rows, _ = features.fold_rows(data["master"], crop, test_year)
    index = np.array([data["key_row"][f"{fips}_{year}"] for fips, year in zip(rows["fips"], rows["year"])],
                     dtype=int)
    return rows, index


def build_tensors(data, crop, report, test_year, plant_leak=False):
    """Train and test tensors of one fold.
    Returns X_train (n, 10, K, 32) float32, y_train (anomaly / y_std) float32, X_test, test rows (fold_rows
    columns), and scaling = {steps, band_std (10 numbers), y_std, n_filled, n_cells}.
    plant_leak=True is for the leakage test's control only: rule 3b and the scaling are then fitted on years
    <= test_year, so the test year leaks into the training tensors (the test must catch it)."""
    rows, index = fold_index(data, crop, test_year)
    steps = cnn_steps(test_year, report, data["report_dates"])
    n, k = len(rows), len(steps)
    cells = data["X"][np.ix_(index, steps)].transpose(0, 2, 1, 3)   # (n, band, step, bin)
    cells = cells.astype(np.float64)
    missing = cells.sum(axis=3) == 0                                 # shares are >= 0: zero sum = empty histogram
    cells[missing] = np.nan
    fit_year = test_year + 1 if plant_leak else test_year           # rows with year < fit_year are fitted on
    is_fit = (rows["year"] < fit_year).to_numpy()
    out = np.empty((n, N_BANDS, k, N_BINS), dtype=np.float32)
    band_std = np.empty(N_BANDS)
    n_filled = 0
    for band in range(N_BANDS):
        # rule 3b column by column, as for B2D; one band at a time keeps memory small (same result)
        table = pd.DataFrame(cells[:, band].reshape(n, k * N_BINS))
        cols = list(table.columns)
        table["fips"], table["year"] = rows["fips"].to_numpy(), rows["year"].to_numpy()
        table, filled = features.detrend_past(table, cols, fit_year)
        values = table[cols].to_numpy().reshape(n, k, N_BINS)
        n_filled += filled
        # std of the detrended training values: present cells only (a filled 0 is not a value)
        present = ~missing[is_fit, band]
        band_std[band] = values[is_fit][present].std()
        out[:, band] = values / band_std[band]
    y = rows["anomaly"].to_numpy(dtype=float)
    y_std = float(y[is_fit].std())
    is_train = (rows["year"] < test_year).to_numpy()
    scaling = {"steps": steps, "band_std": band_std, "y_std": y_std, "n_filled": n_filled,
               "n_cells": n * N_BANDS * k * N_BINS}
    return (out[is_train], (y[is_train] / y_std).astype(np.float32), out[~is_train],
            rows[~is_train].reset_index(drop=True), scaling)


# ---------- model ----------

def make_model(k, channels=CHANNELS, dropout=DROPOUT):
    """The CNN for K steps. Input (batch, 10 bands, K steps, 32 bins) -> one number (scaled anomaly).
    Pooling and the final mean run over bins only, so the K steps (the timing) stay separate to the end."""
    c1, c2, c3 = channels
    return nn.Sequential(
        nn.Conv2d(N_BANDS, c1, 3, padding=1), nn.BatchNorm2d(c1), nn.ReLU(),
        nn.Conv2d(c1, c2, 3, padding=1), nn.BatchNorm2d(c2), nn.ReLU(), nn.MaxPool2d((1, 2)),
        nn.Conv2d(c2, c3, 3, padding=1), nn.BatchNorm2d(c3), nn.ReLU(), nn.MaxPool2d((1, 2)),
        nn.AdaptiveAvgPool2d((None, 1)),     # mean over the bin axis; (batch, c3, K, 1)
        nn.Flatten(), nn.Dropout(dropout), nn.Linear(c3 * k, 1))


def n_params(model):
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def predict(model, X):
    """Scaled predictions (eval mode: no dropout, BatchNorm running stats) as a numpy array."""
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(X), PRED_BATCH):
            batch = torch.from_numpy(X[start:start + PRED_BATCH]).to(DEVICE)
            out.append(model(batch).squeeze(1).cpu().numpy())
    return np.concatenate(out).astype(float) if out else np.zeros(0)


def train_one(X, y, epochs, seed, X_val=None, y_val=None, channels=CHANNELS, dropout=DROPOUT):
    """Train one model for a fixed number of epochs. With X_val, y_val also returns the validation MSE (eval
    mode, scaled target) after every epoch. Returns the model and a list of {epoch, train_mse, val_mse}."""
    torch.manual_seed(seed)                      # weights, dropout (also seeds MPS)
    order = torch.Generator().manual_seed(seed)  # batch order
    model = make_model(X.shape[2], channels, dropout).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    X_t, y_t = torch.from_numpy(X).to(DEVICE), torch.from_numpy(y).to(DEVICE)
    curve = []
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(X), generator=order).to(DEVICE)
        total = 0.0
        for start in range(0, len(X), BATCH):
            idx = perm[start:start + BATCH]
            loss = nn.functional.mse_loss(model(X_t[idx]).squeeze(1), y_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        point = {"epoch": epoch, "train_mse": total / len(X)}
        if X_val is not None:
            point["val_mse"] = float(np.mean((predict(model, X_val) - y_val) ** 2))
        curve.append(point)
    return model, curve


def fit_predict(X_train, y_train, X_test, y_std, epochs, seeds=SEEDS, channels=CHANNELS, dropout=DROPOUT):
    """Predicted anomalies (bu/acre) of each seed, shape (len(seeds), n_test), and the trained models."""
    preds, models = [], []
    for seed in seeds:
        model, _ = train_one(X_train, y_train, epochs, seed, channels=channels, dropout=dropout)
        preds.append(predict(model, X_test) * y_std)
        models.append(model)
    return np.array(preds), models


# ---------- Step 1 tests ----------

def same_tensors(a, b):
    """True if two build_tensors outputs have identical train X, train y and scaling numbers."""
    xa, ya, _, _, sa = a
    xb, yb, _, _, sb = b
    return (np.array_equal(xa, xb) and np.array_equal(ya, yb) and sa["steps"] == sb["steps"]
            and np.array_equal(sa["band_std"], sb["band_std"]) and sa["y_std"] == sb["y_std"])


def leakage_checks(data, years=(2012, 2018, 2025)):
    """Rule 6 for the CNN: per Y, crop and report, build_tensors from the full data and from the data with
    every year >= Y deleted must give identical train X, train y and scaling. Control: the same with
    plant_leak=True must NOT match (the test can see a leak)."""
    checks = []
    for year in years:
        cut = cut_data(data, year)
        n, same, caught, test_rows_cut = 0, 0, 0, 0
        for crop in features.CROPS:
            for report in FIT_REPORTS:
                if (year, report) not in data["report_dates"]:
                    continue
                full_t = build_tensors(data, crop, report, year)
                cut_t = build_tensors(cut, crop, report, year)
                n += 1
                same += int(same_tensors(full_t, cut_t))
                test_rows_cut += len(cut_t[3])
                leak_full = build_tensors(data, crop, report, year, plant_leak=True)
                leak_cut = build_tensors(cut, crop, report, year, plant_leak=True)
                caught += int(not same_tensors(leak_full, leak_cut))
        checks.append((f"leakage Y={year}: train X, y, scaling, full vs cut data (2 crops x reports)",
                       f"{n}/{n} identical, 0 test rows in cut data",
                       f"{same}/{n} identical, {test_rows_cut} test rows", same == n and test_rows_cut == 0))
        checks.append((f"planted-leak control Y={year} (rule 3b + scaling fitted on years <= Y)",
                       f"caught {n}/{n}", f"caught {caught}/{n}", caught == n))
    return checks


def rows_check(data):
    """The CNN's test rows (fold_index, the rows build_tensors uses) vs B2D.csv, every crop x report x year."""
    preds = []
    for crop in features.CROPS:
        for year in TEST_YEARS:
            rows, _ = fold_index(data, crop, year)
            test = rows[rows["year"] == year]
            for report in FIT_REPORTS:
                if (year, report) in data["report_dates"]:
                    preds.append(evaluate.prediction_rows("CNN_rows", crop, report, test, np.zeros(len(test)), {}))
    preds = features.copy_nov_to_jan(pd.concat(preds, ignore_index=True), data["report_dates"])
    b2d = evaluate.load_predictions("B2D")
    try:
        evaluate.check_same_rows(pd.concat([b2d, preds[evaluate.PRED_COLUMNS]]))
        same = True
    except ValueError as err:
        print("ROW MISMATCH:", err)
        same = False
    n_folds = preds.groupby(["crop", "report", "test_year"]).ngroups
    return ("CNN test rows == B2D rows (check_same_rows), every crop x report x year",
            "identical", f"identical: {same}; {n_folds} folds, {len(preds):,} rows", same)


def run_tests():
    """Step 1 tests. Returns the check rows; prints timings."""
    data = load_data()
    rd = data["report_dates"]
    checks = []

    # Shapes: K per report over every test year, then real tensors
    k_by_report = {r: sorted({len(cnn_steps(y, r, rd)) for y in TEST_YEARS if (y, r) in rd}) for r in FIT_REPORTS}
    print("K (steps) per report over 2008-2025:", k_by_report)
    first = {r: sorted({cnn_steps(y, r, rd)[0] for y in TEST_YEARS if (y, r) in rd}) for r in FIT_REPORTS}
    checks.append(("first CNN step, every report and year", "step 11 (Jun 1/2)", first,
                   all(v == [11] for v in first.values())))
    checks.append(("K at AUG / NOV, every test year", "[8] / [19]", f"{k_by_report['AUG']} / {k_by_report['NOV']}",
                   k_by_report["AUG"] == [8] and k_by_report["NOV"] == [19]))
    start = time.time()
    aug = build_tensors(data, "corn", "AUG", 2018)
    t_aug = time.time() - start
    start = time.time()
    nov = build_tensors(data, "corn", "NOV", 2025)
    t_nov = time.time() - start
    print(f"build_tensors: corn AUG 2018 {t_aug:.1f} s, corn NOV 2025 {t_nov:.1f} s")
    for name, (x_tr, y_tr, x_te, test, sc), k in [("corn AUG 2018", aug, 8), ("corn NOV 2025", nov, 19)]:
        ok = (x_tr.shape[1:] == (N_BANDS, k, N_BINS) and x_te.shape[1:] == x_tr.shape[1:] and len(test) == len(x_te)
              and not np.isnan(x_tr).any() and not np.isnan(x_te).any() and not np.isnan(y_tr).any())
        checks.append((f"tensor shapes + no NaN, {name}", f"(n, 10, {k}, 32), no NaN",
                       f"train {x_tr.shape}, test {x_te.shape}, NaN {int(np.isnan(x_tr).sum() + np.isnan(x_te).sum())}",
                       ok))
        print(f"  {name}: filled {sc['n_filled']:,} of {sc['n_cells']:,} cells ({sc['n_filled'] / sc['n_cells']:.2%}),"
              f" y_std {sc['y_std']:.2f}, band_std {np.round(sc['band_std'], 4).tolist()}")
        train_sd = x_tr.reshape(len(x_tr), N_BANDS, -1).transpose(1, 0, 2).reshape(N_BANDS, -1).std(axis=1)
        print(f"  {name}: train std per band after scaling (fills included) {np.round(train_sd, 3).tolist()},"
              f" y_train std {y_tr.std():.3f}")
    model = make_model(19)
    checks.append(("parameters at K = 19", "about 16k", f"{n_params(model):,}", 14_000 < n_params(model) < 18_000))

    # Leakage + planted-leak control
    start = time.time()
    checks += leakage_checks(data)
    print(f"leakage test: {time.time() - start:.0f} s")

    # Rows
    checks.append(rows_check(data))

    # Overfit: 256 training rows, 200 epochs
    x_tr, y_tr, _, _, _ = nov
    pick = np.random.default_rng(0).choice(len(x_tr), 256, replace=False)
    start = time.time()
    model, _ = train_one(x_tr[pick], y_tr[pick], 200, seed=0)
    mse = float(np.mean((predict(model, x_tr[pick]) - y_tr[pick]) ** 2))
    print(f"overfit test: {time.time() - start:.0f} s")
    checks.append(("overfit 256 rows, 200 epochs (corn NOV 2025), eval MSE scaled", "< 0.05", f"{mse:.4f}",
                   mse < 0.05))

    # Speed: one full training, corn NOV 2025, 30 epochs
    start = time.time()
    model, curve = train_one(x_tr, y_tr, 30, seed=0)
    seconds = time.time() - start
    print(f"speed: corn NOV 2025, {len(x_tr):,} train rows, 30 epochs on {DEVICE}: {seconds:.0f} s, "
          f"{seconds / 30:.2f} s per epoch; last train MSE {curve[-1]['train_mse']:.3f}")
    return checks


# ---------- Step 2: dev run (corn SEP, 2008-2013) ----------

def epoch_curve(data, crop, report, years, channels=CHANNELS, dropout=DROPOUT):
    """For each dev fold Y: train on years < Y-1, validate on Y-1 (build_tensors with test year Y-1, so every
    number is fitted on years < Y-1), MAX_EPOCHS epochs, seed 0. Returns one row per (fold, epoch)."""
    rows = []
    for year in years:
        x_tr, y_tr, x_va, va_rows, sc = build_tensors(data, crop, report, year - 1)
        y_va = va_rows["anomaly"].to_numpy() / sc["y_std"]
        _, curve = train_one(x_tr, y_tr, MAX_EPOCHS, 0, x_va, y_va, channels, dropout)
        b0_mse = float(np.mean(y_va ** 2))   # B0 predicts 0
        for point in curve:
            rows.append({"fold": year, "val_year": year - 1, "n_train": len(x_tr), "n_val": len(x_va),
                         "b0_val_mse": b0_mse, **point})
        best = min(curve, key=lambda p: p["val_mse"])
        log(f"  epoch curve fold {year} (val {year - 1}): best epoch {best['epoch']}, val MSE {best['val_mse']:.3f}"
            f" (B0 {b0_mse:.3f})")
    return pd.DataFrame(rows)


def dev_predictions(data, crop, report, years, epochs, channels=CHANNELS, dropout=DROPOUT, name="CNN"):
    """Train on all years < Y for `epochs`, every seed, for each dev fold. Returns predictions in the evaluate
    format for the seed mean (model = name) and for each single seed (model = name_s<seed>)."""
    out = []
    for year in years:
        start = time.time()
        x_tr, y_tr, x_te, test, sc = build_tensors(data, crop, report, year)
        weights = features.weight_acres(data["master"], crop, year)
        preds, _ = fit_predict(x_tr, y_tr, x_te, sc["y_std"], epochs, channels=channels, dropout=dropout)
        out.append(evaluate.prediction_rows(name, crop, report, test, preds.mean(axis=0), weights))
        for seed, pred in zip(SEEDS, preds):
            out.append(evaluate.prediction_rows(f"{name}_s{seed}", crop, report, test, pred, weights))
        log(f"  dev {name} {crop} {report} {year}: {len(x_tr):,} train rows, {time.time() - start:.0f} s")
    return pd.concat(out, ignore_index=True)


def dev_table(preds, crop, report, years, names):
    """County RMSE, OOS R2 and years beating B2D on the dev years, for the CNN variants vs B2D, B1, B0."""
    base = evaluate.load_predictions(["B2D", "B1", "B0"])
    base = base[(base["crop"] == crop) & (base["report"] == report) & base["test_year"].isin(years)]
    both = pd.concat([base, preds], ignore_index=True)
    scores = evaluate.county_scores(both).set_index("model")
    by_year = evaluate.county_year_scores(both)
    rows = []
    for model in names + ["B2D", "B1", "B0"]:
        row = {"model": model, "rmse": scores.loc[model, "rmse"], "oos_r2": scores.loc[model, "oos_r2"],
               "within_year_r": scores.loc[model, "within_year_r"]}
        if model != "B2D":
            head = evaluate.years_better(by_year, model, "B2D")
            row["years_beat_b2d"] = f"{head['wins'].iloc[0]}/{head['n'].iloc[0]}"
        rows.append(row)
    return pd.DataFrame(rows), by_year


def run_dev(crop="corn", report="SEP"):
    """Step 2: pick E from the epoch curve, then score the dev folds with E epochs and 3 seeds."""
    data = load_data()
    os.makedirs(DEV_FOLDER, exist_ok=True)
    start = time.time()
    curve = epoch_curve(data, crop, report, DEV_YEARS)
    write_atomic(curve, "results/05_dev_epoch_curve.csv")
    mean = curve.groupby("epoch")[["val_mse", "train_mse"]].mean()
    mean["val_mse_rel_b0"] = (curve["val_mse"] / curve["b0_val_mse"]).groupby(curve["epoch"]).mean()
    epochs = int(mean["val_mse"].idxmin())
    pd.set_option("display.width", 200)
    wide = curve.pivot(index="epoch", columns="val_year", values="val_mse")
    print("\nValidation MSE (scaled target) per validation year, and the mean over the 6 dev folds:")
    print(pd.concat([wide, mean], axis=1).round(3).to_string())
    log(f"E = {epochs} (lowest mean validation MSE {mean['val_mse'].min():.3f}); curve {time.time() - start:.0f} s")

    preds = dev_predictions(data, crop, report, DEV_YEARS, epochs)
    write_atomic(preds, os.path.join(DEV_FOLDER, f"CNN_{crop}_{report}.csv"))
    names = ["CNN"] + [f"CNN_s{s}" for s in SEEDS]
    table, by_year = dev_table(preds, crop, report, DEV_YEARS, names)
    seed_r2 = table[table["model"].isin(names[1:])]["oos_r2"]
    print(f"\nDev table, {crop} {report}, test years {DEV_YEARS[0]}-{DEV_YEARS[-1]} (E = {epochs}):")
    print(table.round(3).to_string(index=False))
    print(f"seed spread: std of single-seed OOS R2 = {seed_r2.std(ddof=1):.4f} (range {seed_r2.min():.3f} to"
          f" {seed_r2.max():.3f})")
    print("\nPer-year county RMSE:")
    print(by_year.pivot(index="test_year", columns="model", values="rmse")[["CNN", "B2D", "B1", "B0"]]
          .round(2).to_string())
    table.assign(epochs=epochs).to_csv("results/05_dev_table.csv", index=False)
    gap = table.set_index("model").loc["B2D", "oos_r2"] - table.set_index("model").loc["CNN", "oos_r2"]
    print(f"\nFix rule (set before any CNN result): clearly worse = dev OOS R2 more than {CLEARLY_WORSE} below B2D."
          f" Gap B2D - CNN = {gap:+.3f} -> {'clearly worse: one fix allowed' if gap > CLEARLY_WORSE else 'no fix'}")
    log(f"dev run done in {(time.time() - start) / 60:.1f} min")


# ---------- Step 3: full run ----------

def part_file(kind, crop, report):
    """One finished crop x report part: kind = preds (seed mean), seeds (one column per seed) or info."""
    return os.path.join(PARTS_FOLDER, f"{kind}_{crop}_{report}.csv")


def weights_file(year, seed):
    """Saved corn SEP weights of one fold and seed."""
    return os.path.join(WEIGHTS_FOLDER, f"{year}_s{seed}.pt")


def run_part(data, crop, report):
    """The CNN for one crop x report over every test year, every seed. Returns seed-mean predictions,
    per-seed predictions and fold info. Saves the weights for corn SEP."""
    preds, seeds, info = [], [], []
    for year in TEST_YEARS:
        if (year, report) not in data["report_dates"]:
            continue
        start = time.time()
        x_tr, y_tr, x_te, test, sc = build_tensors(data, crop, report, year)
        weights = features.weight_acres(data["master"], crop, year)
        p, models = fit_predict(x_tr, y_tr, x_te, sc["y_std"], EPOCHS)
        preds.append(evaluate.prediction_rows("CNN", crop, report, test, p.mean(axis=0), weights))
        one = pd.DataFrame({"crop": crop, "report": report, "test_year": year, "fips": test["fips"].to_numpy()})
        for seed, pred in zip(SEEDS, p):
            one[f"pred_s{seed}"] = pred
        seeds.append(one)
        if crop == "corn" and report == "SEP":
            os.makedirs(WEIGHTS_FOLDER, exist_ok=True)
            for seed, model in zip(SEEDS, models):
                torch.save({k: v.cpu() for k, v in model.state_dict().items()}, weights_file(year, seed))
        info.append({"crop": crop, "report": report, "test_year": year, "n_train": len(x_tr), "n_test": len(x_te),
                     "k_steps": len(sc["steps"]), "first_step": sc["steps"][0], "last_step": sc["steps"][-1],
                     "n_filled": sc["n_filled"], "n_cells": sc["n_cells"], "y_std": sc["y_std"],
                     "seconds": time.time() - start})
        log(f"  {crop} {report} {year}: train {x_tr.shape}, {time.time() - start:.0f} s")
        del x_tr, x_te, models
        if DEVICE == "mps":
            torch.mps.empty_cache()
    return [pd.concat(t, ignore_index=True) for t in (preds, seeds)] + [pd.DataFrame(info)]


def run_full():
    """Every crop x report, each part saved as soon as it is done; finished parts are skipped on a restart
    (delete results/predictions/CNN_parts to start over)."""
    data = load_data()
    os.makedirs(PARTS_FOLDER, exist_ok=True)
    start = time.time()
    log(f"full run: E = {EPOCHS}, seeds {SEEDS}, device {DEVICE}")
    for crop in features.CROPS:
        for report in FIT_REPORTS:
            if os.path.exists(part_file("preds", crop, report)):
                log(f"skip {crop} {report}: already done")
                continue
            log(f"start {crop} {report}")
            preds, seeds, info = run_part(data, crop, report)
            write_atomic(seeds, part_file("seeds", crop, report))
            write_atomic(info, part_file("info", crop, report))
            write_atomic(preds, part_file("preds", crop, report))   # last: marks the part as finished
            log(f"saved {crop} {report} ({(time.time() - start) / 60:.1f} min since this run started)")
    log(f"all parts done in {(time.time() - start) / 60:.1f} min")


def year_levels(preds):
    """m(model): acre-weighted mean prediction per model x crop x report x year. Rows without past acres
    (weight NaN) are left out, as in the national forecast."""
    ok = preds[preds["weight_acres"].notna()]
    num = (ok["weight_acres"] * ok["pred_anomaly"]).groupby([ok[c] for c in evaluate.GROUP + ["test_year"]]).sum()
    den = ok.groupby(evaluate.GROUP + ["test_year"])["weight_acres"].sum()
    return (num / den).rename("level")


def level_shift(cnn, b1, name="CNN_L"):
    """CNN_L = CNN - m(CNN) + m(B1) per crop x report x year: the CNN's county ranking, B1's year level."""
    keys = ["crop", "report", "test_year"]
    m_cnn = year_levels(cnn).droplevel("model").rename("m_cnn").reset_index()
    m_b1 = year_levels(b1).droplevel("model").rename("m_b1").reset_index()
    out = cnn.merge(m_cnn, on=keys).merge(m_b1, on=keys)
    out["pred_anomaly"] = out["pred_anomaly"] - out["m_cnn"] + out["m_b1"]
    return out.assign(model=name)[evaluate.PRED_COLUMNS]


def ensemble(cnn, b2d):
    """ENS = plain average of CNN and B2D on the same rows (no fitted weights)."""
    both = cnn.merge(b2d[evaluate.ROW_KEY + ["pred_anomaly"]], on=evaluate.ROW_KEY, suffixes=("", "_b2d"),
                     validate="one_to_one")
    both["pred_anomaly"] = (both["pred_anomaly"] + both["pred_anomaly_b2d"]) / 2
    return both.assign(model="ENS")[evaluate.PRED_COLUMNS]


def level_hand_test():
    """The hand test of CNN_L: acres 100 and 300, CNN -10 and +2 -> m(CNN) = -1.0; m(B1) = +3.0
    -> CNN_L = -6.0 and +6.0."""
    base = {"crop": "corn", "report": "SEP", "test_year": 2020, "fips": ["A", "B"], "state_fips": "19",
            "trend": 180.0, "actual_anomaly": [0.0, 1.0], "weight_acres": [100.0, 300.0]}
    cnn = pd.DataFrame({**base, "model": "CNN", "pred_anomaly": [-10.0, 2.0]})[evaluate.PRED_COLUMNS]
    b1 = pd.DataFrame({**base, "model": "B1", "pred_anomaly": [3.0, 3.0]})[evaluate.PRED_COLUMNS]
    m = year_levels(cnn).iloc[0]
    got = list(level_shift(cnn, b1)["pred_anomaly"])
    return ("CNN_L hand test (acres 100/300, CNN -10/+2, m(B1) +3)", "m(CNN) -1.0; CNN_L -6.0, +6.0",
            f"m(CNN) {m}; CNN_L {got}", m == -1.0 and np.allclose(got, [-6.0, 6.0], atol=1e-12))


def seed_level_sd(cnn):
    """Label-free: per fold, the SD across seeds of the acre-weighted mean prediction (bu/acre); median per
    crop x report, dev folds vs holdout folds."""
    rows = []
    for crop in features.CROPS:
        for report in FIT_REPORTS:
            seeds = pd.read_csv(part_file("seeds", crop, report), dtype={"fips": str})
            w = cnn[["crop", "report", "test_year", "fips", "weight_acres"]]
            seeds = seeds.merge(w, on=["crop", "report", "test_year", "fips"], validate="one_to_one")
            seeds = seeds[seeds["weight_acres"].notna()]
            for year, g in seeds.groupby("test_year"):
                levels = [np.average(g[f"pred_s{s}"], weights=g["weight_acres"]) for s in SEEDS]
                rows.append({"crop": crop, "report": report, "test_year": year,
                             "set": "dev" if year in DEV_YEARS else "holdout",
                             "level_sd": float(np.std(levels, ddof=1)), "level_mean": float(np.mean(levels))})
    return pd.DataFrame(rows)


def finish():
    """CNN.csv, ENS.csv, CNN_L.csv from the parts, then the Step 3 checks."""
    rd = features.load_report_dates()
    parts = [pd.read_csv(part_file("preds", c, r), dtype={"fips": str, "state_fips": str})
             for c in features.CROPS for r in FIT_REPORTS]
    cnn = features.copy_nov_to_jan(pd.concat(parts, ignore_index=True), rd)
    base = evaluate.load_predictions(["B1", "B2D"])
    ens = ensemble(cnn, base[base["model"] == "B2D"])
    cnn_l = level_shift(cnn, base[base["model"] == "B1"])
    evaluate.save_predictions(pd.concat([cnn, ens, cnn_l], ignore_index=True))
    preds = evaluate.load_predictions()
    models = sorted(preds["model"].unique())
    checks = []
    try:
        evaluate.check_same_rows(preds)
        same = True
    except ValueError as err:
        print("ROW MISMATCH:", err)
        same = False
    checks.append(("same rows as every Phase 2 model", f"identical for {len(models)} models", f"{same}; "
                   f"{len(cnn):,} rows per model ({', '.join(models)})", same))
    n_nan = {m: int(preds.loc[preds["model"] == m, "pred_anomaly"].isna().sum()) for m in ["CNN", "ENS", "CNN_L"]}
    checks.append(("NaN predictions", "0 in CNN, ENS, CNN_L", n_nan, sum(n_nan.values()) == 0))
    checks.append(level_hand_test())
    # In memory (full floats); the CSVs keep 10 significant digits, which shows up as ~1e-9 differences
    keys = ["crop", "report", "test_year"]
    r = {}
    for name, table in [("memory", pd.concat([cnn, cnn_l])), ("csv", preds[preds["model"].isin(["CNN", "CNN_L"])])]:
        r[name] = evaluate.county_year_scores(table).pivot_table(index=keys, columns="model", values="r")
    diff = float((r["memory"]["CNN"] - r["memory"]["CNN_L"]).abs().max())
    diff_csv = float((r["csv"]["CNN"] - r["csv"]["CNN_L"]).abs().max())
    checks.append(("within-year r, CNN_L vs CNN (a constant shift per year)", "max diff < 1e-12 in memory",
                   f"{diff:.1e} in memory ({diff_csv:.1e} from the 10-digit CSVs), {len(r['memory'])} crop x report"
                   " x years", diff < 1e-12))
    lv = year_levels(pd.concat([cnn_l, base[base["model"] == "B1"]])).unstack("model")
    diff = float((lv["CNN_L"] - lv["B1"]).abs().max())
    checks.append(("m(CNN_L) == m(B1) every year, in memory", "max diff < 1e-9", f"{diff:.1e}", diff < 1e-9))
    features.print_checks(checks)

    sd = seed_level_sd(cnn)
    sd.to_csv(SEED_SD_FILE, index=False)
    pd.set_option("display.width", 200)
    print("\nSD across the 5 seeds of the acre-weighted mean prediction (bu/acre), median over folds (label-free):")
    print(evaluate.sort_reports(sd.groupby(["crop", "report", "set"])["level_sd"].median().unstack("set")
                                .reset_index())[["crop", "report", "dev", "holdout"]].round(2).to_string(index=False))

    bias = evaluate.bias_table(preds[preds["model"].isin(["CNN", "B2D", "ENS", "CNN_L"])])
    for value in ["mean_error", "error_slope_per_year", "error_slope_no2012"]:
        wide = bias.pivot_table(index=["crop", "report"], columns="model", values=value, sort=False)
        print(f"\n{value} (bu/acre{'' if value == 'mean_error' else ' per year'}):")
        print(wide[["CNN", "B2D", "ENS", "CNN_L"]].drop(index="JAN", level="report").round(2).to_string())


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "test"
    if what == "test":
        features.print_checks(run_tests())
    elif what == "dev":
        run_dev()
    elif what == "full":
        run_full()
        finish()
    elif what == "finish":
        finish()
