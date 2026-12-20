"""Leakage-free evaluation of the delay model on the collected stop data.

Usage:  python analysis/eval_time_split.py [data/stops] [results_dir]

Each row is one real stop (no repeated scrapes). Target: arrival delay in minutes.
Pre-departure features are all known from the timetable before the train leaves
its origin: route, station, stop position, scheduled local hour, day of week.

  A  random 80/20 split over stops          (stops from one train run land on both sides)
  B  split by train run                     (no run on both sides)
  C  time split: train on earlier runs, test on the last 20% of runs   <- headline
  D  as C, plus the delay at the previous stop (an en-route update, not pre-departure)
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

SRC = sys.argv[1] if len(sys.argv) > 1 else "data/stops"
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "analysis/results")
OUT.mkdir(parents=True, exist_ok=True)
RF = dict(n_estimators=100, max_depth=15, min_samples_leaf=20, random_state=42, n_jobs=-1)


def metrics(y, p):
    return dict(MAE=round(float(mean_absolute_error(y, p)), 2),
                RMSE=round(float(np.sqrt(mean_squared_error(y, p))), 2),
                R2=round(float(r2_score(y, p)), 4))


df = pd.concat([pd.read_csv(f, dtype={"train_num": str}) for f in sorted(glob.glob(f"{SRC}/*.csv"))],
               ignore_index=True)
df = df.drop_duplicates(["run_id", "station_code", "stop_index"])
df = df.dropna(subset=["delay_arr_min", "sch_arr"])
df = df[(df["delay_arr_min"] >= -60) & (df["delay_arr_min"] <= 500)].copy()

# local scheduled time: the ISO strings carry the station's own UTC offset
local = df["sch_arr"].str.slice(0, 19).pipe(pd.to_datetime, errors="coerce")
df["hour"] = local.dt.hour
df["day_of_week"] = local.dt.dayofweek
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
df["run_start"] = pd.to_datetime(df["run_start_sched"], utc=True, errors="coerce")
sch_utc = pd.to_datetime(df["sch_arr"], utc=True, errors="coerce")
df["mins_since_start"] = (sch_utc - df["run_start"]).dt.total_seconds() / 60
df["route_code"] = df["route_name"].astype("category").cat.codes
df["station_code_n"] = df["station_code"].astype("category").cat.codes
df["route_frac"] = df["stop_index"] / df["n_stops"]
df = df.dropna(subset=["hour", "run_start", "mins_since_start"])

PRE = ["route_code", "station_code_n", "stop_index", "n_stops", "route_frac",
       "hour", "day_of_week", "is_weekend", "mins_since_start"]
y = df["delay_arr_min"].values
info = dict(stops=int(len(df)), runs=int(df["run_id"].nunique()), routes=int(df["route_name"].nunique()),
            first_run=str(df["run_start"].min()), last_run=str(df["run_start"].max()))
res = []


def fit_eval(label, Xtr, ytr, Xte, yte):
    for name, m in [("RF", RandomForestRegressor(**RF)), ("HistGB", HistGradientBoostingRegressor(random_state=42))]:
        m.fit(Xtr, ytr)
        res.append(dict(exp=label, model=name, n_train=len(ytr), n_test=len(yte), **metrics(yte, m.predict(Xte))))
        print(res[-1], flush=True)


# A: random split over stops
Xtr, Xte, ytr, yte = train_test_split(df[PRE].values, y, test_size=0.2, random_state=42)
fit_eval("A random split over stops", Xtr, ytr, Xte, yte)

# B: split by run
tr_i, te_i = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(df, groups=df["run_id"]))
fit_eval("B split by train run", df.iloc[tr_i][PRE].values, y[tr_i], df.iloc[te_i][PRE].values, y[te_i])

# C: time split
cut = df.drop_duplicates("run_id")["run_start"].quantile(0.8)
tr, te = df[df["run_start"] < cut], df[df["run_start"] >= cut]
info["time_cutoff_utc"] = str(cut)
res.append(dict(exp="C time split", model="Baseline: training mean", n_train=len(tr), n_test=len(te),
                **metrics(te["delay_arr_min"], np.full(len(te), tr["delay_arr_min"].mean()))))
rs = tr.groupby(["route_name", "station_code"])["delay_arr_min"].mean().rename("rs")
rm = tr.groupby("route_name")["delay_arr_min"].mean().rename("rm")
b = te.join(rs, on=["route_name", "station_code"]).join(rm, on="route_name")
b = b["rs"].fillna(b["rm"]).fillna(tr["delay_arr_min"].mean())
res.append(dict(exp="C time split", model="Baseline: route+station historical mean", n_train=len(tr),
                n_test=len(te), **metrics(te["delay_arr_min"], b)))
fit_eval("C time split", tr[PRE].values, tr["delay_arr_min"].values, te[PRE].values, te["delay_arr_min"].values)

# D: en-route update with previous stop's delay
df = df.sort_values(["run_id", "stop_index"])
df["prev_delay"] = df.groupby("run_id")["delay_arr_min"].shift(1)
d = df.dropna(subset=["prev_delay"])
tr4, te4 = d[d["run_start"] < cut], d[d["run_start"] >= cut]
res.append(dict(exp="D time split, en-route", model="Baseline: previous stop delay", n_train=len(tr4),
                n_test=len(te4), **metrics(te4["delay_arr_min"], te4["prev_delay"])))
F4 = PRE + ["prev_delay"]
fit_eval("D time split, en-route", tr4[F4].values, tr4["delay_arr_min"].values, te4[F4].values,
         te4["delay_arr_min"].values)

out = pd.DataFrame(res)
out.to_csv(OUT / "results.csv", index=False)
(OUT / "info.json").write_text(json.dumps(info, indent=2))
print(out.to_string(index=False))
print(json.dumps(info, indent=2))
