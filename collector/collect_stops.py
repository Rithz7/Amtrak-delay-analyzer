"""Collect one row per completed Amtrak station stop from the Amtraker API.

The original scraper logged every stop again on every 15-minute run, so one real
stop appeared ~dozens of times. Here a stop is written once, after the train has
departed it, keyed by (run_id, station_code). Re-running is idempotent.

Rows are stored as plain CSV, one file per day of the train run's scheduled
origin departure (UTC): data/stops/YYYY-MM-DD.csv

Usage:  python collector/collect_stops.py [--out data/stops] [--dry-run] [--from-json file]
Standard library only.
"""
import argparse
import csv
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API_URL = "https://api-v3.amtraker.com/v3/trains"
HEADERS = {"User-Agent": "amtrak-delay-analyzer/2.0 (student research project)"}
# The API also returns VIA Rail (Canada) trains; keep Amtrak only, as the notebook did.
VIA_ROUTES = {'Hudson Bay', 'Canadian', 'Ocean', 'Saguenay', 'Lake Superior', 'Abitibi',
              'Skeena', 'London-Toronto', 'Corridor', 'Windsor-Quebec City'}

FIELDS = ["run_id", "train_id", "train_num", "route_name", "origin", "destination",
          "run_start_sched", "stop_index", "n_stops", "station_code", "station_name",
          "station_tz", "sch_arr", "act_arr", "sch_dep", "act_dep",
          "delay_arr_min", "delay_dep_min", "first_seen_utc"]
KEY = ("run_id", "station_code", "stop_index")


def parse(ts):
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts)
    except (TypeError, ValueError):
        return None


def minutes(sch, act):
    s, a = parse(sch), parse(act)
    if s is None or a is None:
        return ""
    return round((a - s).total_seconds() / 60.0, 1)


def fetch():
    req = urllib.request.Request(API_URL, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def extract(api_data, now_iso):
    rows = []
    for train_num, trains in api_data.items():
        for t in trains:
            route = t.get("routeName", "")
            provider = t.get("provider")
            if route in VIA_ROUTES or (provider and provider != "Amtrak"):
                continue
            stations = t.get("stations", []) or []
            if not stations:
                continue
            first = stations[0]
            start_iso = first.get("schDep") or first.get("schArr") or ""
            start = parse(start_iso)
            if start is None:
                continue
            train_id = t.get("trainID", "")
            run_id = f"{train_id}@{start.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M')}"
            for i, s in enumerate(stations, start=1):
                if s.get("status") != "Departed":
                    continue  # only final, observed values
                sch_arr, act_arr = s.get("schArr", ""), s.get("arr", "")
                sch_dep, act_dep = s.get("schDep", ""), s.get("dep", "")
                if not (act_arr or act_dep):
                    continue
                rows.append({
                    "run_id": run_id, "train_id": train_id,
                    "train_num": t.get("trainNum", train_num), "route_name": route,
                    "origin": t.get("origName", ""), "destination": t.get("destName", ""),
                    "run_start_sched": start_iso, "stop_index": i, "n_stops": len(stations),
                    "station_code": s.get("code", ""), "station_name": s.get("name", ""),
                    "station_tz": s.get("tz", ""),
                    "sch_arr": sch_arr, "act_arr": act_arr, "sch_dep": sch_dep, "act_dep": act_dep,
                    "delay_arr_min": minutes(sch_arr, act_arr),
                    "delay_dep_min": minutes(sch_dep, act_dep),
                    "first_seen_utc": now_iso,
                })
    return rows


def day_of(row):
    return parse(row["run_start_sched"]).astimezone(timezone.utc).strftime("%Y-%m-%d")


def upsert(rows, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    by_day = {}
    for r in rows:
        by_day.setdefault(day_of(r), []).append(r)
    added = 0
    for day, new in sorted(by_day.items()):
        path = out_dir / f"{day}.csv"
        seen = set()
        if path.exists():
            with path.open(newline="") as f:
                for r in csv.DictReader(f):
                    seen.add(tuple(str(r[k]) for k in KEY))
        fresh = [r for r in new if tuple(str(r[k]) for k in KEY) not in seen]
        if not fresh:
            continue
        write_header = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if write_header:
                w.writeheader()
            for r in fresh:
                seen.add(tuple(str(r[k]) for k in KEY))
                w.writerow(r)
        added += len(fresh)
    return added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/stops")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--from-json", help="read an API response from a file instead of the network")
    a = ap.parse_args()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    data = json.loads(Path(a.from_json).read_text()) if a.from_json else fetch()
    rows = extract(data, now)
    n_trains = sum(len(v) for v in data.values())
    print(f"{now} trains_in_api={n_trains} departed_amtrak_stops={len(rows)}")
    if a.dry_run:
        print("dry run: nothing written")
        return 0 if n_trains else 1
    print(f"new_stops_written={upsert(rows, Path(a.out))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
