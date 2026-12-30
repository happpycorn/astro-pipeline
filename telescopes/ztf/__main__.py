"""ZTF images of a moving object, from the search to star-free cutouts.

  python -m telescopes.ztf scout  --track eph.csv --start 2018-03-15 --stop 2022-05-20 -o DIR
  python -m telescopes.ztf select -o DIR --need 1.5         best exposure per night and filter
  python -m telescopes.ztf download -o DIR                  exposure, reference, mask
  python -m telescopes.ztf clean -o DIR                     subtract the stars, score
  python -m telescopes.ztf merge -o DIR                     fill masked pixels within a night
  python -m telescopes.ztf sheet -o DIR                     before and after, one stretch

The track is a CSV file with the columns jd, ra, dec, mag, or package.module:NAME of an
object with radec(jd) and mag(jd), or of a function that returns one.

DIR receives exposures.csv, chosen.csv, the cutouts, clean/, night/ and report.csv. Every
step continues where it stopped. After `clean`, `select` passes over the exposures that failed
for the next best ones, so select, download and clean can be repeated until nothing changes.
"""

import argparse
import os
import sys
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # The work is shared among processes instead.

import numpy as np
import pandas as pd

from telescopes.ztf import settings


def _scout(args):
    from astropy.time import Time

    from telescopes.ztf.scout import load_track, scout

    start, stop = (Time(t).jd for t in (args.start, args.stop))
    table = scout(load_track(args.track), start, stop, cache=args.output / "meta")
    table.to_csv(args.output / "exposures.csv", index=False)
    print(f"{len(table)} exposures contain the object, {table['nid'].nunique()} nights")
    return 0


def steps(text):
    """A number, or date:value pairs such as 2020-01-01:1.5,2022-05-01:11, linear between."""
    if ":" not in text:
        return float(text)
    from astropy.time import Time

    pairs = [p.rsplit(":", 1) for p in text.split(",")]
    jd, value = Time([p[0] for p in pairs]).jd, [float(p[1]) for p in pairs]
    return lambda when, mag: np.interp(when, jd, value)


def _select(args):
    from telescopes.ztf import selection

    ranked = selection.rank(
        pd.read_csv(args.output / "exposures.csv"),
        args.need,
        args.size,
        args.filters,
        args.min_maglimit,
    )
    report = args.output / "report.csv"
    failed = {}
    if report.exists():
        done = pd.read_csv(report).set_index("name")["SCORE"]
        failed = done[done < args.min_score].to_dict()
        ranked = selection.demote(ranked, failed)
    table = selection.best(ranked, args.per_night)
    table.to_csv(args.output / "chosen.csv", index=False)
    whole = table[table["room"] >= table["need"]]["nid"].nunique()
    print(
        f"{len(table)} exposures in {table['nid'].nunique()} nights, enough room in {whole}, "
        f"{len(failed)} failed exposures moved to the end"
    )
    return 0


def _chosen(args):
    from telescopes.ztf.downloader import Chosen

    table = pd.read_csv(args.output / "chosen.csv")
    if getattr(args, "names", None):
        table = table[table["name"].isin(args.names)]
    return table, [Chosen(r) for r in table.to_dict("records")]


def _download(args):
    from telescopes.ztf.downloader import download

    failed = download(_chosen(args)[0], args.output / "cutouts")
    pd.DataFrame(failed, columns=["name", "kind", "reason"]).to_csv(
        args.output / "missing.csv", index=False
    )
    return 1 if failed else 0


def _clean(args):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    from telescopes.ztf.clean import run_one
    from telescopes.ztf.downloader import paths

    table, rows = _chosen(args)
    report = args.output / "report.csv"
    old = pd.read_csv(report) if report.exists() else pd.DataFrame({"name": []})
    ready = set() if args.again or args.names else set(old["name"])
    jobs, absent = [], 0
    for row in rows:
        files = paths(args.output / "cutouts", row)
        if not (files["sci"].exists() and files["ref"].exists()):
            absent += 1
        elif row.name not in ready:
            jobs.append((row, files, args.output / "clean" / f"{row.name}.fits", args.radius))
    new = []
    # Fresh processes, because a copy of one that has used OpenCV threads can hang.
    with ProcessPoolExecutor(args.workers, multiprocessing.get_context("spawn")) as pool:
        for i, info in enumerate(pool.map(run_one, jobs), 1):
            new.append(info)
            if i % 25 == 0 or i == len(jobs):  # An interrupted run keeps its results.
                keep = old[~old["name"].isin([r["name"] for r in new])]
                table = pd.concat([keep, pd.DataFrame(new)], ignore_index=True)
                part = report.with_suffix(".part")
                table.sort_values("name").to_csv(part, index=False)
                part.replace(report)
                print(f"{i}/{len(jobs)}", flush=True)
    if new:
        new = pd.DataFrame(new)
        good = int((new["SCORE"] >= settings.CLEAN_SCORE).sum())
        print(f"{len(new)} cleaned, {good} with a score of {settings.CLEAN_SCORE} or more")
        for row in new[new["FLAGS"] == "ERROR"].itertuples():
            print(f"{row.name}: {row.error}")
    print(f"{absent} chosen exposures have no cutout or no reference yet")
    return 0


def _merge(args):
    from telescopes.ztf.night import merge

    report = pd.read_csv(args.output / "report.csv")
    report = report[report["SCORE"] >= args.min_score].sort_values("SCORE", ascending=False)
    rows = []
    for night, group in report.groupby("nid"):
        files = [args.output / "clean" / f"{n}.fits" for n in group["name"]]
        head = merge(files, args.output / "night" / f"{group['name'].iloc[0][:8]}.fits")
        keep = ("EXPOSURE", "FILTER", "OBSJD", "SCORE", "COVER0", "COVER", "REFILL")
        rows.append({"nid": night, "exposures": len(files), **{k: head[k] for k in keep}})
    pd.DataFrame(rows).to_csv(args.output / "nights.csv", index=False)
    print(f"{len(rows)} nights")
    return 0


def _sheet(args):
    from telescopes.ztf.downloader import paths
    from telescopes.ztf.sheet import sheet

    _, rows = _chosen(args)
    pairs = [
        (args.output / "clean" / f"{r.name}.fits", paths(args.output / "cutouts", r)["sci"])
        for r in rows
    ]
    pairs = [p for p in pairs if p[0].exists() and p[1].exists()]
    if not pairs:
        raise SystemExit("No cleaned image yet.")
    pick = np.unique(np.linspace(0, len(pairs) - 1, min(args.count, len(pairs))).astype(int))
    done, originals = zip(*(pairs[i] for i in pick))
    print(sheet(done, originals, args.output / "sheet.png", half=args.half))
    return 0


def parser():
    ap = argparse.ArgumentParser(
        prog="python -m telescopes.ztf",
        description=__doc__,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    commands = ap.add_subparsers(dest="command", required=True)

    def command(name, run, text):
        made = commands.add_parser(name, help=text, description=text)
        made.set_defaults(run=run)
        made.add_argument("-o", "--output", type=Path, required=True, help="working folder")
        return made.add_argument

    add = command("scout", _scout, "search IRSA along the track")
    add("--track", required=True, help="CSV file, or package.module:NAME")
    add("--start", required=True, help="first date")
    add("--stop", required=True, help="last date")

    add = command("select", _select, "choose the best exposure per night and filter")
    dated = "or DATE:VALUE,DATE:VALUE for one that changes"
    add("--need", type=steps, default=settings.ROOM_ARCMIN, help=f"free space, arcmin, {dated}")
    add("--size", type=steps, default=settings.CUTOUT_DEG, help=f"cutout width, degrees, {dated}")
    add("--filters", nargs="+", default=list(settings.FILTERS))
    add("--min-maglimit", type=float, default=settings.MIN_MAGLIMIT)
    add("--per-night", type=int, default=1, help="exposures per night and filter")
    add("--min-score", type=float, default=settings.CLEAN_SCORE, help="for cleaned ones")

    add = command("download", _download, "fetch the missing cutouts")
    add("--names", nargs="+", help="only these exposures")

    add = command("clean", _clean, "subtract the stars and score the result")
    add("--names", nargs="+", help="only these exposures, also if they are done")
    add("--again", action="store_true", help="repeat all")
    add("--radius", type=float, default=settings.OBJECT_ARCSEC, help="arcsec kept out of the sky")
    add("--workers", type=int, default=3)

    add = command("merge", _merge, "fill masked pixels from the other exposures of the night")
    add("--min-score", type=float, default=settings.CLEAN_SCORE)

    add = command("sheet", _sheet, "contact sheet before and after")
    add("--names", nargs="+", help="only these exposures")
    add("--count", type=int, default=12, help="exposures, evenly spread")
    add("--half", type=int, help="crop to this many pixels around the core")
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
