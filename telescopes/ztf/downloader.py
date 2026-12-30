"""Cutouts of the exposure, its reference image and its mask, from IRSA.

A file is written as .part and renamed when it is complete, so a stopped run can go on.
"""

import gzip
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from telescopes.ztf import settings

KINDS = ("sci", "ref", "msk")


def url(row, kind):
    """Address of the full quadrant image. The cutout is asked for with parameters."""
    field, chip, quad, band = int(row.field), int(row.ccdid), int(row.qid), row.filtercode
    if kind == "ref":
        return (
            f"{settings.DATA_URL}/ref/{field // 1000:03d}/field{field:06d}/{band}"
            f"/ccd{chip:02d}/q{quad}/ztf_{field:06d}_{band}_c{chip:02d}_q{quad}_refimg.fits"
        )
    day = str(int(row.filefracday))
    return (
        f"{settings.DATA_URL}/sci/{day[:4]}/{day[4:8]}/{day[8:]}"
        f"/ztf_{day}_{field:06d}_{band}_c{chip:02d}_o_q{quad}_{kind}img.fits"
    )


def fetch(session, address, path, ra, dec, size, wait=settings.WAIT_SEC):
    """Get one cutout. Returns its size in bytes, 0 if it was there, or the reason it failed."""
    path = Path(path)
    if path.exists():
        return 0
    params = {"center": f"{ra:.6f},{dec:.6f}", "size": f"{size:g}", "gzip": "false"}
    reason = "no answer"
    for attempt in range(settings.ATTEMPTS):
        if attempt:
            time.sleep(wait * attempt)
        try:
            answer = session.get(address, params=params, timeout=settings.TIMEOUT)
            data = answer.content
            if data[:2] == b"\x1f\x8b":
                data = gzip.decompress(data)
        except (requests.RequestException, OSError, EOFError) as problem:
            reason = type(problem).__name__
            continue
        if answer.status_code == 200 and data[:6] == b"SIMPLE" and len(data) % 2880 == 0:
            part = path.with_name(path.name + ".part")
            part.write_bytes(data)
            part.replace(path)
            return len(data)
        reason = f"HTTP {answer.status_code}"
        if answer.status_code in (400, 404):
            break  # The file does not exist, so asking again is useless.
    return reason


def folder(root, kind, size):
    """Cutouts of different sizes stay apart, because the name does not tell the size."""
    return Path(root) / f"{kind}-{round(size * 60)}arcmin"


def paths(root, row):
    return {k: folder(root, k, row.size) / f"{row.name}.fits" for k in KINDS}


def download(table, root, kinds=KINDS, session=None, wait=settings.WAIT_SEC, report=print):
    """Fetch every missing cutout of a chosen table. Returns [(name, kind, reason)] of failures."""
    session = session or requests.Session()
    rows = [Chosen(r) for r in table.to_dict("records")]
    jobs = [(row, kind) for row in rows for kind in kinds]
    for row, kind in jobs:
        folder(root, kind, row.size).mkdir(parents=True, exist_ok=True)

    def one(job):
        row, kind = job
        place = paths(root, row)[kind]
        return fetch(session, url(row, kind), place, row.ra, row.dec, row.size, wait)

    failed, total = [], 0
    with ThreadPoolExecutor(settings.CONNECTIONS) as pool:
        for i, ((row, kind), got) in enumerate(zip(jobs, pool.map(one, jobs)), 1):
            if isinstance(got, str):
                failed.append((row.name, kind, got))
                report(f"missing {kind} {row.name}: {got}")
            else:
                total += got
            if i % 100 == 0 or i == len(jobs):
                report(f"{i}/{len(jobs)} files, {total / 1e6:.0f} MB, {len(failed)} missing")
    return failed


class Chosen:
    """One row of the chosen table. A plain tuple would confuse the columns name and size."""

    def __init__(self, record):
        self.__dict__.update(record)
