"""Download and convert the public JSSP benchmark instances used for evaluation.

Sources (public; see README for licence/terms notes):
  * OR-Library, J.E. Beasley - jobshop1.txt (ft, la, abz, orb, swv, yn instances)
    http://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/jobshop1.txt
  * JSPLIB (GitHub: tamy0612/JSPLIB) - Taillard instances ta01-ta80 and a table of
    optimal values / best-known bounds for all instances.
    https://github.com/tamy0612/JSPLIB

Output: data/benchmarks.json  {name: {n, m, machines, proc, best_known, lower_bound, source}}
Raw downloads are kept in data/raw/.  Benchmarks are used ONLY for testing, never for
training or hyper-parameter selection.

Usage:  python scripts/prepare_data.py [--taillard 50]
"""
import argparse
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jssp.instances import DATA_DIR, parse_orlib_jobshop1, parse_standard  # noqa: E402

ORLIB_URL = "http://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/jobshop1.txt"
JSPLIB_RAW = "https://raw.githubusercontent.com/tamy0612/JSPLIB/master/"


def fetch(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return open(dest, encoding="utf-8", errors="replace").read()
    print("  downloading", url)
    req = urllib.request.Request(url, headers={"User-Agent": "jssp-benchmark-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read().decode("utf-8", errors="replace")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "w", encoding="utf-8") as f:
        f.write(data)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--taillard", type=int, default=80, help="how many Taillard instances (ta01..)")
    args = ap.parse_args()
    raw = os.path.join(DATA_DIR, "raw")
    os.makedirs(raw, exist_ok=True)

    db = {}
    # 1) OR-Library ---------------------------------------------------------------------
    print("OR-Library jobshop1.txt")
    text = fetch(ORLIB_URL, os.path.join(raw, "jobshop1.txt"))
    for name, (n, m, mach, proc) in parse_orlib_jobshop1(text).items():
        db[name] = dict(n=n, m=m, machines=mach, proc=proc, source="OR-Library jobshop1.txt")
    print(f"  parsed {len(db)} instances")

    # 2) JSPLIB: bounds table + Taillard instances --------------------------------------
    print("JSPLIB instances.json")
    meta = json.loads(fetch(JSPLIB_RAW + "instances.json", os.path.join(raw, "jsplib_instances.json")))
    bounds = {}
    for d in meta:
        opt = d.get("optimum")
        b = d.get("bounds") or {}
        bounds[d["name"]] = dict(best_known=opt if opt is not None else b.get("upper"),
                                 lower_bound=opt if opt is not None else b.get("lower"),
                                 optimal=opt is not None)
    for i in range(1, args.taillard + 1):
        name = f"ta{i:02d}"
        entry = next((d for d in meta if d["name"] == name), None)
        if entry is None:
            continue
        txt = fetch(JSPLIB_RAW + entry["path"], os.path.join(raw, "jsplib", name + ".txt"))
        n, m, mach, proc = parse_standard(txt)
        db[name] = dict(n=n, m=m, machines=mach, proc=proc, source="JSPLIB (Taillard 1993)")
    for name, d in db.items():
        d.update(bounds.get(name, dict(best_known=None, lower_bound=None, optimal=False)))

    out = os.path.join(DATA_DIR, "benchmarks.json")
    with open(out, "w") as f:
        json.dump(db, f)
    known = sum(1 for d in db.values() if d["best_known"])
    print(f"wrote {out}: {len(db)} instances ({known} with best-known values)")


if __name__ == "__main__":
    main()
