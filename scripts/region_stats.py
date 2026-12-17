"""Summaries of the error regions written by nnunet_inspect.py (``regions.csv``).

1. GT regions found vs. how visible they are in NIR: |contrast| (mean grey level inside the
   region minus a 3-8 px ring around it) >= ``--visible`` grey levels (default 5, the visibility
   rule of lesion_paste.py, fixed beforehand), split by region size and by fold.
2. k-means on the false-positive regions (log area, contrast, distance from the iris centre,
   vertical position, max probability; standardised): size, place and contrast of each group and
   the subjects it comes from. The silhouette score for k = 2..7 shows how clear the groups are.

    python scripts/region_stats.py outputs/inspect_obs_baseline            # writes fp_clusters_k4.csv there
    python scripts/region_stats.py outputs/inspect_obs_baseline --k 3
"""
import argparse
import os

import numpy as np
import pandas as pd

VIEW = 320  # nnunet_inspect.py: coordinates in the centre 320 x 320 of the 512 canvas


def visibility(d, thr):
    g = d[d.kind.isin(["hit", "missed"])].copy()
    g["found"] = g.kind == "hit"
    g["vis"] = np.where(g.contrast.abs() >= thr, "visible", "faint")
    g["size"] = pd.cut(g.area, [0, 100, 500, 2000, np.inf], labels=["<100", "100-500", "500-2000", ">=2000"])
    print(f"== GT regions: {len(g)}, found {int(g.found.sum())} ({g.found.mean():.1%}); "
          f"visible = |contrast| >= {thr:g} grey levels")
    for v, x in g.groupby("vis"):
        print(f"  {v:8s} {len(x):4d} regions, found {int(x.found.sum()):4d} ({x.found.mean():.1%}), "
              f"{x.area.sum() / g.area.sum():.1%} of the lesion px")
    t = g.groupby(["size", "vis"], observed=True).found.agg(["sum", "size"]).unstack(1)
    print("\nfound / regions by size and visibility");
    print(t.to_string())
    print("\nfound / regions by fold and visibility")
    print(g.groupby(["fold", "vis"]).found.agg(["sum", "size"]).unstack(1).to_string())


def clusters(d, k, out):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
    f = d[d.kind.isin(["fp_healthy", "fp_lesion"])].copy()
    if len(f) < 8:
        print("too few false-positive regions to cluster")
        return
    f["dy"] = f.cy - VIEW / 2  # + = below the iris centre
    X = StandardScaler().fit_transform(np.column_stack(
        [np.log10(f.area), f.contrast, f.dist_from_centre, f.dy, f.max_prob.fillna(1.0)]))
    sil = {n: silhouette_score(X, KMeans(n, n_init=20, random_state=0).fit_predict(X))
           for n in range(2, min(8, len(f)))}
    print(f"\n== k-means on {len(f)} false-positive regions; silhouette "
          + " ".join(f"k{n}={s:.2f}" for n, s in sil.items()) + " (below ~0.3: weak grouping)")
    f["cluster"] = KMeans(k, n_init=20, random_state=0).fit_predict(X)
    s = f.groupby("cluster").agg(n=("area", "size"), px=("area", "sum"), area_med=("area", "median"),
                                 contrast=("contrast", "median"), dist=("dist_from_centre", "median"),
                                 dy=("dy", "median"), prob=("max_prob", "median"),
                                 healthy=("kind", lambda x: int((x == "fp_healthy").sum())))
    s["px_share"] = (s.px / s.px.sum()).round(3)
    s["subjects"] = f.groupby("cluster").subject.agg(
        lambda x: ", ".join(f"{a}:{b}" for a, b in x.value_counts().head(3).items()))
    print("(dist: px from the iris centre; dy: + below the centre; contrast: inside - ring)")
    print(s.to_string())
    path = os.path.join(out, f"fp_clusters_k{k}.csv")
    f.to_csv(path, index=False)
    print("per region ->", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="output folder of nnunet_inspect.py (holds regions.csv)")
    ap.add_argument("--visible", type=float, default=5.0, help="|contrast| for a visible region (grey levels)")
    ap.add_argument("--k", type=int, default=4, help="k-means groups of the false-positive regions")
    args = ap.parse_args()
    d = pd.read_csv(os.path.join(args.folder, "regions.csv"), dtype={"subject": str, "case": str})
    visibility(d, args.visible)
    clusters(d, args.k, args.folder)


if __name__ == "__main__":
    main()
