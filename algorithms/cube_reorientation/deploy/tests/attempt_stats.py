"""Per-primitive attempt success (an attempt ends at a success or when the goal changes: re-plan / detour / new target)
and median time, for sim npz files from drop_precursors.py and/or real run dirs. Same definition for both."""
import sys
import glob
import numpy as np
NAMES = ["roll", "yaw+", "yaw-"]


def segs(prim, succ, gi, valid=None, real=False):
    """real logs record the goal after the step's update (the success row already holds the new goal);
    the sim logger records it before. An attempt = a run of steps with the same goal index."""
    out = []; s = 0
    end = len(prim) if valid is None else valid
    for i in range(1, end + 1):
        if i == end or gi[i] != gi[s]:
            ok = (succ[i] if real else succ[i - 1]) if i < end else False
            if prim[s] >= 0 and i - s >= 4:
                out.append((prim[s], bool(ok), (i - s) / 20))
            s = i
    return out


def summary(rows, label):
    res = {}
    for k, nm in enumerate(NAMES):
        r = [x for x in rows if x[0] == k]
        ok = [x[2] for x in r if x[1]]
        res[nm] = (len(r), len(ok) / max(len(r), 1), float(np.median(ok)) if ok else -1)
    print(label.ljust(34), "  ".join(f"{nm}: n {n:4d} ok {p:.0%} t {t:.1f}s" for nm, (n, p, t) in res.items()), flush=True)
    return res


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg.endswith(".npz"):
            z = np.load(arg); PR, SC, GI, RS, ds = z["PR"], z["SC"], z["GI"], z["RS"], z["drop_step"]
            rows = []
            for w in range(PR.shape[1]):
                end = ds[w] if ds[w] >= 0 else PR.shape[0]
                rows += segs(PR[:, w], SC[:, w], GI[:, w], end)
            summary(rows, arg.split("/")[-1])
        else:
            sys.path.insert(0, "deploy")
            from cube_deploy.core import Planner
            pl = Planner(); rows = []
            for d in sorted(glob.glob(arg)):
                z = np.load(d + "/steps.npz"); gi = np.array([pl.index(x) for x in z["goal"]])
                rows += segs(z["prim"].astype(int), z["success"].astype(bool), gi, real=True)
            summary(rows, "REAL " + arg)
