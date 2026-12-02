"""Compare two joint-mapping files (real2sim) joint by joint, in model degrees.

usage: check_params.py OLD_mapping.json NEW_mapping.json
Prints slope change, offset change at the saved neutral reading, usable-range change and status.
Large changes (> 3 deg or > 5 %) are flagged: retrain/fine-tune with the new package.
"""
import json
import sys

import numpy as np


def load(p):
    return {j['joint'].replace('right_', ''): j for j in json.load(open(p))['joints']}


def rng(j):
    a = j['rad_per_tick'] * j['usable_ticks'][0] + j['offset_rad']
    b = j['rad_per_tick'] * j['usable_ticks'][1] + j['offset_rad']
    return np.rad2deg(sorted((a, b)))


old, new = load(sys.argv[1]), load(sys.argv[2])
flag = 0
print(f'{"joint":12s} {"slope%":>7s} {"neutral deg":>17s} {"usable range old -> new (deg)":>34s}  status')
for k in old:
    o, n = old[k], new[k]
    ds = 100 * (n['rad_per_tick'] / o['rad_per_tick'] - 1)
    t = o['saved_neutral_ticks']
    qo = np.rad2deg(o['rad_per_tick'] * t + o['offset_rad']); qn = np.rad2deg(n['rad_per_tick'] * t + n['offset_rad'])
    ro, rn = rng(o), rng(n)
    big = abs(ds) > 5 or abs(qn - qo) > 3 or np.abs(rn - ro).max() > 3
    flag += big
    print(f'{k:12s} {ds:7.1f} {qo:7.1f} -> {qn:6.1f} [{ro[0]:6.1f},{ro[1]:6.1f}] -> [{rn[0]:6.1f},{rn[1]:6.1f}]  '
          f'{o.get("status","")} -> {n.get("status","")}{"  <-- changed" if big else ""}')
print(f'{flag} joints changed materially')
