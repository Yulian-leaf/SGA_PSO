import time
import csv
import itertools
import numpy as np
from cec2017.functions import all_functions
from super_pso import Super_PSO

FUNCTION_IDS = [1, 12, 13, 18, 30]

regroup_values = [50, 100, 200]
stag_values = [10, 20, 50]
reinit_modes = ['uniform', 'perturb']
perturb_scales = [0.01, 0.05]

# Construct parameter combinations
param_list = []
for r, s, mode in itertools.product(regroup_values, stag_values, reinit_modes):
    if mode == 'uniform':
        param_list.append({'regroup': r, 'stagnation': s, 'reinit_mode': 'uniform', 'reinit_scale': None})
    else:
        for sc in perturb_scales:
            param_list.append({'regroup': r, 'stagnation': s, 'reinit_mode': 'perturb', 'reinit_scale': sc})

# Quick settings to keep runtime reasonable
MAX_FEs = 5000
N = 30
D = 10

results = []

print(f"Running grid: {len(param_list)} combos, functions: {FUNCTION_IDS}, Max_FEs={MAX_FEs}")

for combo_idx, params in enumerate(param_list, 1):
    print(f"Combo {combo_idx}/{len(param_list)}: {params}")
    for fid in FUNCTION_IDS:
        np.random.seed(0)
        cec_func = all_functions[fid - 1]
        sp = Super_PSO(obj_func=cec_func, Max_FEs=MAX_FEs, N=N, D=D, F=1.618, Pc=0.4, Pm=0.2,
                       w_start=0.8, w_end=0.3, K=10)
        sp.regroup_interval = params['regroup']
        sp.stagnation_threshold = params['stagnation']
        sp.reinit_mode = params['reinit_mode']
        if params['reinit_mode'] == 'perturb' and params['reinit_scale'] is not None:
            sp.reinit_scale = params['reinit_scale']

        t0 = time.perf_counter()
        hist = sp.run()
        t1 = time.perf_counter()

        theoretical_optimum = 100 * fid
        error = float(sp.gbest_value) - theoretical_optimum
        results.append({
            'combo_idx': combo_idx,
            'regroup': params['regroup'],
            'stagnation': params['stagnation'],
            'reinit_mode': params['reinit_mode'],
            'reinit_scale': params['reinit_scale'],
            'fid': fid,
            'time_s': t1 - t0,
            'best': float(sp.gbest_value),
            'error': error,
            'history_len': len(hist)
        })

# Write CSV
out_csv = 'grid_results.csv'
with open(out_csv, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    writer.writeheader()
    for r in results:
        writer.writerow(r)

# Summarize best combos per function
summary = {}
for fid in FUNCTION_IDS:
    entries = [r for r in results if r['fid'] == fid]
    best = min(entries, key=lambda x: x['error'])
    summary[fid] = best

print('\nBest combos per function:')
for fid, best in summary.items():
    print(f"f{fid}: error={best['error']:.4e}, combo=(regroup={best['regroup']}, stagnation={best['stagnation']}, reinit={best['reinit_mode']}, scale={best['reinit_scale']}) time={best['time_s']:.3f}s")

print(f"CSV written to {out_csv}")
