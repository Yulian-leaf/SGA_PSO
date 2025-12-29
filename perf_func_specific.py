import csv
import time
import numpy as np
from cec2017.functions import all_functions
from super_pso import Super_PSO

CSV = 'grid_results.csv'
FUNCTION_IDS = [1, 12, 13, 18, 30]
MAX_FEs = 10000
N = 30
D = 10

# 读取 CSV，构建每个函数的最佳条目（最小 error）
best_per_func = {}
with open(CSV, 'r', newline='') as f:
    reader = csv.DictReader(f)
    for row in reader:
        fid = int(row['fid'])
        err = float(row['error'])
        if fid not in best_per_func or err < float(best_per_func[fid]['error']):
            best_per_func[fid] = row

print('Best combos loaded for functions: ', sorted(best_per_func.keys()))

results = []

for fid in FUNCTION_IDS:
    np.random.seed(0)
    cec_func = all_functions[fid - 1]

    # baseline run
    sp_base = Super_PSO(obj_func=cec_func, Max_FEs=MAX_FEs, N=N, D=D, F=1.618, Pc=0.4, Pm=0.2,
                        w_start=0.8, w_end=0.3, K=10, dem_mode='vector', adaptive=False)
    t0 = time.perf_counter()
    hist_base = sp_base.run()
    t1 = time.perf_counter()
    base_best = float(sp_base.gbest_value)

    # function-specific settings from CSV (if exist)
    if fid in best_per_func:
        entry = best_per_func[fid]
        # parse values
        regroup = int(entry['regroup'])
        stagnation = int(entry['stagnation'])
        reinit_mode = entry['reinit_mode']
        reinit_scale = entry['reinit_scale']
        reinit_scale = float(reinit_scale) if reinit_scale and reinit_scale.lower() != 'none' else None
    else:
        # fallback to defaults
        regroup = 100
        stagnation = max(20, int(0.5 * N))
        reinit_mode = 'uniform'
        reinit_scale = None

    np.random.seed(0)
    sp_fs = Super_PSO(obj_func=cec_func, Max_FEs=MAX_FEs, N=N, D=D, F=1.618, Pc=0.4, Pm=0.2,
                      w_start=0.8, w_end=0.3, K=10, dem_mode='vector', adaptive=False)
    sp_fs.regroup_interval = regroup
    sp_fs.stagnation_threshold = stagnation
    sp_fs.reinit_mode = reinit_mode
    if reinit_scale is not None:
        sp_fs.reinit_scale = reinit_scale

    t2 = time.perf_counter()
    hist_fs = sp_fs.run()
    t3 = time.perf_counter()
    fs_best = float(sp_fs.gbest_value)

    results.append({
        'fid': fid,
        'baseline_best': base_best,
        'fs_best': fs_best,
        'baseline_time': t1 - t0,
        'fs_time': t3 - t2,
        'regroup': regroup,
        'stagnation': stagnation,
        'reinit_mode': reinit_mode,
        'reinit_scale': reinit_scale
    })

# 打印对比
print('\nFunction-specific vs baseline results:')
for r in results:
    fid = r['fid']
    print(f"f{fid}: baseline_best={r['baseline_best']:.4e}, fs_best={r['fs_best']:.4e}, diff={r['baseline_best']-r['fs_best']:.4e}, baseline_time={r['baseline_time']:.3f}s, fs_time={r['fs_time']:.3f}s, params=(regroup={r['regroup']}, stag={r['stagnation']}, reinit={r['reinit_mode']},{r['reinit_scale']})")
