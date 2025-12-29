import time
import numpy as np
from cec2017.functions import all_functions
from super_pso import Super_PSO

FUNCTION_IDS = [1, 12, 13, 18, 30]


def run_on_functions(disable_regroup=False, disable_stagnation=False):
    results = []
    for fid in FUNCTION_IDS:
        np.random.seed(0)
        cec_func = all_functions[fid - 1]
        sp = Super_PSO(obj_func=cec_func, Max_FEs=20000, N=30, D=10, F=1.618, Pc=0.4, Pm=0.2, w_start=0.8, w_end=0.3, K=10, dem_mode='vector')
        if disable_regroup:
            sp.regroup_interval = 0
        if disable_stagnation:
            sp.stagnation_threshold = 10**9
        t0 = time.perf_counter()
        hist = sp.run()
        t1 = time.perf_counter()
        theoretical_optimum = 100 * fid
        results.append({
            'fid': fid,
            'time_s': t1 - t0,
            'best': float(sp.gbest_value),
            'error': float(sp.gbest_value) - theoretical_optimum,
            'history_len': len(hist)
        })
    return results


if __name__ == '__main__':
    print('Baseline (with regroup + stagnation)')
    base = run_on_functions(disable_regroup=False, disable_stagnation=False)
    for r in base:
        print(r)

    print('\nAblation (disable regroup + stagnation)')
    ab = run_on_functions(disable_regroup=True, disable_stagnation=True)
    for r in ab:
        print(r)

    print('\nCompare (error difference: baseline - ablation)')
    for b, a in zip(base, ab):
        print(f"f{b['fid']}: baseline_err={b['error']:.4e}, ablation_err={a['error']:.4e}, diff={b['error']-a['error']:.4e}")
    
    print('\nAblation: disable regroup only')
    ab_reg = run_on_functions(disable_regroup=True, disable_stagnation=False)
    for r in ab_reg:
        print(r)

    print('\nAblation: disable stagnation only')
    ab_stag = run_on_functions(disable_regroup=False, disable_stagnation=True)
    for r in ab_stag:
        print(r)
    
    # 额外对比：使用 loop DEM
    print('\nRun with loop-based DEM (dem_mode=loop)')
    results_loop = []
    for fid in FUNCTION_IDS:
        np.random.seed(0)
        cec_func = all_functions[fid - 1]
        sp = Super_PSO(obj_func=cec_func, Max_FEs=20000, N=30, D=10, F=1.618, Pc=0.4, Pm=0.2, w_start=0.8, w_end=0.3, K=10, dem_mode='loop')
        t0 = time.perf_counter()
        hist = sp.run()
        t1 = time.perf_counter()
        theoretical_optimum = 100 * fid
        results_loop.append({
            'fid': fid,
            'time_s': t1 - t0,
            'best': float(sp.gbest_value),
            'error': float(sp.gbest_value) - theoretical_optimum,
            'history_len': len(hist)
        })
    for r in results_loop:
        print(r)

    print('\nCompare vector vs loop DEM (error diff = vector_error - loop_error)')
    for v, l in zip(base, results_loop):
        print(f"f{v['fid']}: vec_err={v['error']:.4e}, loop_err={l['error']:.4e}, diff={v['error']-l['error']:.4e}")
