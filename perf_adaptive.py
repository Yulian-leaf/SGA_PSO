import time
import numpy as np
from cec2017.functions import all_functions
from super_pso import Super_PSO

FUNCTION_IDS = [1, 12, 13, 18, 30]

def run_compare(adaptive=False):
    results = []
    for fid in FUNCTION_IDS:
        np.random.seed(0)
        cec_func = all_functions[fid - 1]
        sp = Super_PSO(obj_func=cec_func, Max_FEs=10000, N=30, D=10, F=1.618, Pc=0.4, Pm=0.2,
                       w_start=0.8, w_end=0.3, K=10, dem_mode='vector', adaptive=adaptive)
        t0 = time.perf_counter()
        hist = sp.run()
        t1 = time.perf_counter()
        theoretical = 100 * fid
        results.append({'fid': fid, 'time_s': t1 - t0, 'best': float(sp.gbest_value), 'error': float(sp.gbest_value) - theoretical})
    return results

if __name__ == '__main__':
    print('Running baseline (adaptive=False)')
    base = run_compare(adaptive=False)
    for r in base:
        print(r)
    print('\nRunning adaptive (adaptive=True)')
    adap = run_compare(adaptive=True)
    for r in adap:
        print(r)

    print('\nSummary (baseline_error -> adaptive_error -> diff)')
    for b, a in zip(base, adap):
        print(f"f{b['fid']}: {b['error']:.4e} -> {a['error']:.4e}, diff={b['error']-a['error']:.4e}")
