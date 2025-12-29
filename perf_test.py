import time
import numpy as np
from cec2017.functions import all_functions
from super_pso import Super_PSO


def run_one(name, disable_regroup=False, disable_stagnation=False):
    np.random.seed(0)
    cec_func = all_functions[0]
    sp = Super_PSO(obj_func=cec_func, Max_FEs=2000, N=30, D=10, F=1.618, Pc=0.4, Pm=0.2, w_start=0.8, w_end=0.3, K=10)
    if disable_regroup:
        sp.regroup_interval = 0
    if disable_stagnation:
        sp.stagnation_threshold = 10**9
    t0 = time.perf_counter()
    hist = sp.run()
    t1 = time.perf_counter()
    return {
        'name': name,
        'time_s': t1 - t0,
        'best': float(sp.gbest_value),
        'history_len': len(hist)
    }


if __name__ == '__main__':
    print('Running baseline (with regroup + stagnation)')
    res1 = run_one('baseline')
    print(res1)

    print('\nRunning ablation: disable regroup and stagnation')
    res2 = run_one('ablation', disable_regroup=True, disable_stagnation=True)
    print(res2)

    print('\nSummary:')
    print('Baseline time(s):', res1['time_s'], 'best:', res1['best'])
    print('Ablation time(s):', res2['time_s'], 'best:', res2['best'])
