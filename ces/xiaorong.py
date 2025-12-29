import numpy as np
from cec2017.functions import all_functions

# 常量定义
INF = float(1e20 + 7)
HIGH = 100
LOW = -100


class SGA_PSO:
    """
    SubGroup Adaptive Particle Swarm Optimization (SGA-PSO)
    基于子群自适应机制的粒子群优化算法
    """

    def __init__(self, obj_func, Max_FEs, N=50, D=10, F=1.0,
                 Pc=0.1, Pm=0.1, w_start=0.9, w_end=0.4,
                 K=5, adaptive=False, use_obl=True, use_subgroup=True,
                 use_dem=True, dem_mode='vector'):
        """
        初始化SGA-PSO算法

        参数:
        obj_func: 目标函数
        Max_FEs: 最大函数评估次数
        N: 种群大小
        D: 问题维度
        F: 差分演化尺度因子
        Pc: 差分演化交叉概率
        Pm: 差分演化变异概率
        w_start: 惯性权重起始值
        w_end: 惯性权重结束值
        K: 子群数量
        adaptive: 是否启用自适应参数调整
        use_obl: 是否使用反向学习
        use_subgroup: 是否使用子群划分
        use_dem: 是否使用差分演化变异
        dem_mode: 差分演化模式 ('vector' 或 'loop')
        """
        self.obj_func = obj_func
        self.Max_FEs = Max_FEs
        self.N = N
        self.D = D
        self.F = F
        self.Pc = Pc
        self.Pm = Pm
        self.w_start = w_start
        self.w_end = w_end
        self.K = min(K, N)
        self.adaptive = adaptive
        self.use_obl = use_obl
        self.use_subgroup = use_subgroup
        self.use_dem = use_dem
        self.dem_mode = dem_mode

        # 算法状态变量初始化
        self.gbest_position = None
        self.gbest_value = INF
        self.pbest_positions = None
        self.pbest_value = np.full(N, INF)

        # 子群相关初始化
        if self.use_subgroup:
            self.subgroups = []
            self.subgroup_best_positions = []
            self.subgroup_best_values = []
        else:
            self.K = 1  # 不使用子群时，子群数设为1

        # 速度限制和边界处理
        self.v_max = 0.2 * (HIGH - LOW)
        self.stagnation_counters = np.zeros(self.N, dtype=int)
        self.stagnation_threshold = max(20, int(0.5 * self.N))
        self.regroup_interval = 100 if self.use_subgroup else 0
        self._iter_since_regroup = 0

        # 自适应参数设置
        if self.adaptive:
            self._setup_adaptive_parameters()

    def _setup_adaptive_parameters(self):
        """设置自适应参数相关配置"""
        self.adapt_regroup_min = 50
        self.adapt_regroup_max = 300
        self.adapt_stag_min = 10
        self.adapt_stag_max = max(50, int(0.8 * self.N))
        self.adapt_perturb_min = 0.01
        self.adapt_perturb_max = 0.05

        # EMA平滑参数
        self.adapt_conv_ema = None
        self.ema_alpha = 0.2
        self.adapt_activation_threshold = 0.9
        self.adapt_activation_count_required = 5
        self._adapt_activation_count = 0
        self._adapt_cooldown = 50
        self._adapt_cooldown_left = 0

        # 激进模式参数
        self.adapt_aggressive_regroup = max(10, int(self.adapt_regroup_min / 2))
        self.adapt_aggressive_stag = max(5, int(self.adapt_stag_min / 2))

    def evaluate(self, positions):
        """
        评估粒子位置的目标函数值
        支持批量评估以提高效率
        """
        positions = np.asarray(positions)
        if positions.ndim == 1:
            positions = positions.reshape(1, -1)

        try:
            # 尝试批量评估
            values = self.obj_func(positions)
        except Exception:
            # 如果不支持批量评估，则逐个评估
            values = []
            for pos in positions:
                values.append(self.obj_func(pos.reshape(1, -1)))
            values = np.array(values)

        return values.astype(float).flatten()

    def handle_boundary(self, positions):
        """镜像反射边界处理"""
        positions = np.asarray(positions)
        is_1d = positions.ndim == 1
        if is_1d:
            positions = positions.reshape(1, -1)

        new_positions = positions.copy()
        low_mask = positions < LOW
        high_mask = positions > HIGH

        new_positions[low_mask] = 2 * LOW - positions[low_mask]
        new_positions[high_mask] = 2 * HIGH - positions[high_mask]
        boundary_mask = low_mask | high_mask

        if is_1d:
            return new_positions[0], boundary_mask[0]
        return new_positions, boundary_mask

    def handle_velocity(self, velocities, boundary_mask):
        """边界碰撞后的速度处理"""
        new_velocities = velocities.copy()
        new_velocities[boundary_mask] = -0.5 * velocities[boundary_mask]
        new_velocities = np.clip(new_velocities, -self.v_max, self.v_max)
        return new_velocities

    def initialize_subgroups(self, positions):
        """初始化子群结构"""
        if not self.use_subgroup:
            return

        actual_K = min(self.K, self.N)
        subgroup_size = self.N // actual_K
        remainder = self.N % actual_K

        self.subgroups = []
        self.subgroup_best_positions = []
        self.subgroup_best_values = []

        current_idx = 0
        for i in range(actual_K):
            size = subgroup_size + (1 if i < remainder else 0)
            indices = list(range(current_idx, current_idx + size))
            current_idx += size

            subgroup = {
                'indices': indices,
                'best_position': positions[indices[0]].copy(),
                'best_value': INF,
                'topology': 'ring'
            }
            self.subgroups.append(subgroup)
            self.subgroup_best_positions.append(subgroup['best_position'])
            self.subgroup_best_values.append(INF)

        self._iter_since_regroup = 0

    def regroup_subgroups(self, positions):
        """重新分组以增加多样性"""
        if not self.use_subgroup:
            return

        perm = np.random.permutation(self.N)
        actual_K = min(self.K, self.N)
        subgroup_size = self.N // actual_K
        remainder = self.N % actual_K

        self.subgroups = []
        self.subgroup_best_positions = []
        self.subgroup_best_values = []

        current = 0
        for i in range(actual_K):
            size = subgroup_size + (1 if i < remainder else 0)
            indices = perm[current:current + size].tolist()
            current += size

            subgroup = {
                'indices': indices,
                'best_position': positions[indices[0]].copy(),
                'best_value': INF,
                'topology': 'ring'
            }
            self.subgroups.append(subgroup)
            self.subgroup_best_positions.append(subgroup['best_position'])
            self.subgroup_best_values.append(INF)

    def update_subgroup_best(self, positions, obj_values):
        """更新子群最优解"""
        if not self.use_subgroup:
            return

        for i, subgroup in enumerate(self.subgroups):
            indices = subgroup['indices']
            if not indices:
                continue

            subgroup_values = obj_values[indices]
            min_idx = np.argmin(subgroup_values)
            global_idx = indices[min_idx]

            current_val = obj_values[global_idx]
            current_pos = positions[global_idx]

            if current_val < subgroup['best_value']:
                subgroup['best_position'] = current_pos.copy()
                subgroup['best_value'] = current_val
                self.subgroup_best_positions[i] = current_pos.copy()
                self.subgroup_best_values[i] = current_val

    def get_social_influence(self):
        """获取社会影响向量（子群最优或全局最优）"""
        if not self.use_subgroup or not self.subgroups:
            return np.tile(self.gbest_position, (self.N, 1))

        influences = np.zeros((self.N, self.D))
        for subgroup in self.subgroups:
            bp = subgroup.get('best_position')
            bv = subgroup.get('best_value', INF)
            if bp is not None and bv < INF:
                indices = subgroup['indices']
                influences[indices] = bp
            else:
                indices = subgroup['indices']
                influences[indices] = self.gbest_position

        return influences

    def OBL(self, positions):
        """反向学习策略"""
        if not self.use_obl:
            return np.array([])

        da = np.min(positions, axis=0)
        db = np.max(positions, axis=0)
        k = np.random.uniform(0.7, 1.1, size=(self.N, self.D))
        target = np.asarray(self.pbest_positions)
        base = (da + db).reshape(1, -1)
        opposite_pop = k * base - target

        # 边界处理
        opposite_pop, _ = self.handle_boundary(opposite_pop)
        return opposite_pop

    def population_selection(self, current_pop, current_obj, opposite_pop):
        """种群选择机制"""
        if not self.use_obl or len(opposite_pop) == 0:
            return current_pop, current_obj

        opposite_obj = self.evaluate(opposite_pop)
        combined_pop = np.vstack([current_pop, opposite_pop])
        combined_obj = np.hstack([current_obj, opposite_obj])

        sorted_indices = np.argsort(combined_obj)
        selected_indices = sorted_indices[:self.N]

        return combined_pop[selected_indices], combined_obj[selected_indices]

    def DEM(self):
        """差分演化变异"""
        if not self.use_dem:
            return

        r1, r2, r3, r4 = np.random.choice(self.N, size=4, replace=False)
        j_rand = np.random.randint(0, self.D)

        if self.dem_mode == 'loop':
            # 逐维循环实现
            mutation_vector = self.gbest_position.copy()
            for j in range(self.D):
                if np.random.uniform() <= self.Pc or j == j_rand:
                    diff = self.F * (self.pbest_positions[r1, j] - self.pbest_positions[r2, j] +
                                     self.pbest_positions[r3, j] - self.pbest_positions[r4, j])
                    mutation_vector[j] = self.gbest_position[j] + diff
        else:
            # 向量化实现
            diff = self.F * (self.pbest_positions[r1] - self.pbest_positions[r2] +
                             self.pbest_positions[r3] - self.pbest_positions[r4])
            mask_dim = np.random.uniform(size=self.D) <= self.Pc
            mask_dim[j_rand] = True
            mutation_vector = np.where(mask_dim, self.gbest_position + diff, self.gbest_position)

        mutation_vector, _ = self.handle_boundary(mutation_vector)
        mutation_obj = float(self.evaluate([mutation_vector])[0])

        if mutation_obj < self.gbest_value:
            self.gbest_position = mutation_vector.copy()
            self.gbest_value = mutation_obj

    def adaptive_weight(self, iteration, max_iter, obj_values):
        """自适应惯性权重调整"""
        t_ratio = iteration / max_iter if max_iter > 0 else 0
        std = np.std(obj_values)
        convergence = 1 - (std / (np.max(obj_values) - np.min(obj_values) + 1e-6))
        w = self.w_end + (self.w_start - self.w_end) / (1 + np.exp(11 * (t_ratio - 0.6 * convergence)))
        return np.clip(w, self.w_end, self.w_start)

    def adaptive_learning_factors(self, t_ratio, convergence):
        """自适应学习因子调整"""
        c1 = 2.0 - 1.5 * t_ratio * convergence
        c2 = 0.5 + 1.5 * t_ratio * (2 - convergence)
        return np.clip(c1, 1.0, 2.0), np.clip(c2, 1.0, 2.0)

    def adaptive_jr(self, t_ratio, convergence):
        """自适应反向学习概率调整"""
        if not self.use_obl:
            return 0.0
        jr = 0.05 + np.exp(-8 * t_ratio) * (3 - convergence)
        return np.clip(jr, 0.05, 0.4)

    def calculate_convergence(self, obj_values):
        """计算种群收敛度"""
        std = np.std(obj_values)
        max_range = np.max(obj_values) - np.min(obj_values)
        return 1 - (std / max_range) if max_range != 0 else 1.0

    def update_best(self, positions, obj_values):
        """更新个体最优和全局最优"""
        obj_values = np.asarray(obj_values)
        mask = obj_values < self.pbest_value

        if np.any(mask):
            self.pbest_positions[mask] = positions[mask].copy()
            self.pbest_value[mask] = obj_values[mask]
            self.stagnation_counters[mask] = 0

        min_idx = np.argmin(self.pbest_value)
        min_val = float(self.pbest_value[min_idx])
        if min_val < self.gbest_value:
            self.gbest_value = min_val
            self.gbest_position = self.pbest_positions[min_idx].copy()

        return mask

    def _adaptive_parameter_adjustment(self, convergence, iteration):
        """自适应参数调整机制"""
        if not self.adaptive:
            return

        conv = float(np.clip(convergence, 0.0, 1.0))
        if self.adapt_conv_ema is None:
            self.adapt_conv_ema = conv
        else:
            self.adapt_conv_ema = (self.ema_alpha * conv +
                                   (1 - self.ema_alpha) * self.adapt_conv_ema)

        if self._adapt_cooldown_left > 0:
            self._adapt_cooldown_left -= 1
            self._adapt_activation_count = 0
        else:
            if self.adapt_conv_ema >= self.adapt_activation_threshold:
                self._adapt_activation_count += 1
            else:
                self._adapt_activation_count = max(0, self._adapt_activation_count - 1)

        trigger = (self._adapt_activation_count >= self.adapt_activation_count_required and
                   self._adapt_cooldown_left == 0)

        if trigger:
            self.regroup_interval = self.adapt_aggressive_regroup
            self.stagnation_threshold = self.adapt_aggressive_stag
            self._adapt_cooldown_left = self._adapt_cooldown
            self._adapt_activation_count = 0
        else:
            regroup_target = (self.adapt_regroup_max -
                              conv * (self.adapt_regroup_max - self.adapt_regroup_min))
            stag_target = (self.adapt_stag_max -
                           conv * (self.adapt_stag_max - self.adapt_stag_min))

            self.regroup_interval = int(0.9 * self.regroup_interval +
                                        0.1 * max(self.adapt_regroup_min,
                                                  min(self.adapt_regroup_max, regroup_target)))
            self.stagnation_threshold = int(0.9 * self.stagnation_threshold +
                                            0.1 * max(self.adapt_stag_min,
                                                      min(self.adapt_stag_max, stag_target)))

    def run(self):
        """执行SGA-PSO算法主循环"""
        # 1. 初始化
        positions = LOW + np.random.uniform(size=(self.N, self.D)) * (HIGH - LOW)
        velocities = np.zeros((self.N, self.D))
        self.pbest_positions = positions.copy()
        obj_values = self.evaluate(positions)

        best_idx = np.argmin(obj_values)
        self.gbest_position = positions[best_idx].copy()
        self.gbest_value = float(obj_values[best_idx])

        # 2. 子群初始化
        if self.use_subgroup:
            self.initialize_subgroups(positions)
            self.update_subgroup_best(positions, obj_values)

        # 3. 算法状态初始化
        iteration = 0
        FEs = self.N
        history = [self.gbest_value]
        max_iter = max(1, int(self.Max_FEs / self.N))

        # 4. 主优化循环
        while FEs < self.Max_FEs:
            iteration += 1
            t_ratio = iteration / max_iter if max_iter > 0 else 0
            convergence = self.calculate_convergence(obj_values)

            # 自适应参数调整
            if self.adaptive:
                self._adaptive_parameter_adjustment(convergence, iteration)

            # 动态参数计算
            w = self.adaptive_weight(iteration, max_iter, obj_values)
            c1, c2 = self.adaptive_learning_factors(t_ratio, convergence)
            jr = self.adaptive_jr(t_ratio, convergence)

            # 策略选择与执行
            if self.use_obl and np.random.uniform() < jr:
                # 反向学习策略
                opposite_pop = self.OBL(positions)
                positions, obj_values = self.population_selection(positions, obj_values, opposite_pop)
                FEs += self.N
            else:
                # 标准PSO更新
                r1 = np.random.uniform(size=(self.N, self.D))
                r2 = np.random.uniform(size=(self.N, self.D))

                social_influences = self.get_social_influence()
                cognitive = c1 * r1 * (self.pbest_positions - positions)
                social = c2 * r2 * (social_influences - positions)
                inertia = w * velocities

                velocities = inertia + cognitive + social
                velocities = np.clip(velocities, -self.v_max, self.v_max)
                positions += velocities

                positions, boundary_mask = self.handle_boundary(positions)
                velocities = self.handle_velocity(velocities, boundary_mask)
                obj_values = self.evaluate(positions)
                FEs += self.N

            # 更新最优解
            self.update_best(positions, obj_values)
            if self.use_subgroup:
                self.update_subgroup_best(positions, obj_values)

            # 停滞处理
            self.stagnation_counters += 1
            stagnant_idx = np.where(self.stagnation_counters > self.stagnation_threshold)[0]

            if len(stagnant_idx) > 0:
                # 重初始化停滞粒子
                new_pos = LOW + np.random.uniform(size=(len(stagnant_idx), self.D)) * (HIGH - LOW)
                new_vel = np.random.normal(scale=0.01 * (HIGH - LOW), size=(len(stagnant_idx), self.D))

                new_pos, _ = self.handle_boundary(new_pos)
                positions[stagnant_idx] = new_pos
                velocities[stagnant_idx] = new_vel
                new_vals = self.evaluate(new_pos)
                obj_values[stagnant_idx] = new_vals

                better_mask = new_vals < self.pbest_value[stagnant_idx]
                if np.any(better_mask):
                    better_idx = stagnant_idx[better_mask]
                    self.pbest_positions[better_idx] = positions[better_idx].copy()
                    self.pbest_value[better_idx] = obj_values[better_idx]

                self.stagnation_counters[stagnant_idx] = 0

            # 周期性重新分组
            if self.use_subgroup and self.regroup_interval > 0:
                self._iter_since_regroup += 1
                if self._iter_since_regroup >= self.regroup_interval:
                    self.regroup_subgroups(positions)
                    self._iter_since_regroup = 0

            # 差分演化变异
            if self.use_dem and FEs < self.Max_FEs and np.random.uniform() < self.Pm:
                self.DEM()
                FEs += 1

            # 记录历史
            history.append(float(self.gbest_value))

            # 进度输出
            if iteration % 500 == 0:
                print(f"Iter: {iteration}, FEs: {FEs}, Best: {self.gbest_value:.4e}, "
                      f"w: {w:.2f}, c1: {c1:.2f}, c2: {c2:.2f}, JR: {jr:.2f}")

        return history


# 消融实验实现
class AblationStudy:
    """消融实验管理类"""

    def __init__(self):
        self.variants = {
            'SGA-PSO': {'use_obl': True, 'use_subgroup': True, 'use_dem': True, 'adaptive': True},
            'SGA-PSO-NS': {'use_obl': True, 'use_subgroup': False, 'use_dem': True, 'adaptive': True},
            'SGA-PSO-OBL': {'use_obl': False, 'use_subgroup': True, 'use_dem': True, 'adaptive': True},
            'SGA-PSO-DEM': {'use_obl': True, 'use_subgroup': True, 'use_dem': False, 'adaptive': True},
            'SGA-PSO-Adapt': {'use_obl': True, 'use_subgroup': True, 'use_dem': True, 'adaptive': False}
        }

    def run_study(self, test_functions, dimensions=10, runs=10):
        """运行消融实验"""
        results = {}

        for func_id in test_functions:
            cec_func = all_functions[func_id - 1]
            theoretical_optimum = 100 * func_id

            print(f"\n测试函数 f{func_id}")
            print("=" * 60)

            func_results = {}
            for variant_name, params in self.variants.items():
                print(f"运行 {variant_name}...")

                errors = []
                for run in range(runs):
                    algorithm = SGA_PSO(
                        obj_func=cec_func,
                        Max_FEs=10000 * dimensions,
                        N=30,
                        D=dimensions,
                        **params
                    )

                    history = algorithm.run()
                    best_error = algorithm.gbest_value - theoretical_optimum
                    errors.append(best_error)

                func_results[variant_name] = {
                    'mean_error': np.mean(errors),
                    'std_error': np.std(errors),
                    'min_error': np.min(errors),
                    'max_error': np.max(errors)
                }

                print(f"{variant_name}: 平均误差 = {np.mean(errors):.4e}")

            results[f'f{func_id}'] = func_results

        return results

    def print_results(self, results):
        """打印消融实验结果"""
        print("\n" + "=" * 80)
        print("消融实验结果汇总")
        print("=" * 80)

        # 表头
        header = "函数".ljust(8) + "".join([f"{name:^15}" for name in self.variants.keys()])
        print(header)
        print("-" * len(header))

        # 数据行
        for func_name, func_results in results.items():
            row = f"{func_name:8}"
            for variant_name in self.variants.keys():
                mean_err = func_results[variant_name]['mean_error']
                row += f"{mean_err:>15.2e}"
            print(row)

        print("=" * 80)


# 主程序
if __name__ == "__main__":
    # 测试配置
    TEST_FUNCTIONS = [2, 3, 9, 17, 24]  # 选择有代表性的测试函数
    DIMENSIONS = 10
    RUNS = 5  # 每次运行次数（实际应用可增加）

    print("SGA-PSO算法消融实验")
    print("=" * 50)

    # 运行消融实验
    study = AblationStudy()
    results = study.run_study(TEST_FUNCTIONS, DIMENSIONS, RUNS)

    # 输出结果
    study.print_results(results)

    # 单独运行完整SGA-PSO算法示例
    print("\n完整SGA-PSO算法演示:")
    print("-" * 30)

    demo_func = all_functions[0]  # f1函数
    algorithm = SGA_PSO(
        obj_func=demo_func,
        Max_FEs=10000 * DIMENSIONS,
        N=30,
        D=DIMENSIONS,
        use_obl=True,
        use_subgroup=True,
        use_dem=True,
        adaptive=True
    )

    history = algorithm.run()
    print(f"最终结果: {algorithm.gbest_value:.6e}")
    print(f"理论最优: {100:.1f}")
    print(f"误差: {algorithm.gbest_value - 100:.6e}")