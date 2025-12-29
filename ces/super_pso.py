import numpy as np
from cec2017.functions import all_functions

INF = float(1e20 + 7)
HIGH = 100
LOW = -100


class Super_PSO:
    def __init__(self, obj_func, Max_FEs, N=50, D=10, F=1.0,
                 Pc=0.1, Pm=0.1,  # 差分演化变异、交叉概率
                 w_start=0.9, w_end=0.4,  # 非线性惯性权重参数、调节参数
                 K=5,  # 分组数量（局部版PSO）
                 dem_mode='vector',  # DEM 模式：'vector' 或 'loop'
                 adaptive=False  # 是否启用自适应参数调整
                 ):
        self.obj_func = obj_func  # 目标函数
        self.Max_FEs = Max_FEs  # 最大评估次数，默认1e6
        self.N = N  # 种群大小（粒子个数）
        self.D = D  # 问题维度
        # self.c1 = c1  # 认知因子
        # self.c2 = c2  # 社会因子
        # self.JR = JR  # 精英反向学习策略应用概率
        self.F = F  # DEM尺度系数
        self.Pc = Pc  # DEM交叉概率
        self.Pm = Pm  # 执行DEM的概率
        self.w_start = w_start
        self.w_end = w_end
        self.K = min(K, N)  # 确保分组数不超过粒子数
        self.dem_mode = dem_mode
        # 自适应参数控制器开关与参数范围
        self.adaptive = adaptive
        # 自适应参数范围：regroup_interval/stagnation_threshold/reinit_scale
        self.adapt_regroup_min = 50
        self.adapt_regroup_max = 300
        self.adapt_stag_min = 10
        self.adapt_stag_max = max(50, int(0.8 * self.N))
        self.adapt_perturb_min = 0.01
        self.adapt_perturb_max = 0.05
        # EMA 平滑与触发/冷却机制（用于防止自适应过于频繁）
        self.adapt_conv_ema = None
        self.ema_alpha = 0.2
        self.adapt_activation_threshold = 0.9
        self.adapt_activation_count_required = 5
        self._adapt_activation_count = 0
        self._adapt_cooldown = 50
        self._adapt_cooldown_left = 0
        # 激进模式下的最小值
        self.adapt_aggressive_regroup = max(10, int(self.adapt_regroup_min / 2))
        self.adapt_aggressive_stag = max(5, int(self.adapt_stag_min / 2))

        # 初始化全局最优和个体最优
        self.gbest_position = None
        self.gbest_value = INF
        self.pbest_positions = None
        self.pbest_value = np.full(N, INF)

        # 初始化子种群和子群内最优
        self.subgroups = []
        self.subgroup_best_positions = []  # 存储每个子群的最优位置
        self.subgroup_best_values = []  # 存储每个子群的最优值

        # 速度限制和动态边界
        self.v_max = 0.2 * (HIGH - LOW)
        self.dynamic_boundaries = None
        # 粒子滞留计数（用于避免早熟收敛）
        self.stagnation_counters = np.zeros(self.N, dtype=int)
        self.stagnation_threshold = max(20, int(0.5 * self.N))
        # 重新分组间隔（迭代次数），>0 表示启用动态分组
        self.regroup_interval = 100
        self._iter_since_regroup = 0
        # 重采样/重初始化策略：'uniform'（原始）或 'perturb'（在 pbest 周围添加噪声）
        self.reinit_mode = 'uniform'
        self.reinit_scale = 0.05  # 相对于搜索范围 (HIGH-LOW)

    def evaluate(self, positions):
        """
        :param positions: 子位置数组，可以是1D或2D
        :return: 目标函数值数组
        """
        # 尝试批量调用目标函数以获取更好性能；若目标函数不支持批量输入则回退到逐个调用
        positions = np.asarray(positions)
        if positions.ndim == 1:
            try:
                vals = self.obj_func(positions.reshape(1, -1))
            except Exception:
                vals = [self.obj_func(positions.reshape(1, -1))]
        else:
            try:
                vals = self.obj_func(positions)
            except Exception:
                vals = []
                for pos in positions:
                    vals.append(self.obj_func(pos.reshape(1, -1)))

        vals = np.asarray(vals)
        if vals.ndim > 1:
            vals = vals.reshape(vals.shape[0], -1)[:, 0]
        return vals.astype(float)

    def update_best(self, positions, obj_values):
        """
        更新个体最优和全局最优位置
        :param positions: 当前粒子群位置数组
        :param obj_values: 记录的所有粒子函数值数组
        :return: None
        """
        # 向量化更新个体最优(pbest)并更新全局最优(gbest)
        obj_values = np.asarray(obj_values).astype(float)
        # mask 为哪些粒子当前值优于其历史pbest
        mask = obj_values < self.pbest_value
        if np.any(mask):
            self.pbest_positions[mask] = positions[mask].copy()
            self.pbest_value[mask] = obj_values[mask]
            # 重置这些粒子的滞留计数
            try:
                self.stagnation_counters[mask] = 0
            except Exception:
                pass

        # 更新全局最优为当前 pbest 中的最小值
        min_idx = int(np.argmin(self.pbest_value))
        min_val = float(self.pbest_value[min_idx])
        if min_val < self.gbest_value:
            self.gbest_value = min_val
            self.gbest_position = self.pbest_positions[min_idx].copy()

        # 返回哪个粒子改进了其pbest（布尔掩码）以供外部逻辑使用
        return mask

    def handle_boundary(self, positions):
        """
        边界处理：超出边界时对称反射
        :param positions: 可以是1D或2D数组
        :return: new_positions: 边界处理后的位置; boundary_mask: 边界越界标记矩阵（用于寻找对应位置粒子来进行速度反向处理）
        """
        # 使用向量化镜像反射处理超出边界的位置，支持1D或2D输入
        arr = np.asarray(positions)
        is_1d = False
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
            is_1d = True

        new_positions = arr.copy()
        low_mask = arr < LOW
        high_mask = arr > HIGH

        # 反射处理：<LOW -> 2*LOW - val; >HIGH -> 2*HIGH - val
        new_positions[low_mask] = 2 * LOW - arr[low_mask]
        new_positions[high_mask] = 2 * HIGH - arr[high_mask]

        boundary_mask = low_mask | high_mask

        if is_1d:
            return new_positions[0], boundary_mask[0]
        return new_positions, boundary_mask

    def handle_velocity(self, velocities, boundary_mask):
        """
        速度处理：对超出边界的维度速度反向并缩放
        :param velocities: 粒子速度数组
        :param boundary_mask: 边界越界标记矩阵
        :return: new_velocities: 处理后新的速度数组
        """
        new_velocities = velocities.copy()

        # 对超出边界的维度，速度反向并缩放为0.5倍
        new_velocities[boundary_mask] = -0.5 * velocities[boundary_mask]

        new_velocities = np.clip(new_velocities, -self.v_max, self.v_max)
        return new_velocities

    def initialize_subgroups(self, positions):
        """基于环形拓扑的固定分组，维护子群最优解"""
        actual_K = min(self.K, self.N)
        subgroup_size = self.N // actual_K
        remainder = self.N % actual_K

        # 清理旧子群
        self.subgroups = []
        self.subgroup_best_positions = []
        self.subgroup_best_values = []

        current_idx = 0
        for i in range(actual_K):
            # 均衡分配粒子
            size = subgroup_size + (1 if i < remainder else 0)
            subgroup_indices = list(range(current_idx, current_idx + size))
            current_idx += size

            initial_best_pos = positions[subgroup_indices[0]].copy()  # 初始化子群最优为组内第一个粒子
            initial_best_val = INF

            subgroup = {
                'indices': subgroup_indices,
                'best_position': initial_best_pos,
                'best_value': initial_best_val,
                'topology': 'ring'
            }
            self.subgroups.append(subgroup)
            self.subgroup_best_positions.append(initial_best_pos)
            self.subgroup_best_values.append(initial_best_val)

        self._iter_since_regroup = 0

    def regroup_subgroups(self, positions):
        """按随机顺序重新分组以增加群体多样性"""
        perm = np.random.permutation(self.N)
        actual_K = min(self.K, self.N)
        subgroup_size = self.N // actual_K
        remainder = self.N % actual_K

        # 清理旧子群
        self.subgroups = []
        self.subgroup_best_positions = []
        self.subgroup_best_values = []

        current = 0
        for i in range(actual_K):
            size = subgroup_size + (1 if i < remainder else 0)
            indices = perm[current: current + size].tolist()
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
        """更新各子群的最优解：在每个子群内寻找最优粒子"""
        for i, subgroup in enumerate(self.subgroups):
            subgroup_indices = subgroup['indices']

            if len(subgroup_indices) == 0:
                continue

            # 找到子群内最优粒子
            subgroup_values = obj_values[subgroup_indices]
            min_idx_in_subgroup = np.argmin(subgroup_values)
            global_idx = subgroup_indices[min_idx_in_subgroup]

            current_value = obj_values[global_idx]
            current_position = positions[global_idx]

            # 更新子群最优
            if current_value < subgroup['best_value']:
                subgroup['best_position'] = current_position.copy()
                subgroup['best_value'] = current_value
                self.subgroup_best_positions[i] = current_position.copy()
                self.subgroup_best_values[i] = current_value

    def get_subgroup_influence(self, particle_idx):
        """返回粒子所在子群的最优位置，用于局部PSO更新"""
        for subgroup in self.subgroups:
            if particle_idx in subgroup['indices']:
                # 确保子群最优解有效
                if (subgroup['best_position'] is not None and
                        subgroup['best_value'] < INF):
                    return subgroup['best_position']
                else:
                    return self.gbest_position
        return self.gbest_position

    def population_selection(self, current_pop, current_obj, opposite_pop):
        """
        群体选择机制：从当前粒子群和反向粒子群中选择优秀个体
        :param current_pop: 当前粒子群位置
        :param current_obj: 当前粒子群目标函数值
        :param opposite_pop: 反向学习生成的粒子群
        :returns: selected_pop: 选择后的粒子群位置；selected_obj: 选择后的目标函数值
        """
        opposite_obj = self.evaluate(opposite_pop)

        combined_pop = np.vstack([current_pop, opposite_pop])
        combined_obj = np.hstack([current_obj, opposite_obj])

        sorted_indices = np.argsort(combined_obj)
        selected_indices = sorted_indices[:self.N]

        return combined_pop[selected_indices], combined_obj[selected_indices]

    def OBL(self, positions):
        """
        反向学习策略，根据粒子停滞情况选择不同的学习
        :param positions: 当前粒子位置数组
        :return: opposite_population: 反向学习生成的新粒子群
        """
        # 向量化反向学习：对所有粒子和维度一次计算，减少 Python 层循环
        da = np.min(positions, axis=0)
        db = np.max(positions, axis=0)

        # k 为每个粒子每个维度的随机系数
        k = np.random.uniform(0.7, 1.1, size=(self.N, self.D))
        target = np.asarray(self.pbest_positions)
        base = (da + db).reshape(1, -1)
        opposite_population = k * base - target

        # 镜像反射处理
        low_mask = opposite_population < LOW
        high_mask = opposite_population > HIGH
        opposite_population[low_mask] = 2 * LOW - opposite_population[low_mask]
        opposite_population[high_mask] = 2 * HIGH - opposite_population[high_mask]

        return opposite_population

    def DEM(self):
        """差分演化变异策略：按概率Pm执行变异，按概率Pc对gbest各维度添加差分变异扰动"""
        # 支持两种 DEM 实现：'vector'（向量化）和 'loop'（逐维循环，原始实现）
        r1, r2, r3, r4 = np.random.choice(self.N, size=4, replace=False)
        j_rand = np.random.randint(0, self.D)

        if getattr(self, 'dem_mode', 'vector') == 'loop':
            # 逐维循环实现（与原始代码行为更接近）
            mutation_vector = self.gbest_position.copy()
            for j in range(self.D):
                if np.random.uniform() <= self.Pc or j == j_rand:
                    m_j = (self.gbest_position[j] +
                           self.F * (self.pbest_positions[r1, j] - self.pbest_positions[r2, j]) +
                           self.F * (self.pbest_positions[r3, j] - self.pbest_positions[r4, j]))
                    mutation_vector[j] = m_j
            mutation_vector, boundary_mask = self.handle_boundary(mutation_vector)
            mutation_obj_value = float(self.evaluate([mutation_vector])[0])
            if mutation_obj_value < self.gbest_value:
                self.gbest_position = mutation_vector.copy()
                self.gbest_value = mutation_obj_value
        else:
            # 向量化实现：一次生成整维度变异向量，减少 Python 循环
            diff = self.F * (self.pbest_positions[r1] - self.pbest_positions[r2]) + \
                   self.F * (self.pbest_positions[r3] - self.pbest_positions[r4])

            # 基于 gbest 构建候选变异向量
            candidate = self.gbest_position + diff

            # 每维度按概率决定是否采用变异（确保至少有一个维度被采纳）
            mask_dim = np.random.uniform(size=self.D) <= self.Pc
            mask_dim[j_rand] = True

            mutation_vector = np.where(mask_dim, candidate, self.gbest_position)

            # 边界与评估
            mutation_vector, boundary_mask = self.handle_boundary(mutation_vector)
            mutation_obj_value = float(self.evaluate([mutation_vector])[0])
            if mutation_obj_value < self.gbest_value:
                self.gbest_position = mutation_vector.copy()
                self.gbest_value = mutation_obj_value

    def adaptive_weight(self, iteration, max_iterations, obj_values):
        t_ratio = iteration / max_iterations
        # 计算种群收敛度：值越小表示种群越分散，需增强探索
        std = np.std(obj_values)
        convergence = 1 - (std / (np.max(obj_values) - np.min(obj_values) + 1e-6))
        # Sigmoid函数结合收敛度，动态调整权重
        w = self.w_end + (self.w_start - self.w_end) / (1 + np.exp(11 * (t_ratio - 0.6 * convergence)))
        """
        steepness = 11：控制w从w_start到w_end的转变速度为"适中稍快"，适用于需较为明确的阶段划分的复杂问题
        convergence_factor = 0.75：控制种群收敛度对权重变化的影响程度为强影响，即认为种群状态信息可靠
        w_start=0.9, w_end=0.4 ：强探索性，适合复杂多峰函数（0.75 & 0.4 平衡探索开发型；0.65 & 0.25 强开发型）
        """
        return np.clip(w, self.w_end, self.w_start)

    def adaptive_learning_factors(self, t_ratio, convergence):
        # c1：前期高（局部开发），后期低；c2：前期低（全局探索），后期高
        c1 = 2.0 - 1.5 * t_ratio * convergence
        c2 = 0.5 + 1.5 * t_ratio * (2 - convergence)
        return np.clip(c1, 1.0, 2.0), np.clip(c2, 1.0, 2.0)

    def adaptive_jr(self, t_ratio, convergence):
        # 收敛度低时（种群分散），JR提高以增强探索；收敛度高时，JR降低以加速收敛
        jr = 0.05 + np.exp(-8 * t_ratio) * (3 - convergence)
        """
        基础反向学习概率 = 0.1 ：确保在高收敛度时也有最小探索概率；平衡偏开发型（取值0.05-0.1→保守→开发为主；取值0.15-0.2→激进→探索）
        控制JR随迭代进度下降的速度 = 4 ：平衡探索与开发（取值1-3→衰减缓慢→持续探索；取值6-8→快速衰减→快速收敛）
        """
        return np.clip(jr, 0.05, 0.4)

    def calculate_convergence(self, obj_values):
        """计算种群收敛度：适应度的标准差越小，收敛度越高"""
        std = np.std(obj_values)
        max_std = np.max(obj_values) - np.min(obj_values)
        return 1 - (std / max_std) if max_std != 0 else 1.0

    def run(self):
        """
        执行Super_PSO算法主循环（包含动态参数调整和改进的OBL）
        """
        # ========================== 步骤1：种群初始化 ==========================
        positions = LOW + np.random.uniform(size=(self.N, self.D)) * (HIGH - LOW)
        velocities = np.zeros((self.N, self.D))
        self.pbest_positions = positions.copy()
        obj_values = self.evaluate(positions)
        best_idx = np.argmin(obj_values)
        self.gbest_position = positions[best_idx].copy()
        self.gbest_value = float(obj_values[best_idx])

        # ========================== 步骤2：子群结构初始化 ==========================
        self.initialize_subgroups(positions)
        self.update_subgroup_best(positions, obj_values)

        # ========================== 步骤3：算法状态变量初始化 ==========================
        iteration = 0
        FEs = self.N
        history_obj = [self.gbest_value]
        max_iterations = max(1, int(self.Max_FEs / max(1, self.N)))

        # ========================== 步骤4：主优化循环 ==========================
        while FEs < self.Max_FEs:
            iteration += 1
            t_ratio = iteration / max_iterations if max_iterations > 0 else 0.0
            # 计算种群收敛度
            convergence = self.calculate_convergence(obj_values)

            # 1. 动态调整惯性权重
            adaptive_weights = self.adaptive_weight(iteration, max_iterations, obj_values)
            # 2. 动态调整学习因子
            adaptive_c1, adaptive_c2 = self.adaptive_learning_factors(t_ratio, convergence)
            # 3. 动态调整反向学习概率
            adaptive_JR = self.adaptive_jr(t_ratio, convergence)
            # 4. 自适应参数调整（可选）：根据收敛度与迭代进度调整 regroup/stagnation/reinit
            if getattr(self, 'adaptive', False):
                # 使用 EMA 平滑收敛度，配合触发计数和冷却机制以避免频繁切换
                conv = float(np.clip(convergence, 0.0, 1.0))
                if self.adapt_conv_ema is None:
                    self.adapt_conv_ema = conv
                else:
                    self.adapt_conv_ema = self.ema_alpha * conv + (1.0 - self.ema_alpha) * self.adapt_conv_ema

                # 如果在冷却期则减少触发计数增长
                if self._adapt_cooldown_left > 0:
                    self._adapt_cooldown_left -= 1
                    self._adapt_activation_count = 0
                else:
                    if self.adapt_conv_ema >= self.adapt_activation_threshold:
                        self._adapt_activation_count += 1
                    else:
                        # 平滑的衰减激活计数，避免单次波动触发
                        self._adapt_activation_count = max(0, self._adapt_activation_count - 1)

                trigger = False
                if self._adapt_activation_count >= self.adapt_activation_count_required and self._adapt_cooldown_left == 0:
                    trigger = True

                if trigger:
                    # 激活一次强探索（aggressive）动作，并进入冷却期
                    self.regroup_interval = int(self.adapt_aggressive_regroup)
                    self.stagnation_threshold = int(self.adapt_aggressive_stag)
                    self.reinit_mode = 'uniform'
                    self.reinit_scale = None
                    self._adapt_cooldown_left = int(self._adapt_cooldown)
                    self._adapt_activation_count = 0
                    print(
                        f"[Adaptive] triggered aggressive reinit at iter {iteration}, conv_ema={self.adapt_conv_ema:.3f}")
                else:
                    # 非触发时，平滑地朝目标值移动，避免剧烈切换
                    regroup_target = int(
                        self.adapt_regroup_max - conv * (self.adapt_regroup_max - self.adapt_regroup_min))
                    stag_target = int(self.adapt_stag_max - conv * (self.adapt_stag_max - self.adapt_stag_min))
                    # 平滑更新：小步长靠近目标
                    self.regroup_interval = int(0.9 * float(self.regroup_interval) + 0.1 * float(
                        max(self.adapt_regroup_min, min(self.adapt_regroup_max, regroup_target))))
                    self.stagnation_threshold = int(0.9 * float(self.stagnation_threshold) + 0.1 * float(
                        max(self.adapt_stag_min, min(self.adapt_stag_max, stag_target))))
                    # reinit_mode 保持小幅调整
                    if self.adapt_conv_ema > 0.85:
                        self.reinit_mode = 'uniform'
                        self.reinit_scale = None
                    elif self.adapt_conv_ema > 0.5:
                        self.reinit_mode = 'perturb'
                        self.reinit_scale = float(self.adapt_perturb_min)
                    else:
                        self.reinit_mode = 'perturb'
                        self.reinit_scale = float(self.adapt_perturb_max)
            # -----------------------------------------------------------------------------

            # ========================== 步骤7：学习策略选择与执行 ==========================
            if np.random.uniform() <= adaptive_JR:
                # 反向学习（使用改进的OBL策略）
                opposite_population = self.OBL(positions)
                positions, obj_values = self.population_selection(positions, obj_values, opposite_population)
                FEs += self.N
                # pbest/gbest 会在后续统一更新（避免重复更新和滞留计数不同步）
            else:
                # 标准PSO更新
                r1 = np.random.uniform(size=(self.N, self.D))
                r2 = np.random.uniform(size=(self.N, self.D))
                # 为每个粒子分配其子群的最优影响（向量化替代逐个查找）
                if self.gbest_position is None:
                    social_influences = np.zeros((self.N, self.D))
                else:
                    social_influences = np.tile(self.gbest_position, (self.N, 1))
                for subgroup in self.subgroups:
                    bp = subgroup.get('best_position')
                    bv = subgroup.get('best_value', INF)
                    if bp is not None and bv < INF:
                        idx = subgroup['indices']
                        social_influences[idx] = bp
                # 使用动态调整后的参数
                cognitive = adaptive_c1 * r1 * (self.pbest_positions - positions)
                social = adaptive_c2 * r2 * (social_influences - positions)
                inertia = adaptive_weights * velocities
                velocities = inertia + cognitive + social
                velocities = np.clip(velocities, -self.v_max, self.v_max)
                positions += velocities
                # 边界和速度处理
                positions, boundary_mask = self.handle_boundary(positions)
                velocities = self.handle_velocity(velocities, boundary_mask)
                # 评估
                obj_values = self.evaluate(positions)
                FEs += self.N

            # ========================== 步骤8：最优解更新与状态维护 ==========================
            # 更新 pbest/gbest，并获取改进掩码以便处理滞留计数
            improved_mask = self.update_best(positions, obj_values)
            self.update_subgroup_best(positions, obj_values)

            # 增加滞留计数（那些未改进的粒子会保留计数）
            try:
                self.stagnation_counters += 1
            except Exception:
                pass

            # 已改进的粒子在 update_best 中已被重置为0；现在对长期未改进的粒子进行重新初始化
            stagnant_idx = np.where(self.stagnation_counters > self.stagnation_threshold)[0]
            if stagnant_idx.size > 0:
                # 重初始化策略：'uniform'（完全重采样）或 'perturb'（在 pbest 周围添加噪声）
                if getattr(self, 'reinit_mode', 'perturb') == 'uniform':
                    new_pos = LOW + np.random.uniform(size=(stagnant_idx.size, self.D)) * (HIGH - LOW)
                else:
                    # 在各自 pbest 周围添加高斯噪声（更温和）
                    scale = getattr(self, 'reinit_scale', 0.05) * (HIGH - LOW)
                    base = self.pbest_positions[stagnant_idx]
                    new_pos = base + np.random.normal(scale=scale, size=(stagnant_idx.size, self.D))
                # 速度采用小幅随机扰动
                new_vel = np.random.normal(scale=0.01 * (HIGH - LOW), size=(stagnant_idx.size, self.D))
                # 边界处理并写回
                new_pos, _bmask = self.handle_boundary(new_pos)
                positions[stagnant_idx] = new_pos
                velocities[stagnant_idx] = new_vel
                # 评估并更新对应的目标值与pbest
                new_vals = self.evaluate(new_pos)
                obj_values[stagnant_idx] = new_vals
                # 如果新位置更好则更新 pbest
                better_mask = new_vals < self.pbest_value[stagnant_idx]
                if np.any(better_mask):
                    idxs_better = stagnant_idx[better_mask]
                    self.pbest_positions[idxs_better] = positions[idxs_better].copy()
                    self.pbest_value[idxs_better] = obj_values[idxs_better]
                # 重置这些粒子滞留计数
                self.stagnation_counters[stagnant_idx] = 0

            # 周期性重新分组以增加多样性
            if self.regroup_interval and self.regroup_interval > 0:
                self._iter_since_regroup += 1
                if self._iter_since_regroup >= self.regroup_interval:
                    self.regroup_subgroups(positions)
            # 执行差分演化变异策略
            if FEs < self.Max_FEs and np.random.uniform() < self.Pm:
                self.DEM()
                FEs += 1
            # 记录历史
            history_obj.append(float(self.gbest_value))
            # 打印信息
            if iteration % 500 == 0:
                print(
                    f"Iteration: {iteration},\tFEs: {FEs},\tBest: {self.gbest_value:.4e},\tw: {adaptive_weights:.2f},\tc1: {adaptive_c1:.2f},\tc2: {adaptive_c2:.2f},\tJR: {adaptive_JR:.2f}")
        return history_obj


# ========================== Super_PSO 测试参数配置 ==========================
if __name__ == '__main__':
    Super_PSO_Error_Record = []
    Super_PSO_Results = []
    all_errors_per_function = {}  # 存储每个函数的30次运行误差

    Test_Functions = [2, 3, 9, 17, 24]  # 直接指定要测试的函数编号（1 - 30）
    # Test_Functions = range(1, 31)  # 测试 f1 - f30 时取消这行注释

    NUM_RUNS = 30  # 独立运行次数

    # Super_PSO算法测试
    for func_id in Test_Functions:
        cec_func = all_functions[func_id - 1]
        theoretical_optimum = 100 * func_id

        print(f"正在优化函数 f{func_id}，进行30次独立运行...")

        func_errors = []  # 存储当前函数的30次误差
        func_best_values = []  # 存储当前函数的30次最优值

        for run in range(NUM_RUNS):
            print(f"  运行 {run + 1}/{NUM_RUNS}...")

            Super_PSO_algorithm = Super_PSO(
                obj_func=cec_func,
                Max_FEs=300000,  # 最大评估次数（应为 10000*D ）
                N=30,  # 粒子群大小
                D=10,  # 问题维度
                # c1=1.618,  # 增强认知因子
                # c2=1.732,  # 增强社会因子
                # JR=0.15,  # 反向学习概率
                F=1.618,  # 差分演化尺度因子
                Pc=0.4,  # 差分演化交叉概率（内部概率）
                Pm=0.2,  # 差分演化变异概率（外部概率）
                w_start=0.8,  # 非线性权重起始值
                w_end=0.3,  # 非线性权重结束值
                K=10,  # 子群数量
            )

            # 运行算法
            Super_PSO_history_obj = Super_PSO_algorithm.run()
            best_obj = Super_PSO_algorithm.gbest_value
            error = best_obj - theoretical_optimum

            func_errors.append(error)
            func_best_values.append(best_obj)

        # 计算统计信息
        avg_error = np.mean(func_errors)
        std_error = np.std(func_errors)
        avg_best_value = np.mean(func_best_values)

        all_errors_per_function[func_id] = func_errors

        Super_PSO_Results.append({
            '函数': f'f{func_id}',
            '最优值': theoretical_optimum,
            '平均找到最优': avg_best_value,
            '平均误差': avg_error,
            '误差标准差': std_error,
            '最小误差': np.min(func_errors),
            '最大误差': np.max(func_errors)
        })

        print("=" * 80)
        print(
            f"f{func_id} 统计: 平均误差={avg_error:.2e}, 标准差={std_error:.2e}, 最小误差={np.min(func_errors):.2e}, 最大误差={np.max(func_errors):.2e}\n")


    # 计算Super_PSO统计信息
    def all_info(results):
        import pandas as pd

        # 计算所有函数的总体统计
        all_avg_errors = [result['平均误差'] for result in results]
        all_std_errors = [result['误差标准差'] for result in results]

        total_avg_error = np.mean(all_avg_errors)
        total_std_error = np.mean(all_std_errors)

        min_error = min([result['最小误差'] for result in results])
        max_error = max([result['最大误差'] for result in results])

        # 找到最小和最大平均误差的函数
        min_avg_error_idx = np.argmin(all_avg_errors)
        max_avg_error_idx = np.argmax(all_avg_errors)
        min_avg_error_func = results[min_avg_error_idx]['函数']
        max_avg_error_func = results[max_avg_error_idx]['函数']

        display_data = []
        for result in results:
            display_data.append({
                '函数': result['函数'],
                '最优值': result['最优值'],
                '平均找到最优': result['平均找到最优'],
                '平均误差': result['平均误差'],
                '误差标准差': result['误差标准差']
            })

        df = pd.DataFrame(display_data)

        # 设置显示格式
        pd.set_option('display.width', 1200)
        pd.set_option('display.max_columns', None)
        pd.set_option('display.float_format', '{:.4e}'.format)

        print("Super_PSO 30次独立运行统计信息")
        print("=" * 100)

        # 使用更宽的格式来适应更多列
        print(f"{'函数':^8}    {'最优值':^12}    {'平均找到最优':^20}    {'平均误差':^20}    {'误差标准差':^20}")
        print("-" * 100)

        for i, row in df.iterrows():
            print(
                f"{row['函数']:^8}    {row['最优值']:^12.0f}    {row['平均找到最优']:^20.4e}    {row['平均误差']:^20.4e}    {row['误差标准差']:^20.4e}")

        print("=" * 100)

        print(f"\n总体统计信息:")
        print(f"基础参数：N=30, D=10, K=10")
        print(f"EOBL & DEM：F=1.618, Pc=0.4, Pm=0.2")
        print(f"权重非线性变化：w_start=0.8, w_end=0.3")
        print(f"运行次数：{NUM_RUNS}次独立运行")
        print(f"所有函数平均误差: {total_avg_error:.6e}")
        print(f"所有函数误差标准差: {total_std_error:.6e}")
        print(f"最小平均误差: {min(all_avg_errors):.6e}（{min_avg_error_func}）")
        print(f"最大平均误差: {max(all_avg_errors):.6e}（{max_avg_error_func}）")
        print(f"所有运行中最小误差: {min_error:.6e}")
        print(f"所有运行中最大误差: {max_error:.6e}")

        # 返回统计信息
        return {
            'average_error_across_functions': total_avg_error,
            'std_error_across_functions': total_std_error,
            'min_avg_error': min(all_avg_errors),
            'max_avg_error': max(all_avg_errors),
            'min_avg_error_function': min_avg_error_func,
            'max_avg_error_function': max_avg_error_func,
            'min_error_all_runs': min_error,
            'max_error_all_runs': max_error,
            'total_functions': len(results)
        }


    stats = all_info(Super_PSO_Results)


    # 可选：绘制每个函数30次运行的误差分布箱线图
    def plot_boxplot(results_dict, stats_info):
        import matplotlib.pyplot as plt
        import numpy as np

        plt.figure(figsize=(12, 6))

        # 准备数据
        function_names = []
        error_data = []

        for func_id, errors in results_dict.items():
            function_names.append(f'f{func_id}')
            error_data.append(errors)

        # 创建箱线图
        box = plt.boxplot(error_data, labels=function_names, patch_artist=True)

        # 设置颜色
        colors = ['lightblue', 'lightgreen', 'lightcoral', 'lightyellow', 'lightpink']
        for patch, color in zip(box['boxes'], colors[:len(function_names)]):
            patch.set_facecolor(color)

        plt.xlabel('Function ID')
        plt.ylabel('Error')
        plt.title(f'Error Distribution Across {NUM_RUNS} Independent Runs')
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.xticks(rotation=0)

        # 添加平均线
        avg_errors = [np.mean(errors) for errors in error_data]
        plt.plot(range(1, len(function_names) + 1), avg_errors, 'rD-', label='Average Error', markersize=8)

        plt.legend()
        plt.tight_layout()
        plt.show()


    # 绘制箱线图
    plot_boxplot(all_errors_per_function, stats)