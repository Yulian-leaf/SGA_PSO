import numpy as np
import matplotlib.pyplot as plt
from cec2017.functions import all_functions

INF = float(1e20 + 7)
HIGH = 100
LOW = -100


class EOPSO:
    def __init__(self, obj_func, c1, c2, D,
                 N, w=0.721, Max_FEs=1e6,
                 JR=0.3, F=1.0, CR=0.1):
        self.obj_func = obj_func  # 目标函数
        self.Max_FEs = Max_FEs  # 最大评估次数，默认1e6
        self.N = N  # 种群大小（粒子个数）
        self.D = D  # 问题维度
        self.w = w  # 惯性系数
        self.c1 = c1  # 认知因子
        self.c2 = c2  # 社会因子
        self.JR = JR  # 精英反向学习策略应用概率
        self.F = F  # DEM尺度系数
        self.CR = CR  # DEM交叉概率

        # 初始化全局最优和个体最优
        self.gbest_position = None
        self.gbest_obj_value = INF
        self.pbest_positions = None
        self.pbest_obj_value = np.full(N, INF)

        # 速度限制和动态边界
        self.v_max = 0.2 * (HIGH - LOW)
        self.dynamic_boundaries = None

    def evaluate(self, positions):
        """
        :param positions: 子位置数组，可以是1D或2D
        :return: 目标函数值数组
        """
        obj_values = []

        for pos in positions:
            if pos.ndim == 1:
                pos = pos.reshape(1, -1)

            obj_value = self.obj_func(pos)
            if hasattr(obj_value, '__iter__'):
                obj_value = float(obj_value[0])
            else:
                obj_value = float(obj_value)

            obj_values.append(obj_value)
        return np.array(obj_values)

    def update_best(self, positions, obj_values):
        """
        更新个体最优和全局最优位置
        :param positions: 当前粒子群位置数组
        :param obj_values: 记录的所有粒子函数值数组
        :return: None
        """
        for i in range(self.N):
            current_obj_value = float(obj_values[i])
            current_pbest = float(self.pbest_obj_value[i])

            if current_obj_value < current_pbest:
                self.pbest_positions[i] = positions[i].copy()
                self.pbest_obj_value[i] = current_obj_value

                if current_obj_value < self.gbest_obj_value:
                    self.gbest_position = positions[i].copy()
                    self.gbest_obj_value = current_obj_value

    def handle_boundary(self, positions):
        """
        边界处理：超出边界时对称反射
        :param positions: 可以是1D或2D数组
        :return: new_positions: 边界处理后的位置; boundary_mask: 边界越界标记矩阵（用于寻找对应位置粒子来进行速度反向处理）
        """
        if positions.ndim == 1:
            positions = positions.reshape(1, -1)
            is_1d = True
        else:
            is_1d = False

        N, D = positions.shape
        new_positions = positions.copy()
        boundary_mask = np.zeros_like(positions, dtype=bool)

        for i in range(N):
            for j in range(D):
                if positions[i, j] < LOW:
                    overflow = LOW - positions[i, j]
                    new_positions[i, j] = LOW + overflow
                    boundary_mask[i, j] = True
                elif positions[i, j] > HIGH:
                    overflow = positions[i, j] - HIGH
                    new_positions[i, j] = HIGH - overflow
                    boundary_mask[i, j] = True

        # 如果输入是1D，返回1D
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

        # 确保速度在合理范围内
        new_velocities = np.clip(new_velocities, -self.v_max, self.v_max)
        return new_velocities

    def EOBL(self, positions):
        """
        Elite Opposition-Based Learning: 精英反向学习策略，基于精英粒子生成反向解
        :param positions: 当前粒子位置数组
        :return: opposite_population: 反向学习生成的粒子群
        """
        # 动态边界 (dynamic) a, b
        da = np.min(positions, axis=0)
        db = np.max(positions, axis=0)

        opposite_population = np.zeros_like(positions)
        k = np.random.uniform()
        for i in range(self.N):
            for j in range(self.D):
                # 反向点：a+b-x
                opposite_value = k * (da[j] + db[j]) - self.pbest_positions[i, j]

                # 边界处理
                if opposite_value < LOW or opposite_value > HIGH:
                    opposite_value = LOW + np.random.uniform() * (HIGH - LOW)
                opposite_population[i, j] = opposite_value

        return opposite_population

    def DEM(self):
        """
        Differential Evolution Mutation: 差分演化变异策略，对全局最优解进行差分变异
        :return: int: 变异成功返回1，否则返回0，用于记录成功变异的个体数。
        """
        r1, r2, r3, r4 = np.random.choice(self.N, size=4, replace=False)
        mutation_vector = self.gbest_position.copy()
        j_rand = np.random.randint(0, self.D)

        for j in range(self.D):
            if np.random.uniform() <= self.CR or j == j_rand:
                m_j = (self.gbest_position[j] +
                       self.F * (self.pbest_positions[r1, j] - self.pbest_positions[r2, j]) +
                       self.F * (self.pbest_positions[r3, j] - self.pbest_positions[r4, j]))
                mutation_vector[j] = m_j

        mutation_vector, boundary_mask = self.handle_boundary(mutation_vector)

        mutation_obj_value = float(self.evaluate([mutation_vector])[0])
        if mutation_obj_value < self.gbest_obj_value:
            self.gbest_position = mutation_vector.copy()
            self.gbest_obj_value = mutation_obj_value
            # 返回布尔值用于后续记录变异成功的个体数
            return 1
        return 0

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

    def run(self):
        """
        执行EOPSO算法主循环
        :returns: history_obj: 历史最优目标函数值记录; successful_mutations: 成功变异次数
        """
        positions = LOW + np.random.uniform(size=(self.N, self.D)) * (HIGH - LOW)
        velocities = np.zeros((self.N, self.D))

        self.pbest_positions = positions.copy()

        obj_values = self.evaluate(positions)

        min_idx = np.argmin(obj_values)
        self.gbest_position = positions[min_idx].copy()
        self.gbest_obj_value = float(obj_values[min_idx])

        history_obj = [self.gbest_obj_value]
        FEs = self.N
        successful_mutations = 0

        iteration = 0
        while FEs < self.Max_FEs:
            iteration += 1

            # 精英反向学习策略
            if np.random.uniform() <= self.JR:
                opposite_population = self.EOBL(positions)
                positions, obj_values = self.population_selection(
                    positions, obj_values, opposite_population)
                FEs += self.N
            else:
                # 标准PSO更新
                r1 = np.random.uniform(size=(self.N, self.D))
                r2 = np.random.uniform(size=(self.N, self.D))

                cognitive = self.c1 * r1 * (self.pbest_positions - positions)  # 认知因子项
                social = self.c2 * r2 * (self.gbest_position - positions)  # 社会因子项
                velocities = self.w * velocities + cognitive + social
                positions += velocities

                positions, boundary_mask = self.handle_boundary(positions)
                velocities = self.handle_velocity(velocities, boundary_mask)

                obj_values = self.evaluate(positions)
                FEs += self.N

            self.update_best(positions, obj_values)

            if FEs < self.Max_FEs:
                mutation_success = self.DEM()
                successful_mutations += mutation_success
                FEs += 1

            history_obj.append(self.gbest_obj_value)

            if iteration % 1000 == 0:
                print(f"Iteration: {iteration}, \t\tFEs: {FEs}, \t\tBest Values: {self.gbest_obj_value:.4e}")

        return history_obj, successful_mutations


# ========================== 测试参数配置 ==========================

EOPSO_Error_Record = []
EOPSO_Results = []
all_errors_per_function = {}  # 存储每个函数的30次运行误差

Test_Functions = [2, 3, 9, 17, 24]  # 直接指定要测试的函数编号（1 - 30）
# Test_Functions = range(1, 31)  # 测试 f1 - f30 时取消这行注释

NUM_RUNS = 30  # 独立运行次数

# EOPSO算法测试
for func_id in Test_Functions:
    cec_func = all_functions[func_id - 1]
    theoretical_optimum = 100 * func_id

    print(f"正在优化函数 f{func_id}，进行30次独立运行...")

    func_errors = []  # 存储当前函数的30次误差
    func_best_values = []  # 存储当前函数的30次最优值
    func_successful_mutations = []  # 存储成功变异次数

    for run in range(NUM_RUNS):
        print(f"  运行 {run + 1}/{NUM_RUNS}...")

        EOPSO_algorithm = EOPSO(
            obj_func=cec_func,
            Max_FEs=100000,
            N=40,
            D=10,
            w=0.28,
            c1=1.618,
            c2=1.732,
            JR=0.18,
            F=1.618,
            CR=0.2
        )

        EOPSO_history_obj, successful_mutations = EOPSO_algorithm.run()
        best_obj = EOPSO_algorithm.gbest_obj_value
        error = best_obj - theoretical_optimum

        func_errors.append(error)
        func_best_values.append(best_obj)
        func_successful_mutations.append(successful_mutations)

    # 计算统计信息
    avg_error = np.mean(func_errors)
    std_error = np.std(func_errors)
    avg_best_value = np.mean(func_best_values)
    avg_successful_mutations = np.mean(func_successful_mutations)

    all_errors_per_function[func_id] = func_errors

    EOPSO_Results.append({
        '函数': f'f{func_id}',
        '最优值': theoretical_optimum,
        '平均找到最优': avg_best_value,
        '平均误差': avg_error,
        '误差标准差': std_error,
        '平均成功变异次数': avg_successful_mutations
    })

    print("=" * 60)
    print(
        f"f{func_id} 统计: 平均误差={avg_error:.2e}, 标准差={std_error:.2e}, 平均成功变异={avg_successful_mutations:.1f}\n")


# 计算统计信息
def all_info(results):
    # 计算所有函数的总体统计
    all_avg_errors = [result['平均误差'] for result in results]
    all_std_errors = [result['误差标准差'] for result in results]

    total_avg_error = np.mean(all_avg_errors)
    total_std_error = np.mean(all_std_errors)

    min_error = min([result['平均误差'] for result in results])
    max_error = max([result['平均误差'] for result in results])

    min_error_func = results[np.argmin(all_avg_errors)]['函数']
    max_error_func = results[np.argmax(all_avg_errors)]['函数']

    print("EOPSO 30次独立运行统计信息")
    print("=" * 120)
    print(
        f"{'函数':^8}    {'最优值':^12}    {'平均找到最优':^20}    {'平均误差':^20}    {'误差标准差':^20}")
    print("-" * 120)

    for result in results:
        print(
            f"{result['函数']:^8}    {result['最优值']:^12.0f}    {result['平均找到最优']:^20.4e}    {result['平均误差']:^20.4e}    {result['误差标准差']:^20.4e}")

    print("=" * 120)

    print(f"\n总体统计信息:")
    print(f"基础参数：N=40, D=10")
    print(f"EOBL & DEM：w=0.28, c1=1.618, c2=1.732, JR=0.18, F=1.618, CR=0.2")
    print(f"运行次数：{NUM_RUNS}次独立运行")
    print(f"所有函数平均误差: {total_avg_error:.6e}")
    print(f"所有函数误差标准差: {total_std_error:.6e}")
    print(f"最小平均误差: {min_error:.6e}（{min_error_func}）")
    print(f"最大平均误差: {max_error:.6e}（{max_error_func}）")

    # 返回统计信息
    return {
        'average_error_across_functions': total_avg_error,
        'std_error_across_functions': total_std_error,
        'min_avg_error': min_error,
        'max_avg_error': max_error,
        'min_avg_error_function': min_error_func,
        'max_avg_error_function': max_error_func,
        'total_functions': len(results)
    }


stats = all_info(EOPSO_Results)


# 绘制每个函数30次运行的误差分布箱线图
def plot_boxplot(results_dict, stats_info):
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
    plt.title(f'EOPSO Error Distribution Across {NUM_RUNS} Independent Runs')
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