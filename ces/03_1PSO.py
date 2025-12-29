import numpy as np
import matplotlib.pyplot as plt
from cec2017.functions import all_functions

INF = float(1e20 + 7)
HIGH = 100
LOW = -100


class PSO:
    def __init__(self, obj_func, c1, c2, D, N, w=0.7, Max_FEs=1e6):
        self.obj_func = obj_func
        self.Max_FEs = Max_FEs
        self.N = N
        self.D = D
        self.w = w
        self.c1 = c1
        self.c2 = c2

        # 初始化全局最优和个体最优
        self.gbest_position = None
        self.gbest_obj_value = INF
        self.pbest_positions = None
        self.pbest_obj_value = np.full(N, INF)

        # 速度限制
        self.v_max = 0.2 * (HIGH - LOW)

    def evaluate(self, positions):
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
        # 确保positions是2D数组
        if positions.ndim == 1:
            positions = positions.reshape(1, -1)
            is_1d = True
        else:
            is_1d = False

        N, D = positions.shape
        new_positions = positions.copy()

        for i in range(N):
            for j in range(D):
                new_positions[i, j] = np.clip(new_positions[i, j], LOW, HIGH)

        if is_1d:
            return new_positions[0]
        return new_positions

    def handle_velocity(self, velocities):
        new_velocities = velocities.copy()
        new_velocities = np.clip(new_velocities, -self.v_max, self.v_max)
        return new_velocities

    def run(self):
        # 初始化种群位置和速度
        positions = LOW + np.random.uniform(size=(self.N, self.D)) * (HIGH - LOW)
        velocities = np.zeros((self.N, self.D))

        self.pbest_positions = positions.copy()

        # 初始评估
        obj_values = self.evaluate(positions)

        # 初始化全局最优
        min_idx = np.argmin(obj_values)
        self.gbest_position = positions[min_idx].copy()
        self.gbest_obj_value = float(obj_values[min_idx])

        history_obj = [self.gbest_obj_value]
        FEs = self.N

        iteration = 0
        while FEs < self.Max_FEs:
            iteration += 1

            # 标准PSO更新
            r1 = np.random.uniform(size=(self.N, self.D))
            r2 = np.random.uniform(size=(self.N, self.D))

            # 速度更新：惯性项 + 认知项 + 社会项
            cognitive = self.c1 * r1 * (self.pbest_positions - positions)  # 认知因子项
            social = self.c2 * r2 * (self.gbest_position - positions)  # 社会因子项
            velocities = self.w * velocities + cognitive + social

            positions += velocities
            positions = self.handle_boundary(positions)
            velocities = self.handle_velocity(velocities)

            # 评估新位置
            obj_values = self.evaluate(positions)
            FEs += self.N

            self.update_best(positions, obj_values)

            history_obj.append(self.gbest_obj_value)

            # 每1000代输出进度信息
            if iteration % 500 == 0:
                print(f"Iteration: {iteration}, \t\tFEs: {FEs}, \t\tBest Values: {self.gbest_obj_value:.4e}")

        return history_obj


# ========================== 测试参数配置 ==========================
PSO_Error_Record = []
PSO_Results = []
all_errors_per_function = {}  # 存储每个函数的30次运行误差

Test_Functions = [2, 3, 9, 17, 24]  # 直接指定要测试的函数编号（1 - 30）
# Test_Functions = range(1, 31)  # 测试 f1 - f30 时取消这行注释

NUM_RUNS = 30  # 独立运行次数

# 经典PSO算法测试
for func_id in Test_Functions:
    cec_func = all_functions[func_id - 1]
    theoretical_optimum = 100 * func_id

    print(f"正在优化函数 f{func_id}，进行30次独立运行...")

    func_errors = []  # 存储当前函数的30次误差
    func_best_values = []  # 存储当前函数的30次最优值

    for run in range(NUM_RUNS):
        print(f"  运行 {run + 1}/{NUM_RUNS}...")

        PSO_algorithm = PSO(
            obj_func=cec_func,
            Max_FEs=100000,
            N=20,
            D=10,
            w=0.75,
            c1=1.0,
            c2=1.0,
        )

        PSO_history_obj = PSO_algorithm.run()
        best_obj = PSO_algorithm.gbest_obj_value
        error = best_obj - theoretical_optimum

        func_errors.append(error)
        func_best_values.append(best_obj)

    # 计算统计信息
    avg_error = np.mean(func_errors)
    std_error = np.std(func_errors)
    avg_best_value = np.mean(func_best_values)

    all_errors_per_function[func_id] = func_errors

    PSO_Results.append({
        '函数': f'f{func_id}',
        '最优值': theoretical_optimum,
        '平均找到最优': avg_best_value,
        '平均误差': avg_error,
        '误差标准差': std_error
    })

    print("=" * 60)
    print(f"f{func_id} 统计: 平均误差={avg_error:.2e}, 标准差={std_error:.2e}\n")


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

    print("经典PSO 30次独立运行统计信息")
    print("=" * 100)
    print(f"{'函数':^8}    {'最优值':^12}    {'平均找到最优':^20}    {'平均误差':^20}    {'误差标准差':^20}")
    print("-" * 100)

    for result in results:
        print(
            f"{result['函数']:^8}    {result['最优值']:^12.0f}    {result['平均找到最优']:^20.4e}    {result['平均误差']:^20.4e}    {result['误差标准差']:^20.4e}")

    print("=" * 100)

    print(f"\n总体统计信息:")
    print(f"基础参数：N=20, D=10")
    print(f"PSO参数：w=0.75, c1=1.0, c2=1.0")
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


stats = all_info(PSO_Results)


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
    plt.title(f'经典PSO Error Distribution Across {NUM_RUNS} Independent Runs')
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