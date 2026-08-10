# MPPI Torch

A Model Predictive Path Integral (MPPI) controller for target-tracking control of unmanned underwater vehicles (UUV), implemented in PyTorch with GPU acceleration.

## Files

| File | Description |
|------|-------------|
| `mppi_tracking.py` | Core MPPI algorithm: `Config`, cost functions, and the `MPPI_Torch` class |
| `lauv_params.yaml` | Vehicle parameters and MPPI hyperparameters |
| `README.md` | This file |

## Quick Start

```python
from mppi_tracking import Config, MPPI_Torch
import numpy as np

# 1. Create the configuration
cfg = Config(T=3.0, dt=0.1, num_control_rollouts=1000, seed=1)

# 2. Create the planner
planner = MPPI_Torch(cfg)

# 3. Set parameters (must match the motion mode)
params = {
    'dt': 0.1,
    'x0': np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),  # [x, y, yaw, u, v, r]
    'lambda_weight': 0.1,
    'num_opt': 1,
    'u_std': [8.0, 0.7],
    'target_state_ref': np.array([10.0, 10.0, 0.0, 0.0, 0.0, 0.0]),
    'stage_cost_weight': [0.0, 0.0, 0.3, 0.2, 0.8],
    'terminal_cost_weight': [10.0, 1.0, 1.0],
    'bearing_ref': 1.0,
    'speed_weight': 0.05,
    'max_bearing_body_abs': 1.047,
    'distance_limits': [50.0, 100.0],
    # Required only in Dynamics mode:
    'mass': 18.0,
    'inertia_z': 2.1,
    'z_g': 0.01,
    'W_minus_B': -1.0,
    'added_mass': [1.0, 16.0, 0.0],
    'damping_linear': [2.4, 23.0, 9.7],
    'damping_nonlinear': [2.4, 80.0, 9.1],
    'coriolis_params': [34.0, 19.0],
    'input_limits': {
        'min_surge_force': 0.0, 'max_surge_force': 18.0,
        'min_yaw_moment': -1.5, 'max_yaw_moment': 1.5,
    },
}
planner.setup(params)

# 4. Solve for the optimal control sequence
useq = planner.solve()           # shape: (num_steps, 2)
u_curr = useq[0]                 # first control action: [surge, yaw]

# 5. Step the environment, then shift the control sequence
planner.shift_and_update(new_state, useq, num_shifts=1)
```

## Motion Mode

Set the global variable `montion_model` before creating the planner:

```python
from mppi_tracking import montion_model

montion_model = 'Kinematics'  # Control variables: linear velocity / angular velocity
montion_model = 'Dynamics'    # Control variables: surge force / yaw moment
```

## API Reference

### `Config`

```python
cfg = Config(T=10, dt=0.1, num_control_rollouts=1024, seed=1)
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `T` | 10 | Prediction horizon length (seconds) |
| `dt` | 0.1 | Time step (seconds) |
| `num_control_rollouts` | 1024 | Number of noisy control sequences sampled per iteration |
| `seed` | 1 | Random seed |

Automatically computed: `num_steps = int(T / dt)`. The device is selected automatically: CUDA is used if available; otherwise, CPU is used.

### Cost Functions

#### `stage_cost(...)`

Evaluated at each timestep of the rollout. The components are:

1. **Minimum distance limit**: $\exp\left(-\frac{d - d_{\min}}{d_{\max}}\right)$ — penalizes being too close
2. **Maximum distance limit**: $\exp\left(-\frac{d_{\max} - d}{d_{\max}}\right)$ — penalizes being too far away
3. **Bearing limit**: $\exp(|\beta| - \beta_{\max})$ — applies an exponential penalty when the bearing angle exceeds the field of view (FOV)
4. **Range cost**: $c_i \cdot |d - d_{\text{ref}}| / d_{\max}$ — tracks distance using the adaptive cost $c_i$
5. **Speed cost**: $c_i \cdot |u - u_{\text{ref}}|$ — tracks speed

An additional fixed penalty of `10` is applied when the bearing angle exceeds the limit.

#### `terminal_cost(...)`

Evaluated at the final state of the rollout. The components are:

1. **Bearing difference (sigma)**: $0.1 + \log\left(\frac{1}{|\sin(\Delta\theta)| + 0.01}\right)$ — encourages the heading to align with the target bearing
2. **Range cost**: same as in the stage cost
3. **Bearing limit**: same as in the stage cost, but with an additional margin of `+0.174`

### `MPPI_Torch`

| Method | Description |
|--------|-------------|
| `__init__(cfg)` | Initialize the planner with a `Config` object |
| `reset()` | Reset the internal state (parameters and device variables) |
| `setup(params)` | Set task parameters, including state, weights, limits, and related values |
| `solve()` | Run MPPI optimization and return the optimal control sequence as `ndarray (num_steps, 2)` |
| `shift_and_update(new_x0, u_cur, num_shifts=1)` | Shift the control sequence and update the initial state for the next step |

#### Internal Methods Called by `solve`

| Method | Description |
|--------|-------------|
| `move_mppi_task_vars_to_device()` | Move all parameters from the CPU to GPU tensors |
| `solve_with_nominal_dynamics()` | Main optimization loop: noise sampling → rollout → cost computation → update |
| `rollout_numba(...)` | `@torch.jit.script` — batch rollout for all control sequences |
| `update_useq_numba(...)` | `@torch.jit.script` — weighted update of the optimal control sequence |
| `sample_noise_numba(...)` | `@torch.jit.script` — sample Gaussian control noise |

All `*_numba` methods are JIT-compiled with `@torch.jit.script` for GPU performance.

## Parameter Reference (`params` Dictionary)

The following parameters must be provided to `planner.setup(params)`:

### Always Required

| Key | Type | Description |
|-----|------|-------------|
| `dt` | float | Time step; must match `Config.dt` |
| `x0` | ndarray (6,) | Initial state `[x, y, yaw, u, v, r]` |
| `lambda_weight` | float | Temperature parameter for the cost-to-weight softmin |
| `num_opt` | int | Number of optimization iterations |
| `u_std` | list[2] | Noise standard deviation for each control dimension |
| `max_bearing_body_abs` | float | Maximum bearing angle (rad), i.e., the sensor FOV half-angle |
| `distance_limits` | list[2] | `[min_distance, max_distance]` |
| `target_state_ref` | ndarray (6,) | Target state `[x, y, yaw, u, v, r]` |
| `stage_cost_weight` | list[5] | Weights `[w_dmin, w_dmax, w_bearing, w_range, w_speed]` |
| `terminal_cost_weight` | list[3] | Weights `[w_sigma, w_range, w_bearing]` |
| `bearing_ref` | float | Reference bearing angle (rad) |
| `speed_weight` | float | Speed cost scaling factor |

### Required Only in Dynamics Mode

| Key | Type | Description |
|-----|------|-------------|
| `mass` | float | Vehicle mass (kg) |
| `inertia_z` | float | Yaw moment of inertia (kg·m²) |
| `z_g` | float | Center of gravity position (m) |
| `W_minus_B` | float | Net buoyancy (N) |
| `added_mass` | list[3] | `[X_u_dot, Y_v_dot, N_r_dot]` |
| `damping_linear` | list[3] | `[X_u, Y_v, N_r]` |
| `damping_nonlinear` | list[3] | `[X_uu, Y_vv, N_rr]` |
| `coriolis_params` | list[2] | `[m_v, m_u]` |
| `input_limits` | dict | `{min_surge_force, max_surge_force, min_yaw_moment, max_yaw_moment}` |

## State Representation

The state vector is 6-dimensional:

```
[x, y, yaw, u, v, r]
```

| Index | Symbol | Description | Unit |
|-------|--------|-------------|------|
| 0 | $x$ | X position in the world frame | m |
| 1 | $y$ | Y position in the world frame | m |
| 2 | $\psi$ | Yaw angle (heading) | rad, normalized to $[0, 2\pi)$ |
| 3 | $u$ | Surge (forward) velocity | m/s |
| 4 | $v$ | Sway (lateral) velocity | m/s |
| 5 | $r$ | Yaw rate | rad/s |

## Control Output

The solver returns `useq` with shape `(num_steps, 2)`:

| Index | Kinematics | Dynamics |
|-------|------------|----------|
| 0 | Surge velocity (m/s) | Surge force (N) |
| 1 | Yaw rate (rad/s) | Yaw moment (N·m) |

## Adaptive Distance Tracking

The planner maintains two internal states for adaptive behavior:

- `reference_distance`: switches between `min_distance` and `max_distance`
- `distance_i`: an integral term accumulated when `reference_distance == max_distance`.

This implements a **search-then-track** behavior: first expand to the maximum distance for searching, then tighten to the minimum distance for tracking.

---

## 📖 Citation

If you use this work in your research, please cite the following two papers:

```bibtex
@ARTICLE{QIU11418655,
  title={MPPI-DWIT: Robust Bearing-Only Target Tracking of Single AUV With Detection Sector Constraints}, 
  author={Qiu, Shaoxiong and Xu, Hongli and Wang, Junyi and Ru, Jingyu and Zhang, Wenrui and Wang, Jia},
  journal={IEEE Transactions on Automation Science and Engineering}, 
  year={2026},
  volume={23},
  number={},
  pages={6175-6189},
  doi={10.1109/TASE.2026.3669656}
}

@article{QIU2026123409,
  title = {Dynamic target tracking and pursuit for single AUV with bearing-only constrained sonar},
  author = {Shaoxiong Qiu and Hongli Xu and Jingyu Ru and Wenrui Zhang},
  journal = {Ocean Engineering},
  volume = {343},
  pages = {123409},
  year = {2026},
  issn = {0029-8018},
  doi = {https://doi.org/10.1016/j.oceaneng.2025.123409},
  url = {https://www.sciencedirect.com/science/article/pii/S0029801825030926}
}

@article{QIU2026126778,
title = {TRITON: Robust distributed multi-AUV cooperative bearing-only tracking under false alarms and communication uncertainty},
journal = {Ocean Engineering},
volume = {364},
pages = {126778},
year = {2026},
issn = {0029-8018},
doi = {https://doi.org/10.1016/j.oceaneng.2026.126778},
url = {https://www.sciencedirect.com/science/article/pii/S0029801826026120},
author = {Shaoxiong Qiu and Hongli Xu and Jingyu Ru and Wenrui Zhang}
}
```

---

# MPPI Torch

面向无人水下航行器目标跟踪控制的模型预测路径积分（Model Predictive Path Integral, MPPI）控制器，基于 PyTorch 实现，并支持 GPU 加速。

## 文件

| 文件 | 说明 |
|------|------|
| `mppi_tracking.py` | MPPI 核心算法：`Config`、代价函数、`MPPI_Torch` 类 |
| `lauv_params.yaml` | 航行器参数和 MPPI 超参数 |
| `README.md` | 本文件 |

## 快速开始

```python
from mppi_tracking import Config, MPPI_Torch
import numpy as np

# 1. 创建配置
cfg = Config(T=3.0, dt=0.1, num_control_rollouts=1000, seed=1)

# 2. 创建规划器
planner = MPPI_Torch(cfg)

# 3. 设置参数（必须与运动模式匹配）
params = {
    'dt': 0.1,
    'x0': np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),  # [x, y, yaw, u, v, r]
    'lambda_weight': 0.1,
    'num_opt': 1,
    'u_std': [8.0, 0.7],
    'target_state_ref': np.array([10.0, 10.0, 0.0, 0.0, 0.0, 0.0]),
    'stage_cost_weight': [0.0, 0.0, 0.3, 0.2, 0.8],
    'terminal_cost_weight': [10.0, 1.0, 1.0],
    'bearing_ref': 1.0,
    'speed_weight': 0.05,
    'max_bearing_body_abs': 1.047,
    'distance_limits': [50.0, 100.0],
    # 仅 Dynamics 模式需要：
    'mass': 18.0,
    'inertia_z': 2.1,
    'z_g': 0.01,
    'W_minus_B': -1.0,
    'added_mass': [1.0, 16.0, 0.0],
    'damping_linear': [2.4, 23.0, 9.7],
    'damping_nonlinear': [2.4, 80.0, 9.1],
    'coriolis_params': [34.0, 19.0],
    'input_limits': {
        'min_surge_force': 0.0, 'max_surge_force': 18.0,
        'min_yaw_moment': -1.5, 'max_yaw_moment': 1.5,
    },
}
planner.setup(params)

# 4. 求解最优控制序列
useq = planner.solve()           # 形状: (num_steps, 2)
u_curr = useq[0]                 # 第一个控制动作: [surge, yaw]

# 5. 推进环境一步，然后平移控制序列
planner.shift_and_update(new_state, useq, num_shifts=1)
```

## 运动模式

在创建规划器之前设置全局变量 `montion_model`：

```python
from mppi_tracking import montion_model

montion_model = 'Kinematics'  # 控制量：线速度 / 角速度
montion_model = 'Dynamics'    # 控制量：纵向推力 / 偏航力矩
```

## API 参考

### `Config`

```python
cfg = Config(T=10, dt=0.1, num_control_rollouts=1024, seed=1)
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `T` | 10 | 预测时域长度（秒） |
| `dt` | 0.1 | 时间步长（秒） |
| `num_control_rollouts` | 1024 | 每次迭代采样的带噪声控制序列数量 |
| `seed` | 1 | 随机种子 |

自动计算：`num_steps = int(T / dt)`。设备会自动选择：若 CUDA 可用则使用 CUDA，否则使用 CPU。

### 代价函数

#### `stage_cost(...)`

在 rollout 的每个时间步进行评估。组成项如下：

1. **最小距离限制**：$\exp\left(-\frac{d - d_{\min}}{d_{\max}}\right)$ —— 惩罚距离过近
2. **最大距离限制**：$\exp\left(-\frac{d_{\max} - d}{d_{\max}}\right)$ —— 惩罚距离过远
3. **方位角限制**：$\exp(|\beta| - \beta_{\max})$ —— 当方位角超出视场范围（FOV）时施加指数惩罚
4. **距离代价**：$c_i \cdot |d - d_{\text{ref}}| / d_{\max}$ —— 使用自适应代价 $c_i$ 进行距离跟踪
5. **速度代价**：$c_i \cdot |u - u_{\text{ref}}|$ —— 速度跟踪

当方位角超过限制时，还会额外施加一个固定惩罚 `10`。

#### `terminal_cost(...)`

在 rollout 的最终状态进行评估。组成项如下：

1. **方位角差异（sigma）**：$0.1 + \log\left(\frac{1}{|\sin(\Delta\theta)| + 0.01}\right)$ —— 鼓励航向朝目标方位对齐
2. **距离代价**：与 stage 相同
3. **方位角限制**：与 stage 相同，但带有额外裕量 `+0.174`

### `MPPI_Torch`

| 方法 | 说明 |
|------|------|
| `__init__(cfg)` | 使用 `Config` 对象初始化规划器 |
| `reset()` | 重置内部状态（参数、设备变量） |
| `setup(params)` | 设置任务参数（状态、权重、限制等） |
| `solve()` | 运行 MPPI 优化，返回最优控制序列 `ndarray (num_steps, 2)` |
| `shift_and_update(new_x0, u_cur, num_shifts=1)` | 平移控制序列，并更新下一步的初始状态 |

#### 内部方法（由 `solve` 调用）

| 方法 | 说明 |
|------|------|
| `move_mppi_task_vars_to_device()` | 将所有参数从 CPU 移动到 GPU 张量 |
| `solve_with_nominal_dynamics()` | 主优化循环：噪声采样 → rollout → 代价计算 → 更新 |
| `rollout_numba(...)` | `@torch.jit.script` —— 对所有控制序列进行批量 rollout |
| `update_useq_numba(...)` | `@torch.jit.script` —— 对最优控制序列进行加权更新 |
| `sample_noise_numba(...)` | `@torch.jit.script` —— 采样高斯控制噪声 |

所有 `*_numba` 方法都会通过 `@torch.jit.script` 进行 JIT 编译，以获得 GPU 性能。

## 参数参考（`params` 字典）

以下参数必须提供给 `planner.setup(params)`：

### 始终必需

| 键 | 类型 | 说明 |
|----|------|------|
| `dt` | float | 时间步长（必须与 `Config.dt` 匹配） |
| `x0` | ndarray (6,) | 初始状态 `[x, y, yaw, u, v, r]` |
| `lambda_weight` | float | 用于“代价到权重”softmin 的温度参数 |
| `num_opt` | int | 优化迭代次数 |
| `u_std` | list[2] | 每个控制维度的噪声标准差 |
| `max_bearing_body_abs` | float | 最大方位角（rad），即传感器视场半角 |
| `distance_limits` | list[2] | `[min_distance, max_distance]` |
| `target_state_ref` | ndarray (6,) | 目标状态 `[x, y, yaw, u, v, r]` |
| `stage_cost_weight` | list[5] | 权重 `[w_dmin, w_dmax, w_bearing, w_range, w_speed]` |
| `terminal_cost_weight` | list[3] | 权重 `[w_sigma, w_range, w_bearing]` |
| `bearing_ref` | float | 参考方位角（rad） |
| `speed_weight` | float | 速度代价缩放系数 |

### 仅 Dynamics 模式需要

| 键 | 类型 | 说明 |
|----|------|------|
| `mass` | float | 航行器质量（kg） |
| `inertia_z` | float | 偏航转动惯量（kg·m²） |
| `z_g` | float | 重心位置（m） |
| `W_minus_B` | float | 净浮力（N） |
| `added_mass` | list[3] | `[X_u_dot, Y_v_dot, N_r_dot]` |
| `damping_linear` | list[3] | `[X_u, Y_v, N_r]` |
| `damping_nonlinear` | list[3] | `[X_uu, Y_vv, N_rr]` |
| `coriolis_params` | list[2] | `[m_v, m_u]` |
| `input_limits` | dict | `{min_surge_force, max_surge_force, min_yaw_moment, max_yaw_moment}` |

## 状态表示

状态向量为 6 维：

```
[x, y, yaw, u, v, r]
```

| 索引 | 符号 | 说明 | 单位 |
|------|------|------|------|
| 0 | $x$ | 世界坐标系 X 位置 | m |
| 1 | $y$ | 世界坐标系 Y 位置 | m |
| 2 | $\psi$ | 偏航角（航向） | rad，归一化到 $[0, 2\pi)$ |
| 3 | $u$ | 纵荡（前向）速度 | m/s |
| 4 | $v$ | 横荡（侧向）速度 | m/s |
| 5 | $r$ | 偏航角速度 | rad/s |

## 控制输出

求解器返回形状为 `(num_steps, 2)` 的 `useq`：

| 索引 | Kinematics | Dynamics |
|------|------------|----------|
| 0 | 纵向速度（m/s） | 纵向推力（N） |
| 1 | 偏航角速度（rad/s） | 偏航力矩（N·m） |

## 自适应距离跟踪

规划器会维护两个用于自适应行为的内部状态：

- `reference_distance`：在 `min_distance` 与 `max_distance` 之间切换
- `distance_i`：当 `reference_distance == max_distance` 时累积的积分项。

这实现了一种 **先搜索、后跟踪** 的行为：先扩展到最大距离进行搜索，再收紧到最小距离进行跟踪。

---

## 📖 如果您在研究中使用了本工作，请引用以下两篇相关论文：

```bibtex
@ARTICLE{QIU11418655,
  title={MPPI-DWIT: Robust Bearing-Only Target Tracking of Single AUV With Detection Sector Constraints}, 
  author={Qiu, Shaoxiong and Xu, Hongli and Wang, Junyi and Ru, Jingyu and Zhang, Wenrui and Wang, Jia},
  journal={IEEE Transactions on Automation Science and Engineering}, 
  year={2026},
  volume={23},
  number={},
  pages={6175-6189},
  doi={10.1109/TASE.2026.3669656}
}

@article{QIU2026123409,
  title = {Dynamic target tracking and pursuit for single AUV with bearing-only constrained sonar},
  author = {Shaoxiong Qiu and Hongli Xu and Jingyu Ru and Wenrui Zhang},
  journal = {Ocean Engineering},
  volume = {343},
  pages = {123409},
  year = {2026},
  issn = {0029-8018},
  doi = {https://doi.org/10.1016/j.oceaneng.2025.123409},
  url = {https://www.sciencedirect.com/science/article/pii/S0029801825030926}
}

@article{QIU2026126778,
title = {TRITON: Robust distributed multi-AUV cooperative bearing-only tracking under false alarms and communication uncertainty},
journal = {Ocean Engineering},
volume = {364},
pages = {126778},
year = {2026},
issn = {0029-8018},
doi = {https://doi.org/10.1016/j.oceaneng.2026.126778},
url = {https://www.sciencedirect.com/science/article/pii/S0029801826026120},
author = {Shaoxiong Qiu and Hongli Xu and Jingyu Ru and Wenrui Zhang}
}
```
