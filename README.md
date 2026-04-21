# Control Pulse Transmon Simulator

这个目录实现了一套面向超导 transmon 单比特的数值仿真链路。当前版本的目标是尽量贴近真实实验设置，同时保持代码结构清晰、便于后续继续扩展。

当前主要文件：

- [transmon_simulator.py](</C:/Users/21495/Desktop/Codex Project/Control Pulse/transmon_simulator.py>)
- [envelope.py](</C:/Users/21495/Desktop/Codex Project/Control Pulse/envelope.py>)
- [test_transmon_simulator.ipynb](</C:/Users/21495/Desktop/Codex Project/Control Pulse/test_transmon_simulator.ipynb>)

## Overview

现在的仿真流程分成四层：

1. 先定义连续的 baseband 包络，例如 Gaussian 或 square。
2. 用 AWG 采样率对包络进行取样，并生成 AWG 输出的 `SI/SQ list`。
3. 在 simulator 中把 `SI/SQ` 视作零阶保持的 AWG 输出，再与连续 LO 混频得到时变驱动 `Omega(t)`。
4. 用 5 能级 transmon 的 Lindblad 主方程对系统演化，并返回 `|0> / |1> / leakage` 的末态读出结果。

也就是说，这里明确区分了：

- AWG 的离散采样
- LO 的连续载波
- 主方程数值积分所需的更细内部时间步

## Physical Model

### 1. Transmon Hamiltonian

当前使用的物理模型与论文主文保持一致的基本思路：

\[
H_{\mathrm{tot}}(t) = H_{\mathrm{trans}} + \Omega_1(t)\,\hat n
\]

其中

\[
H_{\mathrm{trans}} = 4E_C \hat n^2 - E_J \cos \hat \phi
\]

代码中先在有限 charge basis 中构造这个哈密顿量，再对角化，取最低的前 `levels=5` 个本征态作为后续动力学的有效子空间。

### 2. Open-System Dynamics

系统演化采用 Lindblad 主方程：

\[
\dot \rho = -i[H(t), \rho]
+ \gamma \mathcal D[b]\rho
+ 2\gamma_\phi \mathcal D[b^\dagger b]\rho
\]

其中：

- `T1` 决定弛豫率 `gamma`
- `T2` 和 `T1` 一起决定纯退相干率 `gamma_phi`

当前默认参数与论文量级一致：

- `EJ / EC = 110`
- `omega_q / 2pi ≈ 6.298 GHz`
- `omega_LO / 2pi ≈ 6.198 GHz`
- `T1 = 300 us`
- `T2 = 300 us`

主方程求解由 `dynamiqs.mesolve(...)` 完成。

## AWG And LO Modeling

### 1. Why AWG and LO are treated differently

这个项目里，AWG 和 LO 不是同一种对象：

- **AWG**：离散采样设备，输出 `SI/SQ` 样点序列
- **LO**：连续模拟载波，不建模成离散 list

这是当前版本最重要的建模选择之一。

### 2. Baseband envelope

在 [envelope.py](</C:/Users/21495/Desktop/Codex Project/Control Pulse/envelope.py>) 中，先定义连续的 baseband 包络：

- Gaussian 包络
- square 包络
- 可选的 DRAG-like 导数项

例如 Gaussian 包络：

\[
A(t) = A_0 \exp\left(-\frac{(t-t_0)^2}{2\sigma^2}\right)
\]

### 3. AWG sampling

设 AWG 采样率为：

\[
f_{\mathrm{AWG}}
\]

则采样间隔为：

\[
\tau_{\mathrm{AWG}} = \frac{1}{f_{\mathrm{AWG}}}
\]

默认：

- `awg_sample_rate_hz = 1.8e9`

所以

\[
\tau_{\mathrm{AWG}} \approx 0.5556 \text{ ns}
\]

如果脉冲总时长 `duration_ns = 20 ns`，那么 AWG 样点数大约就是：

\[
N \approx duration\_ns \cdot f_{\mathrm{AWG}}
\]

对应到当前实现，就是 `envelope.py` 里先按 `duration_ns` 和 `awg_sample_rate_hz` 自动生成采样时间轴，再在这些时间点上取样。

### 4. IF modulation and AWG SI/SQ

AWG 输出的 `SI/SQ` 采用论文 Appendix F 的口径：

\[
S_I(t) = I(t)\cos(\omega_{IF} t + \phi)
\]

\[
S_Q(t) = -Q(t)\sin(\omega_{IF} t + \phi)
\]

其中：

- `I(t), Q(t)` 是 baseband 包络
- `omega_IF` 是中频
- 当前默认 `omega_if_hz = 100e6`

当前 [envelope.py](</C:/Users/21495/Desktop/Codex Project/Control Pulse/envelope.py>) 的 `gaussian_iq_pulse(...)` 和 `square_iq_pulse(...)` 都是按这个公式生成 AWG 的 `SI/SQ list`。

### 5. Zero-order hold

AWG 的 `SI/SQ list` 在 simulator 中不会再被额外 Gaussian 平滑。

取而代之的是：

- 每个 AWG 点在对应采样区间内保持常数
- 也就是 zero-order hold / staircase output

这更贴近实际 DAC/AWG 的输出方式。

## LO Mixing And Internal Time Grid

### 1. Continuous LO

LO 在当前模型中被视作连续载波：

\[
\cos(\omega_{LO} t), \qquad \sin(\omega_{LO} t)
\]

而不是额外构造成另一组离散 list。

### 2. Final drive

最终耦合到 transmon 哈密顿量中的驱动为：

\[
\Omega_1(t) = S_I(t)\cos(\omega_{LO} t) + S_Q(t)\sin(\omega_{LO} t)
\]

这就是 [transmon_simulator.py](</C:/Users/21495/Desktop/Codex Project/Control Pulse/transmon_simulator.py>) 中 `omega_drive` 的来源。

### 3. Why internal `dt` is different from AWG sampling interval

这里有两个不同的时间步：

- `tau_ns`：AWG 样点间隔
- `dt_ns`：为了数值上解析连续 LO，在 simulator 内部使用的更细积分时间步

它们通常不相同，并且有：

\[
dt_{ns} \ll tau_{ns}
\]

当前内部时间步通过 LO 周期和参数 `lo_points_per_period` 决定。

如果：

- `omega_lo_ghz = 6.198`
- `lo_points_per_period = 16`

那么代码会保证每个 LO 周期至少被分成 16 个内部积分点。

## Readout Definition

当前 simulator 固定从 `|0>` 初态出发，演化结束后返回三类末态布居：

- `ideal_p0`
- `ideal_p1`
- `ideal_pleak`

其中：

- `ideal_p0 = rho_final[0,0]`
- `ideal_p1 = rho_final[1,1]`
- `ideal_pleak = 1 - ideal_p0 - ideal_p1`

这里的 leakage 指的是进入 `|2>, |3>, |4>` 等高能级的总概率。

同时，代码还可以进一步模拟有限 `shotN` 次测量的统计波动，返回：

- `p0`
- `p1`
- `pleak`

这三者是对 `ideal_*` 做 multinomial 抽样后的经验平均值。

所以：

- `ideal_*`：理论概率，不受 `shotN` 影响
- `p*`：有限采样后的实验样本平均值

## Main Parameters

在 `TransmonParameters` 中，当前最重要的参数有：

- `levels`
  - 实际参与动力学的能级数，默认 5
- `charge_cutoff`
  - 底层 charge basis 截断
- `ej_over_ec`
  - `EJ / EC`
- `omega_q_ghz`
  - qubit 频率
- `omega_lo_ghz`
  - LO 频率
- `awg_sample_rate_hz`
  - AWG 采样率，决定 `SI/SQ list` 的时间间隔
- `lo_points_per_period`
  - 每个 LO 周期用多少内部时间点去解析
- `t1_us`
  - 弛豫时间
- `t2_us`
  - 退相干时间
- `random_seed`
  - 有限 `shotN` 抽样时的随机种子

## Typical Usage

### 1. Generate a Gaussian AWG pulse

```python
from envelope import gaussian_iq_pulse

pulse = gaussian_iq_pulse(
    duration_ns=20.0,
    amplitude=1.0,
    sigma_ns=2.5,
    awg_sample_rate_hz=1.8e9,
    omega_if_hz=100e6,
    zero_pad_ns=2.0,
)
```

### 2. Simulate the transmon response

```python
from transmon_simulator import TransmonParameters, simulate_transmon_readout

params = TransmonParameters(
    awg_sample_rate_hz=1.8e9,
    lo_points_per_period=16,
)

result = simulate_transmon_readout(
    SI=pulse["SI"].tolist(),
    SQ=pulse["SQ"].tolist(),
    tau_ns=pulse["tau_ns"],
    shotN=4096,
    params=params,
)
```

### 3. Inspect the result

```python
print(result["ideal_p0"], result["ideal_p1"], result["ideal_pleak"])
print(result["p0"], result["p1"], result["pleak"])
```

## Notebook

[test_transmon_simulator.ipynb](</C:/Users/21495/Desktop/Codex Project/Control Pulse/test_transmon_simulator.ipynb>) 已经按当前这条链路重写，主要用于：

- 查看 AWG 采样后的 `SI/SQ`
- 查看内部 zero-order hold 后的 `si_hold/sq_hold`
- 查看最终混频驱动 `omega_drive`
- 扫 Gaussian 脉冲参数，寻找接近 `X` 和 `X/2` 的候选 pulse

## Current Limitations

当前版本还不是最终完整实验模型，已知限制包括：

- 只从 `|0>` 初态出发
- 只返回 `|0> / |1> / leakage` 末态布居
- 还没有加入完整的 SPAM/readout error
- 还没有加入更真实的 IQ imbalance、mixer leakage、线路 transfer function
- 对 `X/2` 的判断目前还是“人口转移近似”，还不是完整门过程保真度验证

## Suggested Next Steps

后续如果要继续往更真实的实验建模推进，建议优先考虑：

1. 在 [envelope.py](</C:/Users/21495/Desktop/Codex Project/Control Pulse/envelope.py>) 中补更标准的 `gaussian_drag_iq_pulse(...)`
2. 在 simulator 中加入可选的线性 transfer function，模拟控制线失真
3. 支持从多个初态出发，以便更严格地判断 `X / X/2` 门效果
4. 增加 Bloch 球轴向测量或层析相关接口

