# Control Pulse Transmon Simulator

这个目录实现了一套面向超导 transmon 单比特的数值仿真链路。当前版本的目标是：

- 尽量贴近实验上的 `prep + target + analysis + Z readout` 工作流
- 明确区分 `baseband envelope`、`AWG SI/SQ`、`LO mixing` 和主方程演化
- 保持代码结构简单，方便后续继续做参考门标定和数据库生成

主要文件：

- [transmon_simulator.py](</C:/Users/21495/Desktop/Codex%20Project/Control%20Pulse/transmon_simulator.py>)
- [envelope.py](</C:/Users/21495/Desktop/Codex%20Project/Control%20Pulse/envelope.py>)
- [tools.py](</C:/Users/21495/Desktop/Codex%20Project/Control%20Pulse/tools.py>)
- [reference gate calibration.ipynb](</C:/Users/21495/Desktop/Codex%20Project/Control%20Pulse/reference%20gate%20calibration.ipynb>)
- [test_transmon_simulator.ipynb](</C:/Users/21495/Desktop/Codex%20Project/Control%20Pulse/test_transmon_simulator.ipynb>)

## Current Design

当前版本分成三层：

1. `envelope.py`
   负责生成 baseband 包络和 pulse dict

2. `transmon_simulator.py`
   负责把 pulse dict 解释成实验序列，并求解 transmon 的开放系统动力学

3. `tools.py`
   负责提供 notebook 里常用的轻量调用入口

整个链路的核心约定是：

- `i_envelope / q_envelope` 表示 **IF 混频前** 的 baseband I/Q 包络
- 所有 pulse family 都遵守同一套输出格式
- pulse sequence 先在 envelope 层拼接，再在全局时间轴上统一混频

## Pulse Representation

当前 pulse dict 至少包含这些字段：

- `time_ns`
- `tau_ns`
- `i_envelope`
- `q_envelope`
- `SI`
- `SQ`
- `omega_if_hz`
- `phase`

这里的语义是：

- `i_envelope / q_envelope`
  baseband I/Q quadrature

- `SI / SQ`
  经过 IF 调制后的 AWG 输出

普通 pulse 和 DRAG pulse 都用同一套格式：

- 纯 Gaussian：
  `i_envelope = A(t)`, `q_envelope = 0`

- Gaussian + DRAG：
  `i_envelope = A(t)`, `q_envelope = alpha * dA/dt`

因此在 [concatenate_iq_pulses](</C:/Users/21495/Desktop/Codex%20Project/Control%20Pulse/envelope.py:350>) 里不需要再对 DRAG 做特殊判断。

## IQ Mixing Convention

统一使用下式从 baseband envelope 生成 AWG 输出：

\[
S_I(t)=I(t)\cos(\omega_{IF} t+\phi)-Q(t)\sin(\omega_{IF} t+\phi)
\]

\[
S_Q(t)=-(I(t)\sin(\omega_{IF} t+\phi)+Q(t)\cos(\omega_{IF} t+\phi))
\]

这对应 [awg_iq_from_envelopes](</C:/Users/21495/Desktop/Codex%20Project/Control%20Pulse/envelope.py:270>)。

最终 simulator 内部再把 `SI/SQ` 和连续 LO 混频，得到驱动项 `omega_drive(t)`。

## Simulator Semantics

当前 simulator 不是“直接塞一个数学初态再直接投影测量”，而是更接近实验流程：

\[
|0\rangle \rightarrow prep \rightarrow buffer \rightarrow target \rightarrow buffer \rightarrow analysis \rightarrow Z\ readout
\]

具体来说：

- 固定从 `|0>` 出发
- `init_state` 决定内部 prep gate
- `measure_basis` 决定内部 analysis gate
- 最后始终做 `Z` 基读出，并返回 `basis_p0 / basis_p1 / basis_pleak`

当前支持：

- `init_state`: `z0 / z1 / x+ / x- / y+ / y-`
- `measure_basis`: `X / Y / Z`

输出里：

- `basis_state_0_label`
- `basis_state_1_label`

用来说明当前 `basis_p0 / basis_p1` 分别对应哪个基矢。

## Reference Gate Set

[ReferenceGateSet](</C:/Users/21495/Desktop/Codex%20Project/Control%20Pulse/transmon_simulator.py:27>) 当前保存的是参考门参数：

- `pi_amplitude`
- `pi_drag_alpha`
- `pi_virtual_z_phase_rad`
- `pi_2_amplitude`
- `pi_2_drag_alpha`
- `pi_2_virtual_z_phase_rad`
- `x_phase_rad`
- `omega_if_hz`
- `tbuffer_ns`

设计约定是：

- `X(pi)` 和 `Y(pi)` 共用一组幅度与 DRAG 参数
- `X(pi/2)` 和 `Y(pi/2)` 共用一组幅度与 DRAG 参数
- `Y` 只比 `X` 多一个固定的 `+pi/2` 相位
- `-pi/2` 用“正幅度 + 相位加 `pi`”实现，不用负幅度
- `pi_virtual_z_phase_rad` 和 `pi_2_virtual_z_phase_rad` 只用于后续参考门的 frame bookkeeping

当前实现里 **不会自动修改** `ReferenceGateSet.omega_if_hz`。  
如果想知道和当前 transmon 模型严格共振的 IF，可以手动调用：

```python
from transmon_simulator import resonant_if_hz

w_if = resonant_if_hz(params)
```

然后把它显式填到：

```python
ReferenceGateSet(omega_if_hz=w_if)
```

当前代码里的 `ReferenceGateSet` 默认值已经对齐到默认 `TransmonParameters` 对应的共振 IF。
如果你改了 `omega_q_ghz`、`omega_lo_ghz` 或 `ej_over_ec`，建议重新调用 `resonant_if_hz(...)` 再手动填回去。

## Physical Model

当前 transmon 模型采用：

- five-level effective transmon subspace
- charge-basis diagonalization
- no RWA
- Lindblad master equation

哈密顿量主项为：

\[
H_{\mathrm{trans}} = 4E_C \hat n^2 - E_J \cos \hat \phi
\]

驱动通过电荷算符 `n_op` 耦合到系统。

噪声项当前包括：

- `T1`
- `T2`

默认参数在 [TransmonParameters](</C:/Users/21495/Desktop/Codex%20Project/Control%20Pulse/transmon_simulator.py:50>) 中定义。

## Common Usage

### 1. 生成 pulse

```python
from envelope import gaussian_drag_iq_pulse

pulse = gaussian_drag_iq_pulse(
    duration_ns=20.0,
    amplitude=0.2,
    sigma_ns=2.5,
    drag_alpha=-1.0,
    awg_sample_rate_hz=1.8e9,
    omega_if_hz=100e6,
)
```

### 2. 仿真目标 pulse

```python
from tools import simulate_awg_pulse
from transmon_simulator import TransmonParameters

params = TransmonParameters(
    awg_sample_rate_hz=1.8e9,
    lo_points_per_period=16,
)

result = simulate_awg_pulse(
    pulse,
    shotN=4096,
    params=params,
    init_state="z0",
    measure_basis="Z",
)
```

### 3. 查看结果

```python
print(result["ideal_basis_p0"])
print(result["ideal_basis_p1"])
print(result["ideal_basis_pleak"])
```

## Notebooks

[reference gate calibration.ipynb](</C:/Users/21495/Desktop/Codex%20Project/Control%20Pulse/reference%20gate%20calibration.ipynb>)

用于：

- 标定 `pi` / `pi/2` 幅度与 DRAG
- 标定 `pi_2` virtual-Z
- 用 `pi/2 -> pi -> pi/2` 校准 `pi` virtual-Z
- 做 full workflow validation

[test_transmon_simulator.ipynb](</C:/Users/21495/Desktop/Codex%20Project/Control%20Pulse/test_transmon_simulator.ipynb>)

用于：

- 检查新接口的输入输出 schema
- 查看 pulse sequence 拼接后的 `SI/SQ`
- 查看 `omega_drive`
- 做参考门和相位连续性的基本 sanity check

[pulse test.ipynb](</C:/Users/21495/Desktop/Codex%20Project/Control%20Pulse/pulse%20test.ipynb>)

用于：

- 检查各类 envelope / pulse family 的波形
- 查看 `SI/SQ`
- 查看混频后的驱动

## Current Status

当前这个版本已经完成的关键节点是：

- envelope 接口统一
- DRAG 不再需要特殊拼接分支
- sequence 改成 envelope-level concatenation + global remixing
- simulator 改成实验式 `prep/analysis` 语义
- 参考门支持 `virtual-Z` bookkeeping
- 可以手动计算与当前模型匹配的 `resonant_if_hz`

## Known Limitations

当前版本仍然有这些边界：

- target pulse 的未知 virtual-Z 不做补偿
- readout 仍然是理想 `Z` readout + leakage bucket，不包含更真实的 SPAM/readout error
- 还没有加入传输线畸变、IQ imbalance、mixer leakage 等硬件误差
- 参考门质量仍然依赖 notebook 标定结果

## Next Steps

后续如果继续推进，比较自然的方向是：

1. 固定一版稳定的 reference gate calibration 结果
2. 基于当前 simulator 生成数据库样本
3. 再决定是否加入更真实的 control-line transfer function 和 readout error
