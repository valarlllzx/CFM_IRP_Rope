# 迁移到 MuJoCo 4 与更真实的绳索模型

> 状态：方案文档（未实施）。当前仓库仍为 MuJoCo 3.4.0 + `<composite type="cable">`。
> 文中所有数值均在临时环境 `mujoco 4.0.0`（Windows, cp311, `mujoco-core` wheel）实测，不是从文档转述。

---

## 一、为什么值得迁移

当前绳索模型有三个实测缺陷。

### 1.1 `bend` 参数几乎不起作用

固定同一个动作，只改 `bend`，绳尖轨迹几乎不变：

| `bend` | 轨迹路径长 | 绳尖 x 范围 | 绳尖 z 范围 |
|---|---|---|---|
| 8,000 | 2.62 m | [−0.61, +0.12] | [0.29, 0.62] |
| 150,000 | 2.64 m | [−0.61, +0.12] | [0.29, 0.62] |
| 1,000,000 | 2.79 m | [−0.63, +0.11] | [0.29, 0.67] |

`bend` 提高 125 倍，路径长只变化 6%。20 段离散绳的弯曲行为主要由球关节约束和 capsule 碰撞决定，插件参数被淹没。

### 1.2 没有真正的自碰撞

当前 20 段 rope 的 capsule 两两之间只有"相邻段排除"，绳打结时不会产生接触力。`wall_1m` 那种 1 m 长绳在甩动中打结是完全可能的，而仿真会直接穿过。

### 1.3 拉伸不受控

球关节链天然不可伸长，但段间没有耦合约束，大加速度下会出现段长漂移。

### 1.4 MuJoCo 4 给出的能力

| 能力 | 3.4 composite | 4.x flexcomp |
|---|---|---|
| 弯曲刚度物理化 | ❌ 参数不敏感 | ✅ `k = EI/(ℓ₀+ℓ₁)` |
| 扭转刚度 | ⚠️ 同上 | ✅ `k_t = GJ/(ℓ₀+ℓ₁)` |
| 自碰撞 | ❌ | ✅ `selfcollide="auto"` |
| 截面形状 | 仅圆形 | ✅ `circle` / `box`（各向异性弯曲） |
| 摩擦滚动 | ❌ | ✅ 接触力耦合到扭转 DOF |
| 官方精度验证 | — | ✅ 悬臂挠度误差 < 0.5% |

---

## 二、MuJoCo 4 的绳索模型到底怎么工作

### 2.1 不是新插件，是删掉了旧插件

MuJoCo 4.0 移除了：

- `<composite>` 元素
- `mujoco.elasticity.cable` 插件
- `flexvert` equality
- `<softbody>`

全部由 **1D `flexcomp` + `<elasticity>`** 取代。这解释了为什么在 3.4.0 上给 flexcomp 加 cable 插件时配置项"被接受但不生效"——3.4 的插件只认 composite。

### 2.2 模型本质：离散弹性杆（DER）

文档给的公式：

**弯曲**（每个内部顶点，相邻两条边参考长度 $\ell_0, \ell_1$）：

$$k = \frac{EI}{\ell_0 + \ell_1}$$

**扭转**：

$$k_t = \frac{GJ}{\ell_0 + \ell_1}, \qquad G = \frac{E}{2(1+\nu)}$$

- $I$ 是截面二次矩，$J$ 是 Saint-Venant 扭转常数，都由 `section` + `radius` 自动推导
- 圆形截面 $I = \pi r^4/4$

**关键区别**：3.x 里你直接给无量纲的 `bend=150000`；4.x 里你给**杨氏模量 `young`（Pa）**，弯曲刚度由几何自动算出。这是完全不同的语义，不存在直接换算。

### 2.3 实测：`young` 确实控制软硬

水平悬臂（一端 pin 住，水平伸出 0.6 m，看绳尖下垂）：

| `young` | 绳尖下垂 |
|---|---|
| 1e6 Pa | −0.525 m |
| 1e7 Pa | −0.346 m |
| 1e8 Pa | −0.312 m |
| 1e9 Pa | −0.319 m |
| 1e10 Pa | −0.320 m |

从 1e6 到 1e7 变化明显，1e7 以上趋于饱和。**饱和的原因是 `edge equality` 已经保证了不可伸长，剩下的下垂来自 `edge equality` 的柔度而非弯曲刚度**——这也是为什么官方示例 `cable.xml` 用 `young="4e6"` 这种偏软的值。

动态摆动测试（5 Hz 正弦激励）：

| `young` | 绳尖 x 范围 | 绳尖 z 范围 | 路径长 |
|---|---|---|---|
| 1e6 | [−0.78, +0.61] | [−0.13, 1.24] | 10.02 m |
| 1e7 | [−0.76, +0.52] | [−0.09, 1.09] | 8.25 m |
| 1e8 | [−0.81, +0.42] | [−0.03, 0.90] | 8.37 m |
| 1e9 | [−0.69, +0.07] | [−0.01, 0.91] | 6.11 m |

动态下差异比静态悬臂明显得多，说明 `young` 在甩动场景里是有效控制量。

### 2.4 官方示例（`model/flex/cable.xml`）

```xml
<option integrator="discrete"/>

<flexcomp name="cable" type="grid" dim="1" count="41 1 1"
          spacing=".025 1 1" pos=".2 0 .6"
          radius=".005" mass=".08">
  <contact condim="1" selfcollide="auto"/>
  <edge equality="true"/>
  <elasticity young="4e6" shear="1e7" damping=".005"/>
  <pin id="0 1"/>
</flexcomp>
```

---

## 三、迁移会打破什么（实测清单）

### 3.1 结构变化

当前模型（`RopeEnv()` 实测）：

```
nbody 30   njnt 25   nq 82   nv 63   neq 1   ngeom 31
rope bodies 20   rope geoms 20
tip site: rope_S_last
rope body names: rope_B_first, rope_B_1, ..., rope_B_last
```

MuJoCo 4 flexcomp 生成的模型（21 点、20 边）：

```
nbody 42   njnt 80   nq 80   nv 80   neq 1   ngeom 0
rope bodies 20 (rope_1 ... rope_20)  + 20 个 twist body
rope geoms 0
tip site: 不存在
```

**四个破坏点：**

| 当前代码 | MuJoCo 4 | 后果 |
|---|---|---|
| `model.body(i).name.startswith("rope_B")` | 名字变成 `rope_1`…`rope_20` | `body_ids` 为空，`__init__` 直接抛错 |
| `model.site("rope_S_last").id` | **不生成任何 site** | `KeyError` |
| `model.geom_bodyid` 找绳的碰撞 geom | **不生成任何 geom** | `cable_geom` 全 False，碰撞统计失效 |
| `nv=63`（20×3 + 3） | `nv=80`（20×3 + 20 twist） | 状态向量长度变化 |

### 3.2 求解器与积分器

**这是最硬的约束。**

| 配置 | 3.4 当前 | 4.x 要求 |
|---|---|---|
| `integrator` | `implicitfast` | **`discrete`**（推荐）或 `Euler`/`RK4` |
| `solver` | `Newton` | `Newton` 或 `CG`（**`PGS` 不支持 flex**） |

实测：

```
discrete     OK  joint=+0.501 tip=[-0.135 -0.    -0.34 ]
implicitfast FAIL Error: engine error: flex elasticity is no longer integrated implicitly under integrator=...
```

`implicit` 和 `implicitfast` 会**直接运行时报错**，不是警告。

好消息是 `discrete` 在更大时间步下仍然稳定：

```
discrete dt=0.002: stable joint=+0.501
discrete dt=0.004: stable joint=+0.500
discrete dt=0.008: stable joint=+0.500
```

这意味着迁移后**不需要减小 `dt`**，甚至可能放大以补偿 flex 的开销。

### 3.3 状态保存/恢复

`RopeEnv.__init__` 用 `mjSTATE_INTEGRATION` 保存初始状态，`reset()` 恢复。实测 flex 模型下：

```
INTEGRATION state size: 723
PLASTIC state size: 139
INTEGRATION|PLASTIC size: 723   ← PLASTIC 已包含在 INTEGRATION 内

INTEGRATION only      : restore error 0.000e+00 m  EXACT
INTEGRATION|PLASTIC   : restore error 0.000e+00 m  EXACT
```

**结论：`reset()` 的确定性不受影响**，`mjSTATE_INTEGRATION` 已经覆盖 DER 的参考标架状态。这是迁移风险最小的一项。

### 3.4 碰撞统计

flex 不生成 geom，接触通过 `MjContact.flex` 字段报告：

```
MjContact 字段: geom1 geom2 flex elem vert dist ...
contact 0: geom1=0 geom2=-1 flex=[-1 0] elem=[-1 -1] vert=[-1 20] dist=-0.00124
```

`geom2 = -1`，`flex[1] = 0` 表示第二个碰撞体是 flex 0。当前 `rope_env.py:203` 的 `cable_geom[pairs]` 逻辑必须重写。

实测 flex 与机械臂 capsule 的碰撞：

```
ngeom 1 ['arm_capsule']
max contacts: 24
flex contacts seen: [(0, -1, -1, 0)]
```

碰撞确实发生，只是报告方式不同。

### 3.5 绳尖位置怎么拿

没有 site，用 `mjData.flexvert_xpos`：

```python
tip = data.flexvert_xpos[20]        # 第 21 个顶点（0 起）
# 或
tip = data.flexvert_xpos[-1]
```

实测与 `flex_vertadr` 一致：

```
flex_vertadr [0]  flex_vertnum [21]
flexvert_xpos[20] = [0.3 0. 1. ]   ← 与最后一个顶点一致
```

### 3.6 绳的朝向

flexcomp 默认沿 **+x** 生成，中心在原点。要让它从挂点**向下垂**，必须用 `pos` + `euler` 组合：

```xml
<!-- 挂点在 z=1.0，绳向下延伸 0.6 m -->
<flexcomp name="rope" type="grid" dim="1" count="21 1 1"
          spacing="0.03 1 1" radius="0.004" mass="0.025"
          pos="0 0 -0.3" euler="0 90 0">
  <pin id="0"/>
</flexcomp>
```

实测结果：

```
pos="0 0 -0.3" euler="0 90 0" : v0 [0. 0. 1.] v20 [-0. 0. 0.4]   ✅ 正确向下
pos="0 0 0.3" euler="0 -90 0" : v0 [0. 0. 1.] v20 [-0. 0. 1.6]   ❌ 向上
```

注意 `euler` 的符号容易搞反，`0 90 0` 才是向下。

---

## 四、迁移方案

### 4.1 分阶段路线（推荐）

```
阶段 0：并行验证（不改主仓库）
  └─ 临时 venv 装 mujoco-core 4.0.0
  └─ 用 flexcomp 重建 0.6 m 绳
  └─ 跑 10 个动作对比绳尖轨迹差异
  └─ 判断差异是否可接受

阶段 1：抽象层（主仓库，仍用 3.4）
  └─ 把"绳"抽象成 RopeModel 接口
  └─ 实现 CompositeRope（现有）和 FlexRope（新）
  └─ 用环境变量或配置切换
  └─ 两条路径都能跑测试

阶段 2：切换默认（升级到 4.x）
  └─ requirements.txt: mujoco==4.0.0（或 4.1.0）
  └─ scene.xml 去掉 <extension> 插件声明
  └─ rope.xml 改为 flexcomp
  └─ 默认走 FlexRope

阶段 3：数据与模型重训
  └─ 重新生成 raw rollouts（物理行为变了）
  └─ 重新挖 Part 1 标签
  └─ 重新训练 CFM
```

### 4.2 环境安装

```bash
# 4.x 拆成了两个包：mujoco（纯 Python 壳）+ mujoco-core（二进制）
# Windows 有完整轮子：cp311-cp315, win_amd64
.venv/Scripts/python.exe -m pip install "mujoco==4.0.0"
```

实测可用（临时环境）：

```bash
python -m venv /tmp/mj4venv
/tmp/mj4venv/Scripts/python.exe -m pip install mujoco-core==4.0.0 numpy
# → mujoco 4.0.0，Windows 原生运行
```

**不要**在现有 `.venv` 上直接升级——它通过 `.pth` 复用 `rope_manip` 的 site-packages，升级会同时影响两个项目。

### 4.3 `assets/rope.xml` 重写

**删除**现有内容，替换为（模板，参数待调）：

```xml
<!-- MuJoCo 4: 1D discrete elastic rod -->
<flexcomp name="rope" type="grid" dim="1"
          count="21 1 1" spacing="0.03 1 1"
          radius="0.004" mass="0.025"
          pos="0 0 -0.3" euler="0 90 0">
  <edge equality="true"/>
  <elasticity young="1e7" shear="4e6" damping="0.001"/>
  <contact condim="3" selfcollide="auto" contype="1" conaffinity="1"/>
  <pin id="0"/>
</flexcomp>
```

参数映射（需要实验标定，不是直接换算）：

| 3.4 参数 | 4.x 对应 | 说明 |
|---|---|---|
| `length` | `count × spacing` | 20 × 0.03 = 0.6 m |
| `links` | `count − 1` | 21 点 = 20 段 |
| `mass` | `mass` | 总质量，均分到顶点 |
| `radius` | `radius` | 截面半径 |
| `bend` | `young` | **语义不同，需实验标定** |
| `twist` | `shear` | 同上 |
| `damping` | `<elasticity damping>` | 单位不同 |

### 4.4 `envs/rope_env.py` 需要改的地方

按实测逐条列出。

**（1）`build_model` 的 XML 拼装（第 78–86 行）**

```python
# 删除
cable = ET.parse(ROOT / "assets/rope.xml").getroot()
cable.attrib.update(count=..., size=...)
for field in cable.find("plugin"):
    field.set("value", str(settings[key] * getattr(scales, key)))
cable.find("joint").set("damping", ...)
cable.find("geom").attrib.update(...)
mount.append(cable)

# 替换为
rope = ET.parse(ROOT / "assets/rope.xml").getroot()
rope.attrib.update(count=f'{settings["links"] + 1} 1 1',
                   spacing=f'{settings["length"] / settings["links"]} 1 1',
                   radius=str(settings["radius"]),
                   mass=str(settings["mass"] * scales.mass))
elasticity = rope.find("elasticity")
elasticity.set("young", str(settings["young"] * scales.bend))
elasticity.set("shear", str(settings["shear"] * scales.twist))
elasticity.set("damping", str(settings["damping"] * scales.damping))
mount.append(rope)
```

**（2）`RopeScales`（第 23–27 行）**

`bend`/`twist` 字段保留但语义变为 `young`/`shear` 的乘数。`configs/dataset.yaml` 里 T1–T8 的 4 元组仍可用，只是绝对值要重新标定。

**（3）`__init__` 的 body 发现（第 118–126 行）**

```python
# 删除
self.body_ids = np.array([i for i in range(self.model.nbody)
                          if self.model.body(i).name.startswith("rope_B")])
self.tip_id = self.model.site("rope_S_last").id
self.cable_geom = np.isin(self.model.geom_bodyid, self.body_ids)

# 替换为
flex = self.model.flex("rope")
self.rope_vertadr = self.model.flex_vertadr[flex.id]
self.rope_vertnum = self.model.flex_vertnum[flex.id]
self.tip_vertex = self.rope_vertadr + self.rope_vertnum - 1
self.body_ids = np.array([self.model.flex_vertbodyid[self.rope_vertadr + i]
                          for i in range(self.rope_vertnum)])
```

**（4）`get_observation`（第 158–160 行）**

```python
# 删除
tip = self.data.site_xpos[self.tip_id].copy()
return {"tip": tip, "rope": np.vstack((self.data.xpos[self.body_ids], tip)), ...}

# 替换为
tip = self.data.flexvert_xpos[self.tip_vertex].copy()
rope = self.data.flexvert_xpos[self.rope_vertadr:self.rope_vertadr + self.rope_vertnum].copy()
return {"tip": tip, "rope": rope, ...}
```

**（5）`execute` 的 record 闭包（第 186–189 行）**

同上，`site_xpos` → `flexvert_xpos`，`xpos[body_ids]` → `flexvert_xpos[range]`。

**（6）碰撞统计（第 203 行）**

```python
# 删除
pairs = self.data.contact.geom
first, second = self.cable_geom[pairs].T

# 替换为
for i in range(self.data.ncon):
    contact = self.data.contact[i]
    rope_side = contact.flex  # [-1, flex_id] 或 [flex_id, -1]
    if self.flex_id in rope_side:
        other_geom = contact.geom1 if rope_side[0] >= 0 else contact.geom2
        # 按 other_geom 分类：ground / arm / self
```

**（7）`scene.xml`（第 3 行）**

```xml
<!-- 删除 -->
<extension><plugin plugin="mujoco.elasticity.cable"/></extension>

<!-- 同时修改 integrator -->
<option timestep="0.002" integrator="discrete" solver="Newton" iterations="24"/>
```

### 4.5 `assets/rope.xml` 在 `scene.xml` 之外的引用

`envs/rope_env.py:78` 用 `ET.parse(ROOT / "assets/rope.xml")` 读取后拼接到 UR5e 的 `wrist_3_link` 下。这个结构可以保留，只要 `rope.xml` 的内容换成 flexcomp 根元素。

注意：flexcomp 必须在 `<body>` 内，不能放在 `<worldbody>` 顶层（除非挂 world）。当前代码 `mount.append(cable)` 已经满足。

---

## 五、迁移后的行为变化

### 5.1 物理行为会变

这**不是**等价迁移。三个来源：

1. **离散化不同**：20 个球关节 vs 20 个 DER 边，弯曲能量分布不同
2. **碰撞几何不同**：20 个 capsule geom vs 1 个 flex 的隐式几何
3. **阻尼模型不同**：关节阻尼 vs Rayleigh 阻尼

实测同一动作（5 Hz 摆动）下不同 `young` 的轨迹差异见 2.3 节。即使标定到"看起来相似"，逐帧轨迹也会有厘米级差异。

### 5.2 所有已有数据会失效

| 数据 | 影响 |
|---|---|
| `data/raw/*.h5` | 全部需要重采（绳的物理行为变了） |
| `data/initial/dense_trace.h5` | 标签基于旧轨迹，需重新挖掘 |
| `runs/global_cfm*` | CFM 学的是旧动力学，需重训 |

这是迁移的**真实成本**：不是改代码，是重跑整个数据管线。按 CLAUDE.md 的记录，全量采集是 CPU 小时级。

### 5.3 性能

实测（单进程，21 点 flex）：

| 配置 | 每步 | 每控制帧（5 子步） |
|---|---|---|
| 21 点, dt=0.002 | 56 µs | 0.28 ms |
| 41 点, dt=0.002 | 110 µs | 0.55 ms |
| 41 点, dt=0.001 | 109 µs | 1.09 ms |
| 61 点, dt=0.001 | 152 µs | 1.52 ms |

对比当前 3.4 composite：

| 配置 | 每个 swing |
|---|---|
| 默认（20 段，5 子步） | 92 ms |
| wall_1m（20 段，8 子步） | 207 ms |

**flex 快了 1–2 个数量级**，因为不需要解 19 个球关节约束。这意味着迁移后可以用更多顶点（更连续）而不变慢。

---

## 六、验证清单

迁移后必须逐项确认：

### 6.1 结构

- [ ] `model.nflex == 1`，`nflexvert == links + 1`
- [ ] `model.flex_vertadr[0] == 0`
- [ ] `model.body_mass[body_ids].sum()` 等于配置的 `mass`
- [ ] 绳初始下垂长度等于 `length`（实测 `edge equality` 保证，误差 < 1%）

### 6.2 动力学

- [ ] `integrator == discrete`，`solver` 为 `Newton` 或 `CG`
- [ ] `mj_stateSize(INTEGRATION)` 能精确恢复（误差 0）
- [ ] 静止状态 `max|qvel| < settled_speed`
- [ ] 甩动时绳不拉伸（段长波动 < 2%）

### 6.3 碰撞

- [ ] 绳与地面接触能检测到
- [ ] 绳与机械臂 capsule 接触能检测到
- [ ] `selfcollide="auto"` 下绳打结能产生接触力
- [ ] 碰撞分类（ground / arm / self）与原逻辑一致

### 6.4 回归

- [ ] `scripts/benchmark_sim --count 100` 无 NaN
- [ ] 确定性：同一 seed 两次 rollout 逐帧相同
- [ ] `reset(goal)` 后状态与 `__init__` 快照一致

### 6.5 端到端

- [ ] Part 1 SR@1 在新数据上重新测量
- [ ] 与原 3.4 结果的差异有解释（不是"变好/变坏"，而是"因为 X 所以不同"）

---

## 七、替代方案对比

| 方案 | Windows | 1D 绳 | 弯曲物理化 | 自碰撞 | 迁移成本 |
|---|---|---|---|---|---|
| **MuJoCo 3.4 + composite**（当前） | ✅ | ✅ | ❌ | ❌ | — |
| **MuJoCo 4.x + flexcomp** | ✅ | ✅ DER | ✅ | ✅ | 中 |
| MuJoCo 4.x + 多段 composite 加密 | ✅ | ⚠️ 仍是球关节链 | ❌ | ❌ | 低 |
| Drake + DeformableModel | ❌ | ❌ 仅 3D 体积 | — | — | 高 |
| Drake + 刚体链 | ❌ | ⚠️ 近似 | ❌ | ⚠️ | 高 |

### 关于 Drake

**Windows 不支持。** 官方支持矩阵只有 Ubuntu 24.04/26.04、macOS arm64、Amazon Linux 2023。PyPI 上 `drake 1.58.0` 只有三个 wheel：

```
drake-1.58.0-cp312-abi3-macosx_26_0_arm64.whl
drake-1.58.0-cp312-abi3-manylinux_2_34_aarch64.whl
drake-1.58.0-cp312-abi3-manylinux_2_34_x86_64.whl
```

没有 `win_amd64`。

**而且 Drake 的 DeformableModel 只支持 3D 体积物体。** 开发者 Xuchen Han 的原话：

> Right now Drake's deformable simulation only supports volumetric objects. Codimensional objects (cloth, rope, etc) are not supported yet.

Wiggle and Go 论文里说的 "ball-joint simulator" 正是用刚体链近似，不是连续绳。

CPU 方面 Drake 确实纯 CPU，但这不构成理由——平台和 1D 支持都是硬阻塞。

---

## 八、建议

### 如果目标是"更真实的绳"

走 MuJoCo 4。这是唯一在 Windows 上能拿到物理正确弯曲/扭转/自碰撞的路径。

### 如果目标是"保持现有结果"

**不要迁移。** 迁移意味着全部数据重采、全部模型重训，而当前 SR@1 81% 的结果是花了几十次实验换来的。`bend` 参数不敏感虽然不理想，但它是一个**已标定的、可复现的**模型。

### 折中方案

在 3.4 上**增加段数**（`links: 20 → 40`），代价最小：

```yaml
# configs/env.yaml
links: 40
```

- 离散绳更接近连续，弯曲行为更接近真实
- 不需要改任何代码
- DOF 从 63 涨到 123，仿真时间约翻倍
- 现有数据仍然失效（物理变了），但代码零改动

这个方案可以在**不升级 MuJoCo** 的前提下改善绳索真实度，适合作为迁移前的过渡。

---

## 九、参考

- [MuJoCo Changelog（4.0 破坏性变更）](https://mujoco.readthedocs.io/en/stable/changelog.html)
- [MuJoCo 4 发布说明（讨论 #3773）](https://github.com/google-deepmind/mujoco/discussions/3773)
- [MuJoCo 4 Modeling — Deformable objects](https://mujoco.readthedocs.io/en/4.0.0/modeling.html)
- [MuJoCo XML Reference — flex / flexcomp / elasticity](https://github.com/google-deepmind/mujoco/blob/main/doc/XMLreference.rst)
- [官方 1D 绳示例 `model/flex/cable.xml`](https://github.com/google-deepmind/mujoco/blob/main/model/flex/cable.xml)
- [官方弯曲杆示例 `model/flex/curved_rods.xml`](https://github.com/google-deepmind/mujoco/blob/main/model/flex/curved_rods.xml)
- [Drake 安装与支持配置](https://drake.mit.edu/installation)
- [Drake DeformableModel API](https://drake.mit.edu/doxygen_cxx/classdrake_1_1multibody_1_1_deformable_model.html)
- [Stack Overflow: Simulating a rope with Drake](https://stackoverflow.com/questions/76582725/simulating-a-rope-with-drake)
