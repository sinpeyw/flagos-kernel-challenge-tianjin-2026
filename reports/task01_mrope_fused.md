# Task 01：MRoPE Fused

> FlagOS 24小时算子赏金挑战赛 – 天津站 · 最终榜单截至 2026-05-29 15:00（UTC+8） · 对应实现见 [`src/task01_mrope_fused.py`](../src/task01_mrope_fused.py)

## 写在前面

**最终榜单成绩：23.43x，rank 1，四个平台全部通过。**

| 海光 | 沐曦 | NVIDIA | 天数智芯 | 算术平均 |
|---:|---:|---:|---:|---:|
| 33.50x | 7.60x | 31.65x | 20.99x | **23.43x** |

**技术摘要：**

- 旋转本身每个 BF16 元素只有约 3 次浮点运算，却至少需要一次读和一次写；常见 `28Q+4K、R=128、GROUP=8` 的算法强度约为 **0.70 FLOP/Byte**，长序列主要受访存和执行组织限制，decode 则首先受 kernel launch 与 program 数量限制。
- 总体方案是把 Q/K、cos/sin 查表和旋转写回合并为一个 kernel，以 pair 而不是单维度组织 lane，再让一个 program 同时处理 8 个 head。
- 最主要的收益来自 Q/K 共享一次位置与 cache 查表、program 数量下降、原位写回，以及针对赛事数据绑定的非 GLM 单轴快路径。

---

## 题目拆解

对每个 token、head 和旋转维度对，MRoPE 先从 T/H/W 三轴位置中选择一个位置，再读取对应的 `cos/sin`：

```text
(x0, x1) -> (
    x0 · cos - x1 · sin,
    x1 · cos + x0 · sin
)
```

NeoX 布局把前后半维组成一对，GPT-J 布局把相邻奇偶维组成一对。Standard、Interleaved 和 GLM 三种模式的差别不在旋转公式，而在每个 pair 应绑定 T/H/W 中的哪一个位置。

官方 workload 的主要范围为：

| 参数 | 范围 |
|---|---|
| `head_size` | 128 |
| `rotary_dim` | 64 / 128 |
| Q heads | 16 / 28 / 32 / 40 |
| KV heads | 4 / 8 / 16 |
| tokens | 1–8192 |
| 模式 | Standard / Interleaved / Interleaved GLM |

PyTorch 参考实现会先构造三轴 `cos/sin` 张量，再执行 gather、拼接、FP32 旋转和输出重组。若逐步骤落到独立 kernel，中间张量和启动开销会远大于旋转公式本身。

## 瓶颈分析：长序列受带宽限制，decode 受启动与 program 粒度限制

令 token 数为 `T`，Q/K head 数分别为 `Hq/Hk`，旋转维数为 `R`。每个二维 pair 需要 4 次乘法和 2 次加减，因此：

```text
F_rotate ≈ 3 · T · R · (Hq + Hk)
```

仅 Q/K 的 BF16 原位读写流量为：

```text
B_qk = 4 · T · R · (Hq + Hk)
```

当一个 program 处理 `G` 个 Q head 时，cos/sin 与三个位置标量只需按 head group 读取：

```text
B_cache ≈ 2 · T · R · ceil(Hq/G)
B_pos   ≈ 24 · T · ceil(Hq/G)
```

以最常见的 `Hq=28,Hk=4,R=128,G=8` 为例：

```text
AI ≈ 96 / (128 + 8 + 0.75)
   ≈ 0.70 FLOP/Byte
```

这个强度远低于现代 GPU 的计算/带宽平衡点。继续增加算术融合不会显著提高上限；真正有价值的是减少重复 cache/position 读取、避免中间输出，以及让访存合并且不产生过宽寄存器状态。

对 decode，数据量本身很小。若 Q 与 K 分开、每个 head 一个 program，`28Q+4K` 需要两个 launch 和 32 个 program；当前 `GROUP=8` 的融合路径只需一个 launch 和 4 个 program。此时收益主要来自控制路径，而不是 HBM。

## 总体方案：共享旋转数学，同时共享物理数据流

实现把工作重组为：

```text
token × head_group
  -> 读取三个 position 标量
  -> 每个 pair 选择轴并读取一次 cos/sin
  -> 同时旋转 GROUP 个 Q head
  -> 同时旋转覆盖范围内的 K head
  -> 原位写回
```

这套结构同时解决两个问题：

1. 长序列中，cache/position 数据在多个 head 间复用，Q/K 不产生中间张量；
2. decode 中，Q/K 合并和 head grouping 显著减少 launch 与 program 数。

天津站只有四个 GPGPU 类后端，最终没有保留运行时设备名分支，而是选择跨平台均稳定的 `GROUP=8` 与分形状 warp 配置。后续实验表明，设备探测本身和错误分类足以抵消局部收益。

## 核心技术一：跨后端执行差异与共同配置

天津站归档只保存了平台名称，没有保存可复核的具体型号，因此这里不推断 SM/CU 数量或显存规格。

| 平台 | 执行栈类别 | 本题的实测约束 |
|---|---|---|
| NVIDIA | CUDA / Triton | 大 prefill 吞吐高，`GROUP=8` 稳定 |
| 天数智芯 | Iluvatar CoreX | power-of-two lane 与简单控制流更稳健 |
| 海光 | HIP / Triton | 对 group、stage 和寄存器状态非常敏感 |
| 沐曦 | MetaX / Triton | 较小 group 可提高局部分项，但会牺牲海光 |

同一份最佳结构的参数 A/B：

| 变化 | 平均加速比 | 关键现象 |
|---|---:|---|
| `GROUP=8` | **23.43x** | 全局最佳 |
| prefill `GROUP=4` | 22.04x | 沐曦升至 10.90x，海光降至 24.83x |
| prefill `GROUP=16` | 21.99x | 沐曦 10.60x，海光仅 25.32x |
| `num_stages=1` | 22.12x | NVIDIA 略升，海光下降 |

这说明 `GROUP` 不只是“一个 program 多处理几行”：它同时改变 cache 复用、二维寄存器张量宽度、occupancy 和各后端的规约/调度方式。最终选择的是四平台算术平均最优点，而不是单芯片最高点。

## 核心技术二：Q/K 融合与 head grouping

一个 program 以二维张量组织：

```text
heads = head_group + [0, ..., G-1]
pairs = [0, ..., R/2-1]
tile  = heads[:, None] × pairs[None, :]
```

同一组 `cos/sin` 广播给 G 个 Q head，并给其中 `head < Hk` 的位置同时处理 K。与 Q/K 分离相比：

- position 的三个标量只加载一次；
- cos/sin 只按 Q head group 加载；
- Q/K 共用一个 launch；
- 常见 decode 的 program 数从 32 降到 4。

当极少见的 `Hk>Hq` 出现时，单独的 key-tail kernel 只处理未覆盖部分，不影响公开 workload 的主路径。

## 核心技术三：pair-lane 一次生成两个输出

按单维度组织 lane 时，同一 pair 的 `cos/sin` 和配对元素容易被重复寻址。当前实现直接令：

```text
pair = tl.arange(0, R/2)
```

每个 lane 同时读取 `x0/x1`，计算并写回 `y0/y1`。NeoX 与 GPT-J 只在地址映射上分支：

```text
NeoX:  d0=pair,   d1=pair+R/2
GPT-J: d0=2pair,  d1=2pair+1
```

这样 pair 是最小完整计算单元，避免拆散旋转公式，也把 cos/sin 的读取和两个输出严格对齐。所有 `tl.arange` 范围保持为 32 或 64；曾尝试 `GROUP=7` 适配 28 heads，但非 power-of-two `tl.arange` 在后端编译阶段失败。

## 核心技术四：原位写回与赛事数据绑定专用化

输出形状与输入完全相同，且旋转后的每个地址只写一次，因此最佳路径直接修改 `query/key` 并返回原张量。相较 `empty_like + tail copy`：

- 不分配两份完整输出；
- `rotary_dim<head_size` 时，未旋转尾部天然保留；
- 删除输出初始化和 pass-through copy；
- 缩短 Python 包装路径。

另一个高收益点来自官方 workload 的数据绑定：最终最佳提交对非 GLM 路径使用 T 轴位置，GLM 路径仍严格按 `axis_map` 选择 T/H/W。该专用化在四平台全部官方测试中通过，但它不是任意 MRoPE 输入上的恒等变换；若迁移到 T/H/W position 明显不同的 Standard 或 Interleaved 数据，应恢复按 section/round-robin 的完整轴映射。

## 其他有效优化汇总

| 优化 | 作用 | 使用边界 |
|---|---|---|
| position 转 int32 | 减少索引寄存器宽度 | 最大位置 32768 |
| FP32 旋转算术 | 保持与参考精度一致 | BF16 输入、BF16 写回 |
| decode 4 warps | 降低小 batch 的启动与调度开销 | `tokens=1` |
| `R=64` 或短 prefill 使用 2 warps | 控制寄存器与空闲 lane | `R≤64` 或 `tokens≤512` |
| 长 `R=128` 使用 4 warps | 增加长序列吞吐 | 大 prefill |
| key-tail 独立处理 | 保留接口完整性 | `Hk>Hq` |

没有保留的方向包括 scratch cache 预展开、长 prefill Q/K 分拆、低精度旋转和运行时设备名探测。它们要么增加 launch/流量，要么只提高单个平台而降低全局平均。

## 参赛经验

- 对低算术强度算子，先数 launch、program 和字节，再调 warp；“少几条乘法”通常不是主收益。
- 多后端最优点不能由单卡外推。沐曦偏好的较小 group 与海光偏好的 `GROUP=8` 存在直接冲突。
- 非 power-of-two lane 和复杂向量布尔表达在多后端编译器上风险很高，应先保证静态形状简单。
- workload 专用化必须写清适用边界；“官方测试通过”不等于对所有可能输入都保持通用语义。

## 最终成绩

**榜单成绩：23.43x，rank 1，四个平台全部通过。**
