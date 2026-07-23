# Task 02：TopK SoftPlus Sqrt

> FlagOS 24小时算子赏金挑战赛 – 天津站 · 最终榜单截至 2026-05-29 15:00（UTC+8） · 对应实现见 [`src/task02_topk_softplus_sqrt.py`](../src/task02_topk_softplus_sqrt.py)

## 写在前面

**最终榜单成绩：7.25x，rank 15，四个平台全部通过。**

| 海光 | 沐曦 | NVIDIA | 天数智芯 | 算术平均 |
|---:|---:|---:|---:|---:|
| 6.03x | 4.73x | 10.43x | 7.82x | **7.25x** |

**技术摘要：**

- 该算子不是普通逐元素融合：带 bias 的标准路由需要对 256/512 个 expert 计算 `sqrt(softplus(x))`，再执行 6/8 轮全行 max 与确定性索引选择；主瓶颈是特殊函数、重复规约依赖和小 batch 启动，而不是 HBM 峰值。
- 总体方案是先按 hash、无 bias、带 bias 且是否归一化拆成语义不同的路径，再分别删除不必要的全行变换、二次 gather 和 program。
- 最主要的收益来自无 bias 路径的单调性裁剪、`max-bias` 原值恢复、长 batch 的多行合并，以及手工 `max + tie-min` 的稳定选择。

---

## 题目拆解

定义：

```text
f(x) = sqrt(softplus(x))
     = sqrt(log(1 + exp(x)))
```

标准路由先根据 `f(x)+bias` 选择 K 个 expert，再收集未加 bias 的 `f(x)` 作为权重：

```text
select_score = f(logit) + correction_bias
ids          = topk(select_score, K)
weights      = gather(f(logit), ids)
weights      = normalize(weights) · routed_scaling_factor
```

hash routing 不执行 Top-K，而是通过 `tid2eid[input_id]` 直接得到 expert id，只需计算被选中 K 项的权重。

官方 workload 覆盖：

| 参数 | 范围 |
|---|---|
| tokens | 1 / 32 / 128 / 512 / 1024 / 4096 |
| experts | 256 / 512 |
| top-k | 6 / 8 |
| bias | 有 / 无 |
| renormalize | True / False |
| routing | standard / hash |

## 瓶颈分析：标准 bias 路径由特殊函数和 K 轮规约主导

对每行 `E` 个 expert、选择 `K` 项，带 bias 路径至少包含：

```text
E 次 softplus + sqrt
K 次长度 E 的 max reduction
K 次长度 E 的 tie-min reduction
K 次输出收集
```

因此其选择工作量是 `O(EK)`，而且第 `j+1` 轮依赖第 `j` 轮选出的索引，无法简单展开为彼此独立的并行批次。

若输入为 BF16、bias 为 FP32，每行显式全局流量近似为：

```text
B_row ≈ 2E + 4E + 12K
```

其中 `12K` 是 FP32 权重、int32 expert id 和 int32 token-expert id 三路输出。对 `E=256,K=6` 仅约 1.6 KiB；这个工作集很小，通常可被 cache 覆盖。即使完全消除一部分 HBM 流量，仍无法删除 `exp/log/sqrt` 和 12 次相关规约。因此该算子的主要优化对象是指令与规约图，而不是单纯提高内存带宽。

hash 路径完全不同：

```text
F_hash, B_hash = O(K)
```

它不应与 `O(EK)` 的标准路径共用一个宽 kernel。

## 总体方案：按数学语义拆路，再压缩每条路径的工作集合

入口把执行分成四类：

1. **hash routing**：只读取 K 个指定 expert；
2. **无 bias**：在原始 logits 上选择，再只对 K 个 winner 计算 `f(x)`；
3. **带 bias、无需归一化**：全行变换和选择后立即写出；
4. **带 bias、需要归一化**：保留 K 个权重，求和后一次写出。

对最常见的 `topk=6,bias=True,renormalize=True`，再按 token 数选择单行或多行 program。整体目标不是建立一个覆盖所有情况的巨型 kernel，而是让每条路径只承担其数学上不可避免的工作。

## 核心技术一：跨后端规约宽度与 portable 路由

天津站四个平台均接受标准 Triton 3.5，但同一个 row kernel 的最佳 warp 数不同。最终代码没有保留设备名探测，而是使用由形状决定的 portable 配置：

| 路径 | program 组织 | warps |
|---|---|---:|
| hash | 1 row/program | 1 |
| topk6，小 batch | 1 row/program | 8 |
| topk6，长 batch | 4/8/32 rows/program | 8 |
| topk6，无 bias | 1 row/program | 4 |
| 通用 256/512 expert | 1 row/program | 4 / 8 |

设备名/HIP 探测版本只得到 7.03x，低于 7.25x。原因既包括识别信号不可靠，也包括 Python 热路径查询开销。对只有 256/512 个元素的短算子，包装层开销本身就不可忽略。

## 核心技术二：利用严格单调性，把全行特殊函数缩到 K 项

无 bias 时，选择依据只有 `f(x)`。其导数为：

```text
f'(x) = sigmoid(x) / (2 · sqrt(softplus(x))) > 0
```

所以：

```text
topk(f(x)) = topk(x)
```

实现直接在 logits 上执行 K 轮选择，仅对 K 个 winner 计算 `softplus + sqrt`。特殊函数数量从 `E` 降到 `K`：

```text
E=256,K=6: 256 -> 6，减少约 97.7%
E=512,K=8: 512 -> 8，减少约 98.4%
```

这个变换是精确的单调等价，不依赖输入分布。它不能用于带 bias 路径，因为通常不存在：

```text
topk(f(x)+b) = topk(x+b)
```

## 核心技术三：用 `max-bias` 恢复原权重，删除二次变换

带 bias 的第 j 轮规约返回：

```text
mv  = max_i(f(x_i) + b_i)
idx = argmax_i(...)
```

选中项的原始权重可直接恢复：

```text
weight = mv - b_idx
```

因此无需重新读取 `x_idx` 并再算一次 `softplus + sqrt`，也无需保留整行 `f(x)` 的独立副本。这个变化把平均分从 6.26x 提升到 6.67x，并且四个平台同时改善。

浮点上，`(f+b)-b` 与直接 gather `f` 可能有最后几位舍入差异；官方四平台正确性测试全部通过。

## 核心技术四：多行合并，把长 batch 的 program 数压到 1/32

对 `topk=6,E=256` 的长 batch，bias 向量在所有 token 间共享。实现让一个 program 同时处理 BM 行：

```text
rows[:, None] × experts[None, :]
```

最终映射为：

| tokens | BM | program 数 |
|---:|---:|---:|
| 128–512 | 4 | `tokens/4` |
| 1024 | 8 | 128 |
| 4096 | 32 | 128 |

收益来自：

- launch 后的 program 数最多减少 32 倍；
- bias 向量在 BM 行间广播和复用；
- K 轮规约同时推进多行；
- 输出地址仍由每行独占，不需要 atomic。

BM 不能继续无限增大。寄存器状态约按 `BM·E` 扩张，过宽二维 tile 会降低 occupancy，甚至让后端编译器产生不利的 spill。最终的 4/8/32 是提交结果逐级验证得到的分段配置。

## 核心技术五：手工 `max + tie-min` 与紧凑标量输出

每轮选择显式执行：

```text
mv  = max(choose)
idx = min(where(choose == mv, expert_id, INT_MAX))
choose[idx] = -inf
```

它把 tie-break 定义为相同 score 时选择较小 expert id，并让四个平台使用相同的顺序语义。`topk=6/8` 的 winner 直接保存在标量或很小的寄存器向量中，归一化完成后一次写出。

官方 A/B 中，`tl.max(return_indices=True)` 的精确版本只有 6.93x；手工 max 与 tie-min 更快。两阶段 128+128 exact merge 只有 6.56x，说明对 `E=256`，额外 producer、scratch 和 merge 的成本高于缩窄单次规约的收益。

## 其他有效优化汇总

| 优化 | 作用 | 使用边界 |
|---|---|---|
| `x>20` 时 softplus 直接取 x | 避免无意义的 exp/log | FP32 数值稳定 |
| `renormalize=False` 编译期分支 | 删除分母累加与除法 | 非归一化 workload |
| `scale==1` 编译期分支 | 删除乘法 | 默认缩放 |
| hash 单行 kernel | 避免读取未选 expert | `input_ids/tid2eid` 同时存在 |
| `num_stages=1` | 控制小 row kernel 的状态 | 无深流水需求 |
| 输出 `tei=row*K+k` 直接生成 | 删除额外 arange kernel | 所有路径 |

**官方成绩演进：**

| 结构里程碑 | 平均加速比 | 主要变化 |
|---|---:|---|
| 首个全功能融合版本 | 5.91x | 标准、无 bias 与 hash 路径可运行 |
| 标量/寄存器专用路径 | 6.26x | topk6/8 展开与输出压缩 |
| `max-bias` 原值恢复 | 6.67x | 删除 winner 二次特殊函数 |
| 多行 BM 结构迭代 | 6.89x → 6.96x → 7.19x | 长 batch program 合并 |
| 最终组合 | **7.25x** | 4/8/32 行映射与安全精确主线 |

没有保留的方向包括近似 prescreen16/32、近似 direct-top6、hash BM2、两阶段 128+128 merge 和设备名专用路由。近似选择会在 bias 造成的相邻候选处改变 expert id；两个版本直接出现全平台索引错误。即便某些近似 prescreen 通过，其 6.32–6.59x 也低于精确主线。

## 参赛经验

- 先按数学语义拆分路径。hash、无 bias 和带 bias 的复杂度不同，不应追求一个统一宽 kernel。
- 严格单调性可以安全删除大量特殊函数；近似单调函数与 bias 组合则不能保证 Top-K 顺序。
- 小 E、小 K 算子往往受规约依赖和包装开销限制，HBM 字节数不是充分的瓶颈解释。
- 多后端优化要保留最简单的静态控制流；非 power-of-two `tl.arange` 和近似候选筛选均出现过跨平台失败。

## 最终成绩

**榜单成绩：7.25x，rank 15，四个平台全部通过。**
