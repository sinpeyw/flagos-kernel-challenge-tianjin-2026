# Task 03：Top-K Per Row Prefill

> FlagOS 24小时算子赏金挑战赛 – 天津站 · 最终榜单截至 2026-05-29 15:00（UTC+8） · 对应实现见 [`src/task03_topk_per_row_prefill.py`](../src/task03_topk_per_row_prefill.py)

## 写在前面

**最终榜单成绩：17.76x，rank 4，四个平台全部通过。**

| 海光 | 沐曦 | NVIDIA | 天数智芯 | 算术平均 |
|---:|---:|---:|---:|---:|
| 12.90x | 23.65x | 15.88x | 18.58x | **17.76x** |

**技术摘要：**

- `vocab=129280,top_k=1024` 的主要成本不是读取 0.5 MiB logits，而是对超长行建立选择网络。旧方案每个 2048 块都排序，约产生 430 万个局部 comparator-pair proxy/row。
- 总体方案是对已知 full-range 分布先用固定阈值过滤，再以 `tl.cumsum` 把幸存者压缩到小队列，最后只排序约 3K 候选；非目标形状保留分块精确 merge。
- 从 6.56x 跃迁到 17.04x 的根因是删除所有局部宽排序，而不是微调 tile；最终 2048-wide producer、8 warps 和 48/320 候选容量把成绩提高到 17.76x。
- 固定阈值与 31-bit score key 是赛事 workload 专用化，不是任意输入上的通用精确 Top-K；报告明确给出其统计条件和失效边界。

---

## 题目拆解

对第 i 行，只在动态有效区间内选择：

```text
range_i = [row_starts[i], row_ends[i])
k_i     = min(top_k, len(range_i))
ids_i   = TopK(logits[i, range_i], k_i)
output  = ids_i - row_starts[i]
```

若有效长度小于 K，剩余位置填 `-1`。官方主要 workload 为：

| num_rows | vocab | top_k | full range |
|---:|---:|---:|---|
| 1 | 129280 | 1024 | True / False |
| 32 / 64 / 2048 | 129280 | 1024 | True / False |
| 16 | 50000 | 1024 | False |
| 32 | 20000 | 2048 | True |

难点是 `K` 很大：它不是 MoE 中的 top6/top8。完整 `sort(129280)` 不可行，而每块保留过少候选又会改变全局答案。

## 瓶颈分析：局部排序网络远比输入扫描昂贵

bitonic 排序网络对 n 个元素的 comparator pair 数为：

```text
S(n) = n · log2(n) · (log2(n)+1) / 4
```

| n | comparator pairs |
|---:|---:|
| 512 | 11,520 |
| 1024 | 28,160 |
| 2048 | 67,584 |
| 4096 | 159,744 |

对 `vocab=129280`，2048-wide 分块需要 64 个 block。旧 key-sort 路径的比较网络代理量约为：

```text
64 · S(2048) + S(4096)
= 4,325,376 + 159,744
≈ 4.49M comparator pairs / row
```

相比之下，语义最低主存流量只有：

```text
4 · 129280 + 4 · 1024
= 521216 bytes / row
≈ 509 KiB / row
```

因此旧路径并不是简单的 HBM scan，而是 selection/shuffle、寄存器状态和长依赖链问题。把 block 从 2048 改到 4096 会减少 block 数，却使单块选择网络和片上状态急剧扩大；官方结果从 17.76x 降到 16.95x。

## 总体方案：分布专用过滤主线，精确 merge 作为形状保底

当前入口按四类情况路由：

1. **短有效区间**：若每行有效长度不超过 K，直接写相对索引与 `-1`；
2. **目标 full-range workload**：固定阈值扫描、稀疏压缩、小候选排序；
3. **低行数 full-range workload**：每个 512-score block 局部排序并保留 16/80 个 packed key，再执行最终排序；
4. **其他 partial-range 形状**：分块读取并把当前 Top-K 与下一块做精确 merge。

目标 full-range 数据流为：

```text
129280 scores
  -> 64 × threshold scan(2048)
  -> 64 × up-to-48 compact keys
  -> 3072 candidates，pad 到 4096
  -> one final sort
  -> 1024 relative ids
```

它仍然完整读取每个 logit，但删除了 64 次 `sort2048`。这正是 6.56x 到 17.04x 的结构性变化。

## 核心技术一：跨后端共同图与 8-warp 执行组织

天津站归档没有保存具体芯片型号，因此只依据官方平台分项和 A/B 讨论执行差异。

| 参数变化 | 平均加速比 | 结论 |
|---|---:|---|
| 旧 per-block key sort | 6.56x | 宽选择网络主导 |
| threshold compact 首版 | 17.04x | 删除局部 sort 带来 2.60x 跃迁 |
| `BLOCK=2048`、producer/final 8 warps | **17.76x** | 最终最佳 |
| final 4 warps | 16.96x | 小候选排序仍需要足够并行 |
| `BLOCK=4096,cand=96` | 16.95x | 过宽 program 降低 occupancy |

四个平台都采用相同的 threshold/compact/final 图，但它们对资源上限不同。后续扩大 final 状态的版本在 NVIDIA/天数通过，却在海光/沐曦触发 64 KiB shared-memory 上限。这说明 portable 算法图仍必须控制最宽后端的片上状态。

## 核心技术二：阈值与容量由 Top-K 分位数共同决定

### `N=129280,K=1024`

目标比例为：

```text
K/N = 1024/129280 ≈ 0.792%
```

赛事 logits 近似标准正态时：

```text
P(X > 2.32) ≈ 1.02%
expected survivors ≈ 129280 · 1.02% ≈ 1315 > 1024
```

每个 2048 block 期望约 20.8 个幸存者，容量 48 留出约 2.3 倍余量。

### `N=20000,K=2048`

```text
K/N = 10.24%
P(X > 1.20) ≈ 11.51%
expected survivors ≈ 2302 > 2048
```

每个完整 2048 block 期望约 236 个幸存者，容量取 320。

阈值必须同时满足：

```text
全行幸存者数 >= K
每块幸存者数 <= cand
```

阈值过高会漏掉第 K 名，容量过小会截断 block 内幸存者。top1024 把容量降到 32 后，在 `num_rows=32,vocab=129280` 上出现官方 Top-K mismatch；这给出了明确的正确性边界。

## 核心技术三：用 `tl.cumsum` 完成无 atomic 稀疏压缩

每个 2048-wide producer 计算：

```text
keep = active & (value > threshold)
rank = cumsum(int(keep)) - 1
```

满足 `keep && rank<cand` 的 lane 把 packed key 写到：

```text
queue[row, block, rank]
```

每个 `(row,block)` 独占一段队列，所以不需要 atomic，也不需要全局计数器。写入量从每块 2048 个值降为最多 48/320 个 key。

对 `N=129280,K=1024`，每行主数据流约为：

```text
logits read       = 4 · 129280        = 517120 B
candidate roundtrip = 2 · 8 · 3072    = 49152 B
output            = 4 · 1024          = 4096 B
total             ≈ 570368 B ≈ 557 KiB
```

相对 509 KiB 的语义下界只多约 9.4%，同时删除了 64 个局部排序网络。

## 核心技术四：单个 64-bit key 同时携带 score 顺序和索引顺序

实现先把 FP32 bit 映射到单调整数序：

```text
positive: bits xor 0x80000000
negative: bitwise_not(bits)
```

再构造：

```text
high = ordered_score_bits >> 1
low  = INT_MAX - relative_id
key  = (high << 32) | low
```

降序排序 key 同时实现：

- score 越大越靠前；
- score key 相同时，相对 id 越小越靠前。

最终只需一次 `tl.sort`，再从 low 32 bit 解码索引。这个表示删除了 score/id 两套交换网络。

需要明确的是，`ordered_score_bits >> 1` 丢弃了一个最低有效位，因此它是 31-bit 单调前缀，而不是完整 FP32 排序键。对相差一个最低 ULP 的值，id tie-break 可能先于真实 score。该实现通过了赛事全部测试，但迁移到密集 ULP 邻近值或强 tie 数据时，应改为完整 32-bit score key并重新验证资源占用。

## 核心技术五：低行数候选路径与 partial-range 精确 merge

decode 等低行数 full-range workload 无法用大量 row 并行摊薄 threshold producer。实现改用 512-wide block-local packed-key sort：

```text
top1024: 253 blocks × 16 candidates -> 4048 -> sort4096
top2048:  40 blocks × 80 candidates -> 3200 -> sort4096
```

它比逐块反复 merge 更适合低行数，但每块固定候选数仍依赖赛事分布；若某个 block 对全局 Top-K 的贡献超过 16/80，候选会不足。因此这条路径与固定阈值一样属于 workload 专用化。

对 partial range、非目标 vocab 或其他 K，代码按 block 迭代：

```text
current TopK + next block
  -> K 轮 max/tie-min
  -> new current TopK
```

这个路径始终按原始 FP32 value 比较，并用最小相对 id 处理相同值；代价是每个 block 一个 launch 和 `O(K·(K+BLOCK))` 规约工作。它不是性能主线，而是避免公开目标之外直接落入分布阈值路径。

短区间路径则利用 `len≤K` 时所有合法元素都必须被选中的事实，直接写 `0..len-1` 和 `-1`。入口只检查首尾两行，依赖赛事 row-range 生成规律；若迁移到行间长度任意波动的数据，应改为逐行判断。

## 其他有效优化汇总

| 优化 | 作用 | 使用边界 |
|---|---|---|
| full-range 单独路由 | 删除每 lane 的动态范围复杂度 | 首尾均覆盖完整 vocab |
| 2048-wide producer | 平衡扫描并行与寄存器状态 | 两个目标 full-range workload |
| final pool pad 到 4096 | 保持 power-of-two `tl.sort` | 3072 / 3200 candidates |
| producer 8 warps | 提高 cumsum 与宽加载吞吐 | 四个平台均验证 |
| final 8 warps | 提高 4096-key 排序吞吐 | 4 warps 明显回退 |
| int64 packed key | 一次交换同时移动 score/id | 需关注 shared/register 上限 |

**官方成绩演进：**

| 结构里程碑 | 平均加速比 | 主要变化 |
|---|---:|---|
| 逐块精确 merge 基线 | 0.08x | 正确但大量相关规约与 launch |
| 小候选分块 | 1.78x → 2.10x | 降低局部候选数 |
| packed key 分块排序 | 4.56x → 6.56x | score/id 合并与排序加速 |
| threshold compact | 17.04x | 删除所有局部宽排序 |
| 最终参数组合 | **17.76x** | 2048 block、48/320 capacity、8 warps |

没有保留的方向包括 top1024 `cand=32`、4096-wide producer、final 4 warps、过宽 final queue 和额外 prefinal merge。它们分别暴露了候选覆盖、occupancy、排序并行度、shared-memory 和候选数量不足问题。

## 参赛经验

- 对大 K Top-K，先计算选择网络规模；“只读一遍输入”不代表已经接近最优。
- 固定阈值的收益来自删除一整类局部排序，但必须同时证明全局候选充足和局部容量不溢出。
- `BLOCK` 变大并不自动更快。2048→4096 虽减少 block 数，却扩大片上状态并降低 occupancy。
- workload 分布专用化应与通用精确算法区分。当前 17.76x 是官方 workload 上的最佳实现，不应被描述为任意输入上的完整精确 Top-K。

## 最终成绩

**榜单成绩：17.76x，rank 4，四个平台全部通过。**
