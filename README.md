# FlagOS Kernel Challenge Tianjin 2026

本仓库开源[**FlagOS 24小时算子赏金挑战赛 – 天津站**](https://kernelgen.flagos.io/challenge?lang=zh)三道赛题的最终实现及优化报告。代码基于 PyTorch 与 Triton 3.5，面向 NVIDIA、天数智芯、海光和沐曦四类加速器后端优化。

## 最终官方榜单成绩

| 题目 | 排名 | 平均加速比 | 海光 | 沐曦 | NVIDIA | 天数智芯 |
|---|---:|---:|---:|---:|---:|---:|
| MRoPE Fused | **1** | **23.43x** | 33.50x | 7.60x | 31.65x | 20.99x |
| TopK SoftPlus Sqrt | **15** | **7.25x** | 6.03x | 4.73x | 10.43x | 7.82x |
| Top-K Per Row Prefill | **4** | **17.76x** | 12.90x | 23.65x | 15.88x | 18.58x |

## 赛题简介

- **MRoPE Fused**：融合多模态旋转位置编码，同时处理 Query 与 Key，覆盖 Qwen2-VL、Qwen3-VL 和 GLM-4V 的连续分段、交错与 `axis_map` 映射。
- **TopK SoftPlus Sqrt**：面向 DeepSeek-V3/V4 MoE 路由，将 `softplus + sqrt` 评分、偏置 Top-K、可选归一化和 hash routing 融合为少量 Triton kernel。
- **Top-K Per Row Prefill**：面向 DeepSeek V4 稀疏注意力 prefill，在每行动态有效区间内从最多 129,280 个 logit 中选择 Top-K，并返回相对索引。

## 官方评测平台

| 平台 | 官方页面名称 | API 标识 |
|---|---|---|
| NVIDIA | NVIDIA | `nvidia` |
| 天数智芯 | Iluvatar CoreX | `tianShu` |
| 海光 | Hygon | `hygon` |
| 沐曦 | Metax | `metax` |

天津站归档只保留了平台名称，没有保存可复核的具体芯片型号与运行时版本，因此本仓库不对硬件型号作推断。

## 最终代码

| 题目 | 文件 | 说明 |
|---|---|---|
| Task 01 | [`src/task01_mrope_fused.py`](src/task01_mrope_fused.py) | 分组 Q/K 融合、pair-lane 旋转与原位写回 |
| Task 02 | [`src/task02_topk_softplus_sqrt.py`](src/task02_topk_softplus_sqrt.py) | 单调性裁剪、分批行处理与 hash routing |
| Task 03 | [`src/task03_topk_per_row_prefill.py`](src/task03_topk_per_row_prefill.py) | 阈值压缩、小候选排序与精确保底路径 |

## 技术报告

- [Task 01：Q/K 融合、pair-lane 旋转与跨后端分组](reports/task01_mrope_fused.md)
- [Task 02：单调性裁剪、重复规约与批量行映射](reports/task02_topk_softplus_sqrt.md)
- [Task 03：固定阈值、稀疏压缩与小候选精排](reports/task03_topk_per_row_prefill.md)

## 使用

代码沿用赛事要求的函数签名，并依赖赛事版 PyTorch 与 Triton 3.5。三个入口分别为：

```python
mrope(...)
topk_softplus_sqrt(...)
top_k_per_row_prefill(...)
```

Task 01 和 Task 03 包含针对赛事公开 workload 与评测分布的专用路径；迁移到不同形状或数据分布前，请先阅读对应报告中的适用边界。

## 相关项目

- [Triton](https://triton-lang.org/)
- [FlagTree](https://github.com/flagos-ai/FlagTree)
- [FlagTree User Guide](https://docs.flagos.io/projects/FlagTree/en/latest/user_guide/user-guide.html)

## License

本仓库采用 [MIT License](LICENSE)，可自由使用、复制、修改和分发；再分发时需保留版权与许可声明。
