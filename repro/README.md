# Project 2 性能优先版复现

提交包包含源码、原始合成训练标签、训练与验证划分、运行环境锁、评测检查点，以及可逐位重训的检查点。训练从随机初始化开始。区域第二阶段会读取本次训练生成的第一阶段检查点。

## 一条命令重训

解压后进入包含 `test_tsp.py` 的目录。在课程服务器的 `/nfs1` 下运行，给新输出目录换一个未使用的路径。

```bash
/opt/conda/bin/python -B repro/retrain.py \
  --region-deps /nfs1/conda/envs/project2-milp \
  --output /nfs1/outputs/neural-tsp/teacher-retrain
```

入口先验证所有训练资产的 SHA-256，再检查 Python、PyTorch、CUDA、cuDNN、NumPy 和 SciPy 版本。训练结束后会将三个模型的每个参数张量与发布的可复训权重按字节比较。三个 `bitwise_match` 均为 `true` 时，`reproduction.json` 中会同时给出相同的参考和重训哈希。

课程环境使用 Linux x86-64、Python 3.8.13、PyTorch `1.13.0a0+08820cb`、CUDA 11.7 和 cuDNN 8.4.1。实测 GPU 为 RTX 4090，驱动为 570.144。静态阶段沿用 NumPy 1.22.4 和 SciPy 1.6.3，区域阶段沿用 NumPy 1.24.4 和 SciPy 1.10.1。若课程环境缺少区域阶段的依赖目录，可以为提交包另建一个目录安装。

```bash
/opt/conda/bin/python -m pip install --no-cache-dir --require-hashes --no-deps \
  --only-binary=:all: --target /nfs1/conda/envs/project2-repro-region \
  -r repro/requirements-region.txt
```

在 Linux x86-64 的另一台 NVIDIA GPU 机器上，可以使用附带的 Dockerfile 安装匹配版本。逐位验收以实际运行生成的 `reproduction.json` 为准。

```bash
docker build --platform linux/amd64 -t project2-repro -f repro/Dockerfile repro
docker run --rm --gpus all -v "$PWD:/project2" -w /project2 project2-repro \
  /opt/conda/bin/python -B repro/retrain.py \
  --region-deps /opt/project2-region-deps --output /project2/teacher-retrain
```

## 冻结的训练配置

| 阶段 | 冻结数据 | 训练轮数 | 发布权重来自 | 优化种子 |
|---|---|---:|---:|---:|
| 静态边打分 | 128 个训练实例，12 个原验证实例 | 4 | 第 1 轮 | 0 |
| 区域模型初训 | 33 个训练实例，8 个验证实例 | 12 | 第 1 轮 | 0 |
| 区域模型继续训练 | 原有 33 个和新增 8 个训练实例，另外 8 个验证实例 | 16 | 第 4 轮 | 0 |

各阶段按原文件名排序读取训练样本，用固定的 NumPy PCG64 种子打乱。静态阶段前两轮使用不超过 500 城市的实例，后两轮使用全部实例。所有阶段沿用 AdamW 和学习率 0.0003。复训关闭 TF32，启用 PyTorch 的确定性算法和固定的 cuBLAS 工作区设置，并记录选定轮次。静态模型的整数度数计数在确定性 CUDA 训练时由 CPU 执行，这是课程版 PyTorch 支持确定性运算所需的处理。

历史静态验证会限时调用 LKH，冻结入口直接复现当时选中的第 1 轮权重，避免机器负载改变选轮。区域阶段仍计算验证指标，并保留原先选中的轮次。重新生成搜索标签受 LKH、GA-EAX、NeuroLKH 和局部求解的墙钟时限影响，因此提交包保存并校验当时使用的每一份原始标签。训练代码中的 `prepare` 入口可用于生成另一批标签。

## 权重与评测

- `repro/assets/checkpoints/evaluated/` 保存实际评测用的原始 `static.pt` 和 `region.pt`，及区域初训检查点。原有评测结果对应这组原始权重。
- `repro/assets/checkpoints/reproducible/` 保存确定性复训的验收权重。区域初训、最终区域权重均与原始训练的张量逐位相同。原静态训练使用了 CUDA 并行累加，同种子重训仍会产生舍入差异。确定性静态权重与原静态权重的最大参数绝对差为 `6.74277544e-7`。
- `repro/recipe.json` 锁定训练参数及千城评测配置。原评测运行的汇总、文件哈希及分片参数在 `repro/assets/benchmark/iridia-new100/`。重新运行限时搜索时，机器负载可能影响逐题路线结果。

在最新的 IRIDIA 100 道千城题上检查了两个静态权重。100 道题的神经初始化回路边集一致。以原评测保存的最终回路作为相同状态，100 道题中每个城市获得的候选邻居集合也一致。

## 训练数据来源

提交包中的训练数据来自项目的合成生成器。静态阶段使用 `--sizes 100 200 500 1000 --examples 128 --validation 12 --teacher-runs 2 --label-seconds .35`，训练实例种子为 0 至 127，验证实例为 1000000000 至 1000000011。

区域数据按文件名记录生成种子。初训以 621000、621100、621200、621300、621400、621500 为批次起点生成，保留当时成功完成的 33 份标签。初训验证使用 622100–622103 和 622200–622203。继续训练使用 624000–624007 候选挖掘数据，验证使用 625000–625007。

| 数据 | 城市规模 | 父求解器种子数 | 父求解／局部／合并秒数 | 区域数 |
|---|---|---:|---|---:|
| 区域初训 | 160、1000 | 2 | 4／0.7／6 | 12 |
| 区域初训验证 | 1000 | 2 | 4／1／6 | 12 |
| 区域继续训练和验证 | 160、1000 | 1 | 3／0.6／4 | 12 |

依赖说明和确定性限制见官方文档。[NVIDIA PyTorch 22.07](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel_22-07.html) · [PyTorch 可重复性](https://docs.pytorch.org/docs/stable/notes/randomness.html)
