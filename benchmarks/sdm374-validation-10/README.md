# SDM374 · 10 道 TSPLIB 验证题

[逐题对比](paired.csv) · [长度、Gap 和耗时](comparison.csv) · [配对统计与文件校验值](summary.json) · [各视图长度与选择](view_selection.json)

| 配置 | 平均 Gap | 对 CSV Aug8 胜／平／负 | 秒/题 | 官方格式路线 |
| --- | ---: | ---: | ---: | --- |
| CSV Greedy | 5.614224% | 0／1／9 | — | — |
| CSV Aug8 | 4.531506% | — | — | — |
| 课程 LEHD，逐步融合 | 7.180071% | 0／1／9 | 0.647 | [JSON](lehd_fused_tours.json) |
| LEHD，独立八视图 | 4.391149% | 4／3／3 | 0.537 | [JSON](lehd_aug8_tours.json) |
| D24-W128，独立八视图 | 2.478979% | 7／1／2 | 1.809 | [JSON](d24_tours.json) |
| D24-W128 加几何校准头，独立八视图 | **2.457300%** | **7／1／2** | 1.960 | [JSON](d24_scale_tours.json) |

验证集包含 55 至 251 城，覆盖 EUC_2D、GEO 和 EXPLICIT。CSV 未标明参考解所用的模型，表中将其与实际运行的两个 LEHD 配置分别列出。计时为 RTX 4090 预热后逐题推理均值，含动作重放，离线评分另计。

网络仅接收老师给的二维坐标。几何校准头在逐城生成时调整下一城分数。独立八视图各自生成完整路线，用官方整数距离矩阵计算闭环长度，保留最短原始输出，平局取首个视图。重建次数为零。所有配置均通过官方十题合法性检查。平均 Gap 为十个未舍入逐题百分比的算术平均。

## 用原版评分器复核

在仓库根目录运行。将课程给出的 `evaluate.py`、`inputs_xy.npz`、`distances.npz` 和 `reference.csv` 放在同一目录。仓库不包含这些课程文件。仅用官方评分器检查一份路线时，只需 Python 和 NumPy。

```bash
data=datasets/sdm374-validation-10/TSPLIB_validation_10_SDM374
bench=benchmarks/sdm374-validation-10
python "$data/evaluate.py" "$bench/d24_scale_tours.json"
```

要重新检查全部模型的动作和择优过程，使用下列命令。结果写入独立文件夹。原始动作采用零基编号，交给评分器的路线采用一基编号，每座城市只出现一次。`view0` 代表独立八视图中的原始方向，不另测时。

```bash
python -m pip install -r tsp_neural/requirements-inference.txt
out=outputs/validation10-replay
mkdir -p "$out/raw"
cp "$bench"/raw/*.json "$out/raw/"
python score_validation10.py --data "$data" --output "$out"
```

## 重新推理

下列命令在本地准备固定版本的公开权重和代码，并只复制本组已选中的 [900 步校准头](calibration/weights/scale-0900.pt)。[选模记录](calibration/selection.json) 也保留训练对照组的哈希，路径已改为相对路径。普通校准头未参与本次评测。

```bash
root=outputs/validation10-assets
python -m tsp_neural.released fetch --assets "$root"
python -m tsp_neural.deep_decoder --assets "$root/checkpoints/tsp-neural-research/deep" --models deep-d24-w128
mkdir -p "$root/code/ttpl-d9687fc/lehd/TSP" "$root/checkpoints/lehd/tsp100" "$root/outputs/tsp-d24-scale-v1"
cp "$root"/ttpl/lehd/TSP/*.py "$root/code/ttpl-d9687fc/lehd/TSP/"
cp "$root/ttpl/lehd/TSP/checkpoint-150.pt" "$root/checkpoints/lehd/tsp100/"
cp -R "$bench/calibration/." "$root/outputs/tsp-d24-scale-v1/"
python run_validation10.py --root "$root" --inputs "$data/inputs_xy.npz" --output outputs/validation10-fresh/raw --device cuda
python score_validation10.py --data "$data" --output outputs/validation10-fresh
```

在 CPU 上将 `--device cuda` 改为 `--device cpu`。设备或 PyTorch 版本变化可能导致逐步解码结果不同。可直接重放本次保存的 [原始动作](raw/) 复核表中数字。

本次使用 [Efficient Decoder Scaling 的 D24-W128](https://github.com/CIAM-Group/Efficient-Decoder-Scaling/tree/fbd29a492c7cfaea69fe0a7e9682022f979c4c3c) 和 [TTPL 的 LEHD](https://github.com/CIAM-Group/TTPL/tree/d9687fc310080a0dc67fe2a646440161d11ed025/TTPL/lehd/TSP)。[推理脚本](../../run_validation10.py) 和 [评分脚本](../../score_validation10.py) 分开执行。单独的 [Transformer 入口](../../submit_transformer.py) 默认使用原版 D24，校准头通过 `--adapter` 显式加载。
