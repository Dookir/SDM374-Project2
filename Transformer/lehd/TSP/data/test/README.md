# TTPL 的数据目录

将课程下发的合成题 `MCTS_tsp1000_test_concorde.txt` 或 TSPLIB 文件 `TSPlib_scale_ge_1K_n33_ascending.txt` 放在这里。程序也支持 `--dataset` 明确指定一个文件。缺少评测数据时程序会报错，不会使用演示题代替。

这个目录接收 TTPL 文本格式。课程 10 题的 NPZ 和 CSV 请用包根目录的 `run_validation10.py` 处理。
