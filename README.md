# 双边质量匹配学习台

输入两组加权嵌入，计算双边总质量相同的连续概率耦合。成本为嵌入平方距离乘正尺度，熵正则约定为每条边质量乘其自然对数减质量。学习器根据最优耦合学习一个成本尺度，使用带动量的更新。数据并行进程负责不同完整问题。

需要 Python 3.9+、C++20 和 Make，无第三方运行时依赖。本机验证为 Mac16,10 ARM64、16 GiB。ASan 使用可加载动态运行库的 Python 3.11。

```sh
make check
make bench
make sanitize
python3 masslab.py fixture > demo.ndjson
python3 masslab.py solve demo.ndjson --chunk 1
python3 masslab.py report demo.ndjson
python3 masslab.py train demo.ndjson --workers 2 --save model.json
python3 masslab.py train demo.ndjson --model model.json
```

每行严格 JSON 对象，字段为 id、x、y、a、b、epsilon。x 和 y 为同维有限实数矩阵。a、b 为严格正有限质量向量，总质量相同。epsilon 为正正则强度。行必须以换行结束，UTF-8 字节可任意分块，重复对象键报错。求解输出质量矩阵、正则目标、势、残差和收敛状态。未收敛结果可诊断，不能用于训练。基线限制为完整稠密成本和正质量边际。

## 按源身份的重心消费

只需要每个源点的目标重心时，调用方不必持有完整 `n*m` 边表。`masslab.barycenters(obj, theta=0, block=32)` 与 `masslab.BarycenterSink` 在原生工作区内按同一平方距离、同一学习尺度和同一熵正则求解，再按源点行块（`block`）流式消费耦合，仅返回每个源身份的条件重心 `sum_j P_ij y_j / a_i`，以及与稠密路径相同的正则目标、梯度、残差和收敛状态。

- 双边质量约束、目标、残差判定与动量尺度更新规则与稠密求解完全一致；`step(..., stream=True)` 的更新与稠密 `step` 在 1e-8 内一致。
- 分块边界只改变求和顺序，不改变收敛耦合或任何重心坐标；`block` 从 1 到 n 的结果均与完整矩阵参照一致，重复源点/目标点、极偏正边际同样适用。
- 没有可用目标、问题不可表示（含尺度上溢）或未收敛时直接报错，绝不输出伪重心，也不产生尺度更新；调用方模型不会被失败更新修改。
- 成本仍为学习尺度乘平方距离，远处小质量边不会被截断以节省工作区；行质量偏差通过 `row_mass_error` 暴露。

```sh
python3 masslab.py bary demo.ndjson --block 16
python3 masslab.py train demo.ndjson --stream --workers 2 --save model.json
```

固定种子 18、128 源 96 目标、二维、epsilon 0.3 时，`make bench` 预载输入后对“求解 + 重心消费”三轮计时，中位预算 19.73 毫秒；逐坐标重心、目标、梯度与尺度更新对完整矩阵参照的误差限为 1e-8，并报告覆盖全部转换、原生工作区和在途消费结果的峰值 RSS（`ru_maxrss`，Linux 为 KiB、macOS 为字节）。
