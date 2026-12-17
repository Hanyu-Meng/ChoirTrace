# ChoirTrace · 分声部合唱转录

[**打开研究进度网页 ↗**](https://hanyu-meng.github.io/ChoirTrace/) · [English](README.md) · [实验档案](experiments/) · [复现实验](REPRODUCE.md)

给模型一条合唱混音，能否同时判断**谁在唱、唱什么音、何时开始和结束**？这里的“谁”指女高、女低、男高、男低及其分部。模型不识别歌手身份。

## 为什么要做声部归属？

在合唱微调前，我们对 D2 输入了 30 秒合成四声部信号。开头四个音高都找到了，模型却把它们全部归给了女低音 A2。

| MIDI 音高 | 67 | 60 | 57 | 48 |
|---|---:|---:|---:|---:|
| 参考分部 | S1 | A1 | T1 | B1 |
| 预测分部 | A2 | A2 | A2 | A2 |

整段只有 60 个参考音符，模型输出了 1,061 个，预测音符时长中位数仅 30 ms。这个[合成信号诊断](experiments/d2/standard.json)暴露了多报和声部错配，真实合唱上的效果要等训练和验证后才能判断。

在[结果分析页](https://hanyu-meng.github.io/ChoirTrace/#results)可以筛选声部、逐窗对照音符、试听参考音高。进度来自定期发布的汇总快照，时间以页面上的 UTC 标记为准。未完成的实验不会填入推测分数。

## 实验怎么做？

训练时先遮住混音中的一小段，让模型根据可见音频、声部编号和时间位置，预测对应分轨在同一时刻的 MERT 表征。教师冻结，遮挡分支不读取真实音符和完整混音的 MERT 特征。推理只用一条混音。

| 路径 | 模型 | 只做转录 | 加入对齐分轨预测 |
|---|---|---|---|
| A | MERT-v2 + TCN + FiLM | A1 | A2 |
| B | MERT-v2 + 局部 Conformer + FiLM | B1 | B2 |
| C | MuScriptor-small + 声部标记 | C1 | C2 |
| D | MuScriptor-small + MERT-v2 混音适配器 | D1 | D2 |

**C2 与 C1** 用于回答分轨监督是否改善声部归属。再用 **D2 与 D1** 检查加入混音上下文后能否复现收益。比较 **D2 与 C2** 时还要考虑上下文长度、速度和显存。表格中的 A2 是实验编号，示例和弦里的 A2 指女低音第二分部。

<details>
<summary>查看模型流程图</summary>

![MuScriptor 声部转录](docs/figures/03-muscriptor.svg)

![分轨监督](docs/figures/04-stem-supervision.svg)

![并行解码器](docs/figures/01-transcription.svg)

![并行解码器的掩码分支](docs/figures/02-masked-stem.svg)

</details>

1,000 个合成曲目编号暂按 800 / 100 / 100 规划。最终按作品和乐谱去重，并排除与外部保留作品疑似重合的组。先用合成验证集选择设置，再用 [YouChorale 的 40 条录音、24 部作品](protocols/)做外部验证。另 39 条录音封存。

按同音高、同声部和 50 ms 起音容差一对一匹配。除声部宏平均 F1，还看共同检出音符的归属正确率、覆盖率、女低与男高混淆、齐唱声部集合 F1 和端到端实时率。

## 快速查看

在仓库根目录运行以下命令即可复核现有诊断，并在[本地查看网页](http://127.0.0.1:8000/)。这一步只需要 Python 标准库。

```bash
python3 -B experiments/replay.py
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

正式训练另需经授权的模型和私有数据。仓库保留了部署时的数据验收和留出集保护逻辑，运行前请阅读[复现说明](REPRODUCE.md)。
