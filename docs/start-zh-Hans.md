# TabRivet 快速入门

先识别鸢尾花的种类，再为每位读者推荐图书。请安装 Git、Rust 1.90 或更高版本以及 Cargo。CPU 训练使用纯 Rust，示例数据已包含在项目中。

## 1. 检查数据

```sh
{{#include ../design/start.txt:check}}
```

确认训练集有 90 行，验证集有 30 行。模型根据四个测量值区分三种鸢尾花。测试集的 30 行留到最后评估时再用。

## 2. 暂停并恢复训练

```sh
{{#include ../design/start.txt:train}}
```

第一条命令在更新七次权重后暂停。`resume` 会恢复权重和数据行的顺序，从暂停处继续训练。暂停期间请勿修改 CSV 文件。每次新实验都要使用新的目录。

## 3. 评估模型并保存预测结果

```sh
{{#include ../design/start.txt:score}}
```

`best.safetensors` 保存了验证集上 `log_loss` 最低的模型。`accuracy` 表示预测正确的比例。打开 `runs/flowers/predictions.csv`，每一行都有预测类别和三个类别的概率，顺序与输入一致。

## 4. 用 YAML 配置图书推荐

```yaml
{{#include ../examples/shelf/recommend.yaml}}
```

`target` 指定相关性分数，`group` 标识一次访问，`categorical` 列出类别特征。请按访问编号排序。划分数据时，同一次访问的所有记录都要留在同一个集合中。

```sh
{{#include ../design/start.txt:books}}
```

`runs/books/books.csv` 为每位读者推荐两本书。`vectors.csv` 为每个候选项保存一个 16 维向量。要预测数值，请试用 `examples/mpg/regression.yaml`。

[更多示例](recipes.md) · [配置](config.md) · [语言](languages.md)
