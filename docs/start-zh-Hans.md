# TabRivet 快速入门

先识别鸢尾花的种类，再为每位读者推荐图书。请安装 Git、Rust 1.90 或更高版本以及 Cargo。CPU 训练使用纯 Rust，示例数据已包含在项目中。

## 1. 检查数据

```sh
{{#include ../design/start.txt:check}}
```

确认训练集有 90 行，验证集有 30 行。模型根据四个测量值区分三种鸢尾花。测试集的 30 行留到最后评估时再用。

较大的数据集可以[保存在外接硬盘上](config.md#use-an-external-drive)。
将 `TABRIVET_DATA_ROOT` 设为已有文件夹的绝对路径，用 `cargo xtask data-root`
确认位置。在 YAML 中写 `"@data/bike/train.csv"`。

## 2. 暂停并恢复训练

```sh
{{#include ../design/start.txt:train}}
```

第一条命令在更新七次权重后暂停。`resume` 会恢复权重和数据行的顺序，从暂停处继续训练。暂停期间请勿修改 CSV 文件。每次新实验都要使用新的目录。

## 3. 评估模型并保存预测结果

```sh
{{#include ../design/start.txt:score}}
```

`best.safetensors` 保存了验证集上 `log_loss` 最低的模型。模型对错误答案越有把握，损失就越大。`accuracy` 表示预测正确的比例，越高越好。

打开 `runs/flowers/predictions.csv`，每一行都有预测类别和三个类别的概率，顺序与输入一致。

在 `confusion_matrix` 中，行表示实际品种，列表示预测品种。主对角线以外的数字表示分错的样本数。

`top2.csv` 列出了每朵花最可能的两个品种。在 `top_k_accuracy` 中查看 `k = 2` 的结果，就能知道真实品种出现在前两个候选项中的比例。[试试识别 26 个大写字母](classification.md#shortlist-three-letters)。

[试着为一个手写数字列出三个候选答案](ensemble-review.md#shortlist-three-digits)。对验证集中的第 414 张图片，将列表中的候选项从两个增加到三个。新出现的是哪个数字？前两个候选项的概率变了吗？

[推荐三个新闻栏目](class-session.md#follow-one-reader)。
针对验证集中的 13 号访客，将 **Seed 42**、**Seed 7** 和 **Seed 123** 的结果与 **Mean** 进行比较。
分别对每个栏目的三个预测概率取平均值后，哪个栏目才进入推荐列表？
读者选了这个栏目吗？

[测一测推荐同样三个新闻栏目需要多长时间](class-speed.md#time-the-same-list)。
在 **MSNBC · Mean** 下选择 **Dense · 512**，然后用 **Rows/s** 除以 **Calls/s**。
为什么结果小于 512？

[让多位读者共用一个列表](row-groups.md#compare-the-batches)。
选择 **MSNBC** 和 **CSR**，比较 **Whole file** 和 **32** 下的 **Retained bytes** 值。
批次较小时，为什么 **Grouped** 可能会占用更多内存？

### 一次训练，得到三组预测

```sh
{{#include ../design/start.txt:shared}}
```

打开 `runs/petals` 中的两个文件，比较验证集第一朵花属于 virginica 的概率（`probability_2`）。
`first.csv` 记录成员 0 的预测，`mean.csv` 记录[三个成员的平均值](ensemble.md#train-three-members-together)。

打开 `widths.svg`，在花瓣宽度为 1.5 厘米和 1.6 厘米的两组花中
[找出预测错误的两朵花](groups.md#two-missed-flowers)。每组各有几朵花？

运行 `cargo notebooks petals`。在[第 38 课](shared-ensemble.md#try-two-flowers)中，
把 `row` 从 `1` 改为 `13`。三个成员都猜错了花的种类。
把它们预测的概率取平均，能猜对吗？
[比较 Digits 的模型大小](shared-ensemble.md#compare-file-size-and-ram)：
398,880 → 142,680 字节。测试集上的对数损失 ↓ 是升高了还是降低了？

用汽车评价数据[比较单个网络和三个共享权重的网络](tuning.md#compare-one-network-with-three-shared-members)。
先选 **42 + 7**，再选 **All three**。两次分别是哪个模型在验证集上的平均对数损失 ↓ 更低？
加入随机种子 **123** 后，结果变了多少？

### 调整分类概率

用 `calibration.csv` [校准字母识别模型的预测概率](classification.md#adjust-the-probabilities)。置信度会变，类别排名保持不变。再用单独留出的 `test.csv` 比较校准前后的对数损失（**log loss ↓**），数值越小越好。

```sh
{{#include ../design/start.txt:probabilities}}
```

打开 `runs/probabilities/before.svg` 和 `after.svg`，逐个区间比较平均置信度（圆圈）与准确率（菱形）。[了解可靠性图](classification.md#plot-reliability)。

[比较两个手写数字](shared-temperature.md#try-the-same-guess-twice)。
将随机种子设为 **42**，选择 **Fitted**。模型把第 6 行和第 10 行都识别为 **9**。
哪一行实际写的是 **5**？为什么模型越有把握，这一行的对数损失反而越大？
运行 `cargo notebooks prism` 并打开 `digit.svg`。[第 679 行](shared-temperature.md#can-the-first-two-guesses-both-gain-probability)中，
4 和 5 的概率都上升了。哪个数字的概率下降得最多？

[比较两种批大小](shared-scratch.md#try-two-batch-sizes)。在 **Spambase** 中
选择 **Heap requests**，从 **Dense · 1** 切换到 **Dense · 32**。
为什么使用 **Reuse** 处理 425 封邮件只需申请 439 次堆内存？

[测量处理同一批邮件所需的时间](shared-speed.md#compare-one-call-with-a-batch)。
保持 **Scaled · full** 和 **Dense · 32** 不变。
比较 **Rows/s** 和 **Calls/s**。
为什么每次调用平均处理的行数少于 32 行？
最后一次调用处理了多少封邮件？

[试试固定宽度](residual-speed.md#compare-the-two-builds)。
在 **Spambase** 中选择 **Scaled · top 1** 和 **Rows · 32**。
比较 **Warm call** 和 **p99**。
**Fixed** 在六轮测试中是否每次都在两项指标上领先？

[跟踪一个买家与商品的组合键](shared-categories.md#compare-the-input-buffers)。
保持 **Mean** 和 **Direct · 1** 不变，将哈希桶的数量从 **256** 减到 **128**。
为什么现在 **Dense scratch** 每次调用只需在堆上分配一次内存？

## 4. 用 YAML 配置图书推荐

```yaml
{{#include ../examples/shelf/recommend.yaml}}
```

`target` 指定相关性分数，`group` 标识一次访问，`categorical` 列出类别特征。请按访问编号排序。划分数据时，同一次访问的所有记录都要留在同一个集合中。

```sh
{{#include ../design/start.txt:books}}
```

`runs/books/books.csv` 为每位读者推荐两本书。`vectors.csv` 为每个候选项保存一个 16 维向量。要预测数值，请试用 `examples/mpg/regression.yaml`。

```sh
{{#include ../design/start.txt:bookmarks}}
```

[第 34 课](rank-map.md#move-the-second-bookmark)的两份书单都把读者喜欢的书排在第一位。把另一本喜欢的书从第五位移到第二位，**MAP@5 ↑** 从 **0.70 升至 1.00**，而 MRR@5 仍为 1。在第 2 步中设为 `second = 3`，MAP@3 会怎样变化？

在 `cargo notebooks regression` 中，**RMSE ↓** 用每加仑行驶的英里数衡量预测误差。较大的误差权重更高，RMSE 越低越好。[查看结果和图表](evaluation.md)。

在 [Bench Atlas](bench-atlas.md) 中比较 TabRivet、XGBoost 和 scikit-learn。
先选 **Bike Sharing**，再选 **Warm p95**。一次请求处理 64 行需要多长时间？
再看看预测误差和内存使用峰值。

在 [IEEE-CIS](bench-atlas.md#how-many-frauds-can-reviewers-catch) 中对比
**Frauds found** 和 **ROC-AUC**。如果只能审核 1% 的交易，利用交易历史能发现更多欺诈吗？

在 [Olist](bench-atlas.md#which-orders-will-arrive-late) 中，哪个模型的
**Average precision** 最高？如果只能审核 96 笔订单，它发现的延迟送达订单也最多吗？
再等[四周](bench-atlas.md#what-if-we-wait-four-weeks)，又能确认多少笔订单延迟送达？
使用 Route 时，添加[哪些标签](bench-atlas.md#which-labels-changed-the-winner)后，领先的模型变了？
用[分段线性函数对数值编码](bench-atlas.md#do-ramps-help-on-olist)后，哪个模型找出了 16 笔延迟送达的订单？

在 [Concrete](bench-atlas.md#what-if-you-train-again) 中选择 **Seed 123**。
哪个版本的 XGBoost 的 RMSE 更低？再和 **Ramps 32** 比一比。
对于[未见过的配比](bench-atlas.md#do-ramps-still-help-with-extra-features)，
验证误差最小的模型在测试集上也表现最好吗？

```sh
{{#include ../design/start.txt:analyze}}
```

打开 `runs/cars.svg` 查看[相关性热力图](analysis.md)。车越重，每加仑燃油能行驶的里程往往越短（**r = −0.89**）。有两辆车缺少马力数据，因此涉及马力的单元格只统计了 278 辆车。

打开 `runs/calendar.svg` 查看[自行车租赁数据](analysis.md#plot-category-shift)。训练集的 547 天中有 92 天在 7 至 9 月，而验证集的 92 天全都在这三个月。**83.18%** 表示各月天数占比的整体变化，不是预测误差。

对同一辆车同时打乱重量和马力，在 58 辆验证车上重复打乱 10 次，RMSE 平均增加 5.30 mpg。RMSE 越低越好。这衡量模型对这些特征的依赖程度，不代表因果关系。[将相关输入一起打乱](embeddings.md#shuffle-related-inputs-together)。

```sh
{{#include ../design/start.txt:shuffle}}
```

在 [Microsoft Web 验证集](msweb.md#when-a-shuffle-helps)上，打乱文本使 NDCG@10 ↑ 平均提高了 0.00045，因此报告的排序损失增量为负。

接下来可以试试 `cargo playbook --peer-votes`：让每位参考访问者把一票分给他们看过的其他区域。用这种方法替代平均置信度后，[Microsoft Web 验证集](msweb.md#when-a-shuffle-helps)的 NDCG@10 ↑ 从 0.54914 提高到 0.56576（seed 42）。[Peer 投票配方](peer-votes.md)。

运行 `cargo xtask peer-links --archive`，单独测试投票规则。[每个区域只保留 10 条链接](peer-votes.md#how-many-links-do-you-need)后，图的存储空间降至原来的 15%，命中的隐藏访问记录从 2,625 条变为 2,622 条。

运行 `cargo xtask sparse-inputs --archive`，针对 MSNBC 验证集中的同一批访客，[在 CPU 上比较稠密输入和压缩稀疏行（CSR）输入](sparse-inputs.md#follow-one-visitor)。
批大小为 8,192、使用单线程时，整个进程的峰值内存占用中位数 ↓ 从 10.33 MiB 降至 7.24 MiB，预测结果不变。

运行 `cargo xtask embedding-reuse --archive`，[复用未经归一化的原始嵌入向量](embedding-reuse.md#keep-the-original-vector)，这样就不必计算两次隐藏层的输出。
沿用上面的 CSR 配置，处理同一批 37,053 名访客的数据时，生成嵌入向量和进行预测的总耗时中位数 ↓ 从 21.91 ms 降至 14.40 ms，预测结果不变。

运行 `cargo notebooks shuffle`。文件从 1 月开始，第一次抽取的 32 天中可能有 7 月的数据吗？
[分别打乱 1、4 或 18 批数据](packing.md#which-days-can-meet)。只有 18 批能覆盖到 7 月，这一设置在验证集上的平均泊松偏差 ↓ 也最低。

在 [MSNBC 实验](suffix.md#follow-five-clicks)中选择访客 91，将深度设为 5。
最后一次点击的是 `misc`。训练集中只有一个样本的五次点击顺序完全相同，接下来点击的还是 `misc`。
把强度从 1 调到 100。排名第一的预测从 `misc`（83.92%）变为 `local`（58.74%），与验证集中实际的下一次点击一致。
[较短序列的出现次数](clicks.md#fit-and-reuse-history-counts)对预测的影响可能超过单个样本。这次调高强度有帮助，但并非每次都如此。

运行 `cargo notebooks similar`，在[第 19 课中追踪一个字母](letter-neighbors.md#follow-a-letter)。
验证集第 9 行的字母是 D。用标准化后的输入比较，训练集中最近的一行是 H；用模型学到的嵌入向量比较，最近的一行是 D。
再试试第 12 行：这次反而是用输入找到了正确的字母。

运行 `cargo notebooks digits`，在[第 20 课中追踪一个数字](digit-votes.md#follow-a-digit)。让 3 个训练样本投票。在验证集第 205 行，混合投票会把错误的 8 改成正确的 1；在第 337 行，却会把正确的 2 改成错误的 1。比较这两行，再比较搜索 48 次和 769 次：两者都答对了 760 个，对数损失 ↓（越低越好）是否有变化？

运行 `cargo xtask compact-index --archive`，看看[两个字母如何互换排名](compact-index.md#when-two-letters-swap)。在 Letters 验证集的第 1169 行，`--index-precision int8` 的舍入改变了第三票，预测结果从正确的 E 变成了错误的 S。

运行 `cargo notebooks links`，在[第 15 课中调整每件商品的链接数](graph-sweep.md)。
在包含 128 件商品的目录中，每位买家投一票。验证时，每件商品保留 50 条链接的 recall@50 ↑ 最高（70.84%），
保留 5 条时，重排前的 NDCG@10 ↑ 最高（0.3180）。两个指标都是越高越好。

运行 `cargo notebooks trolley`。先在随附的 128 件商品中搜索，再对排名前五的商品进行筛选，结果没有一件商品可以推荐给买家 0。只在符合条件的 102 件商品中搜索，就能得到 5 条推荐。使用 Int8 时，哪件商品会从第五名升到第四名？[到第 39 课试一试](dense-filter.md#try-the-search-in-rust)。
第 7 步只存储非零值及其列号，得分依然相同。[这样一定更省内存吗？](csr-cosine.md#when-does-csr-save-space)

运行 `cargo xtask repeats --archive`，[比较首次购买的命中数](repeats.md)。
在 2,877 件商品中，将复购加分设为 1 时，前 10 个推荐位共命中 28 次首次购买。
每 3 个位置留 1 个给买家没买过的商品后，命中数升至 297 次。
运行 `cargo notebooks repeats`，在 128 件商品中[用 RankNet 试试同一规则](repeats.md#let-ranknet-fill-the-shelf)。
前 10 个推荐位的首次购买命中数从 366 次增至 463 次。

运行 `cargo run --example history`，[查看买家 0 的购买记录](retail.md#follow-one-shopper-across-windows)。
截至 8 月 1 日，记录中的 21 种商品有 10 种是在此前 30 天内买过的。
加上 `-- --within-days 8` 后，还有几种符合条件？

以 10 月 1 日为截止日期，[查询三行购买记录](retail.md#look-up-one-shopper)。
为什么买家 0 的购买记录重复了两次，中间还夹着一行 `1,3976,,`？

```sh
{{#include ../design/start.txt:counts}}
```

加上 `--products 128`，[只读取购买记录](retail.md#work-from-events-alone)。
不读商品名称，生成的 CSV 还一样吗？
再加上 `--max-events 79149`。[第几条记录超出了上限？](purchase-csv.md#try-eight-receipts)

在[八张小票的示例](purchase-csv.md#export-every-earlier-buyer)中试试 `--all-shoppers`。
为什么顾客 8 在第 2 天和第 5 天的行号不同？

[为每次请求生成一份推荐列表](live-profiles.md#move-the-date)。
把 `--before 304` 改成 `--before 365`。为什么商品 116 现在排在买家 3976 的推荐列表首位？
再试试第 372 天。`no_candidates` 和 `no_profile` 有什么区别？

```sh
{{#include ../design/start.txt:live}}
```

[逐个查看顾客 9 的画像中有哪些词](inverted-cosine.md#follow-one-word)。
在符合推荐条件的商品中，只有 36 件的名称含有画像中的词。
为什么得分为零的门垫（ID 0）排在第 37 位？把参数改成 `--explain 22` 试试。

```sh
{{#include ../design/start.txt:postings}}
```

[只保留得分为正的商品](live-profiles.md#stop-at-the-last-positive-score)。
为什么顾客 598 的结果是 `no_positive` 而不是 `no_profile`？

把[分块宽度](inverted-cosine.md#reuse-32-product-sums)从 32 调到 1。
访问列表的次数从 104 次增至 3,120 次，为什么门垫仍排在第 37 位？

运行 `cargo notebooks buckets`，在第 31 课中[比较两件商品](hash-buckets.md#follow-two-products)。
有 256 个哈希桶时，买家 203 的两个键都落在 159 号桶里。
切换到 **Hash 1,024**，哪件商品的复购概率更高？XGBoost 的决策树也给出相同的答案吗？

运行 `cargo xtask decay --archive`，[提高近期购买记录的权重](decay.md#compare-the-same-buyers)。
用 2,877 件商品预测 10 月和 11 月的购买行为时，38 位买家在前 10 个推荐位中的首次购买命中数从 0 次增至至少 1 次。
选择 **Over 30 days ago**：其中 36 位买家距离上次购买已超过 30 天。为什么 NDCG@10 ↑ 反而下降了？

试试[只推荐有库存的 8 件商品](features.md#recommend-only-available-products)。
给买家 0 的第一条推荐是午餐袋。从 `--within` 列表中去掉 `4`，再运行一次。
哪件商品新进入了前三名？

[比较余弦相似度和 BM25](buyer-bm25.md#who-gets-a-match)。保留 2,877 件商品、**All** 和 **First-time**，选择 **Top 20**。
两种方法各为 617 位买家猜中了至少一件首次购买的商品。其中有多少位买家是两种方法都猜中的？

运行 `cargo notebooks snap`。在[顾客 2738 的示例](buyer-bm25.md#follow-shopper-2738)中，
从 **Top 4** 切换到 **Top 5**。哪种方法推荐了那副游戏卡牌？

试试[三位顾客和一个没上榜的盘子](sparse-reports.md#try-three-shoppers)这个例子。
第三件推荐商品的得分是 **−1**，为什么加上它之后，召回率 ↑ 却从 **16.7%** 翻倍至 **33.3%**？

```sh
{{#include ../design/start.txt:sparse_reports}}
```

[比较生成整份报告的耗时](sparse-reports.md#how-long-does-a-report-take)。
保留 **2,877** 种商品和 **Full** 选项，把 **Discovery** 切换为 **Ranking**。
CSR 可以跳过的 300,039 个分数对应哪些顾客？

运行 `cargo xtask hybrid-age --archive`，[只调整文本搜索](hybrid-age.md#change-one-search)。
在 2,877 件商品上测试时，选择 **Text** 和 **Recall@50** ↑。
仅在文本搜索中提高近期购买记录的权重后，召回率从 30.35% 升至 31.23%。
切换到 128 件商品后，召回率还会上升吗？

运行 `cargo notebooks diversity`，在[第 18 课](diversity.md#move-the-red-clock)中观察红色时钟的位置。
将文本相似度惩罚设为 8 后，一位买家货架上的红色时钟从第 2 位移到第 5 位。
在验证集的所有货架上，平均文本重叠度 ↓ 从 0.1195 降至 0.1012。
这表示同一货架上的商品没那么相似了，但排序准确性略有下降：验证集上的 NDCG@10 ↑ 从 0.5131 降至 0.5071。

## 5. 检查预测区间

用模型预测鲍鱼壳上的环数。用 `calibration.csv` 确定区间宽度，再用 `test.csv` 测量覆盖率。训练和选择模型时都不要使用这两个文件。

```sh
{{#include ../design/start.txt:intervals}}
```

`runs/rings/regions.csv` 中的 `lower` 和 `upper` 分别是下限和上限。`coverage` 表示真实值落在预测区间内的样本比例。90% 是整体覆盖率目标，并不保证每次预测都能覆盖真实值。

要根据每个鲍鱼壳的特征调整预测区间的宽度，请用 `--upper-model` 组合[两个分位数回归模型](calibration.md#vary-the-width-by-row)。

运行 `cargo notebooks robust`，尝试[第 17 课的稳健性实验](robust.md)。
在这个人为压力测试中，将训练集中每第 20 个样本的环数乘以 10（共 122 个标签）。
对同样 453 个未改动的鲍鱼壳，比较三个随机种子的平均验证 RMSE：用 MSE 训练得到 4.32 环，用 Huber δ=0.25 训练得到 2.09 环；RMSE ↓ 越低越好。
使用原始标签时，MSE 的表现更好。

使用同一组修改后的标签和 Huber δ=0.25 时，[稳健缩放](scaling.md)将平均验证 RMSE 从 2.086 环降至 2.017 环。运行 `cargo xtask robust --scaling --archive` 验证。

这次不再固定 δ，而是在 `training` 下设置 `huber_cutoff: 1.0`，将 [Huber 损失的转折点固定在 1 环](scaling.md#hold-the-cutoff-at-one-ring)。沿用同一组修改后的环数，平均验证 RMSE（越低越好）从标准缩放的 2.058 环降至稳健缩放的 2.017 环。三个随机种子下都是稳健缩放表现更好。

运行 `cargo notebooks classification` 查看每个品种的分类错误。
在 [Rust 笔记本](notebooks.md)中，你还可以用相同的随机种子[比较不同配置](tuning.md)，无需使用测试数据。

## 6. 用 Rust 追踪预测并查看基准测试结果

```sh
{{#include ../design/start.txt:signals}}
```

在[第 23 课中追踪用电量读数](energy.md#follow-a-reading)。比较验证集中的 `t=1011` 和 `t=1017`：实测值从 870 Wh 降到 110 Wh。两次预测都以各自的 `t-6` 为起点。预测误差 ↓ 越小越好。

在[第 24 课中比较两个动作窗口](motion.md#follow-a-window)。把 `row = 173` 改为 `row = 0`。两个窗口里都是同一个人站着，模型却把第 173 行的动作误判为坐着。准确率 ↑ 越高越好。

谁的数据同时出现在训练集和验证集中？查看 `group-folds` 的输出。第 0 折留出三个人的 1,078 个窗口用于验证。训练用的 4,884 个窗口全部来自其余 14 人。[比较按人分组和按行随机划分的结果](folds.md)。

在 [`audit-labels`](time-folds.md#which-labels-are-missing) 中，把 `--test-start 20` 改为 `--test-start 21`。哪笔订单的送达结果让验证时观察到的延迟送达率从 0% 升到 50%？

在 `time-folds` 示例中，我们在 15:30 预测 16:30 的读数。[把两处间隔都缩短为 4 行](time-folds.md#move-the-clock)。这时，用于选择模型的最后一个读数要到 15:40 才能拿到，晚了 10 分钟。

把两处间隔都恢复为 5 行，运行 `backtest`。在[五周的报告](time-folds.md#fit-and-score-all-five-weeks)中比较 `pooled` 和 `equal_fold`。为什么 RMSE ↓ 从 90.03 Wh 变为 89.60 Wh，而 MAE ↓ 仍是 48.58 Wh？

用原始 CSV 运行 [`score-folds`](time-folds.md#rescore-the-saved-forecasts)。为什么从第 7,630 条数据开始评估？前 7,629 条读数是历史数据。请确认 `rows` 只统计了 5,040 条预测。

[找到导出文件中的第 2,017 条记录](score-folds.md#match-a-prediction-to-a-reading)，从 **Expanding** 切换到 **Rolling**。为什么预测值变了，实际读数却仍是 640 Wh？

在[基准测试图集里查看 Online Retail 的测试结果](atlas-ranking.md#online-retail)。测试集共有 428,928 条候选记录。按买家分成的 3,351 组中，只有包含实际购买商品的 1,521 组计入 NDCG@10 ↑。该指标越高越好。

## 7. 决定复核多少封邮件

```sh
{{#include ../design/start.txt:review}}
```

两课都只用验证集，随机种子设为 42。在[第 25 课](spam.md#choose-a-review-budget)中，复核 Spambase 的 875 封邮件中的 10%。选出的 87 封里有 86 封是垃圾邮件（精确率 ↑），却只占全部 333 封垃圾邮件的 25.83%（召回率 ↑）。改成 `review_percent = 20`，就能找出 333 封中的 173 封。

[第 26 课](bank.md#follow-the-calls)中，模型在 Bank 数据上一次也没预测为 `yes`，准确率 ↑ 却达到 88.93%。实际上，后期的 8,238 次通话中有 912 次记录为已认购。把 `parts = 3` 改为 `parts = 2`，比较预测和实际的认购笔数。

[比较一份总名单和按工作日划分的五份名单](groups.md#one-queue-or-five)。
查看前 10% 的联系人时，分日名单能找出 109 位办理了定期存款的客户，
总名单能找出 107 位。改成 50% 后，哪种方法找出的客户更多？

在 [CSV 读取耗时对比](analysis.md#compare-the-same-csv-twice)中选择 **Bank · Grouped**。
第 1 轮和第 4 轮都是 **Reuse** 更快吗？运行 `cargo xtask csv-speed --archive` 查看全部 6 组结果。

现在，用 Spambase 分别训练三个模型，再对它们预测的概率取平均值。

```sh
{{#include ../design/start.txt:inbox}}
```

打开 `runs/inbox/budgets.svg`。复核[总榜](ensemble-review.md#where-did-20-places-go)前 10% 的邮件，87 封中有 86 封是垃圾邮件。为什么分成 81 组后，每组取前 10%，加起来却只需复核 67 封？

## 8. 看看 RankNet 比较了哪些餐厅

```sh
{{#include ../design/start.txt:preferences}}
```

把随机种子设为 42，第一次更新用的就是食客 `U1010` 给出的评分。8 家餐厅两两配对，共有 28 对。RankNet 跳过评分相同的 11 对，用剩下 17 对的比较结果做一次更新。

第一对 `[71, 74]` 中的两个数是从 0 开始计数的数据行号。第 71 行（1 分）胜过第 74 行（0 分）。在[第 05 课](rank-pairs.md#follow-one-update)中，试着改成 `update = 72`，看看这个只有 8 位食客的小数据块。

运行 `cargo xtask rank-weighting --archive`，[用同一批配对试试两种方法](rank-weighting.md#try-the-same-pairs)。交换靠前的名次时，即使给这对样本更大的权重，排序也不一定会更好。根据 Online Retail 验证集上的表现，我们选了 Swap。但用 3 个不同的随机种子测试后，平均 NDCG@10 ↑ 从 0.45724（Uniform）略降到 0.45666（Swap）。这个分数越高越好。

### 什么时候停止训练？

```sh
{{#include ../design/start.txt:stopping}}
```

打开 `runs/diner-stopping/report.json`，对比两种设置下随机种子为 123 的结果。
`best_epoch` 表示选中了第几轮的模型，`completed_epochs` 是实际训练的总轮数，包括等待分数提高的轮次。
设为 `min_delta: 0.01` 后，训练从 16 轮缩短到 6 轮。
验证集上的 **NDCG@10 ↑** 从 0.8821 降到了 0.8573。这个分数越高越好。
[给新顾客推荐餐厅时，效果又如何？](stopping.md#did-shorter-training-help)

第二条命令直接[读取示例日志](stopping.md#replay-a-saved-run)，无需重新训练。
设为 `patience: 0` 时，需要第 17 轮的分数。日志只记录到第 16 轮，因此会显示 `insufficient_history`。

### 一共要训练多少次？

```sh
{{#include ../design/start.txt:search}}
```

预览时不会训练模型。把搜索种子设为 `2026`，就会从 12 组配置中抽出第 **1、3、6、8** 组。
每组都用相同的 3 个训练种子，因此 `fits` 显示 **12** 次，而不是 36 次。
[只试四组会错过哪些配置？](tuning.md#what-did-four-trials-miss)

试着[分两次完成搜索](tuning.md#finish-a-search-in-stages)：

```sh
{{#include ../design/start.txt:recovery}}
```

第一条命令训练完 6 个模型后暂停。确认输出中有 `next_trial: 6` 和 `next_seed: 42`。
第二条命令校验已保存的 6 个模型，训练剩下的 6 个，最后选中第 **6** 组配置。
在第 1 组和第 3 组的结果中找到 `recovery: "reused"`。

[比较耗时和内存占用](tuning.md#how-much-work-does-recovery-save)。
与从头开始相比，恢复搜索节省的时间中位数为 **2.93 秒**。
总共训练了 88 轮，为什么已保存的 6 个模型只用了其中的 30 轮？

接着[把搜索范围扩大到 6 组配置](tuning.md#grow-a-completed-search)。
原来的 12 个模型会复制到新目录，只需训练第 4 组和第 10 组。
哪一组能超过上次的最高分？

```sh
{{#include ../design/start.txt:extend}}
```

[比较两次搜索选出的配置](tuning.md#is-it-faster-to-extend-the-search)。
扩大搜索范围用了 **1.72 秒**，从头训练所有模型用了 **4.19 秒**。
第 10 组的平均分更高。如果只看随机种子 42，哪组给餐厅排序更准确？

用第 10 组的 3 个模型分别给每家餐厅打分，再[按平均分给餐厅排序](ensemble.md#rank-the-mean-score)。

```sh
{{#include ../design/start.txt:rankmean}}
```

在验证集上，合并后的列表的 NDCG@10 ↑ 为 **0.8687**，而 3 个模型各自的 NDCG@10 平均为 **0.8658**。这个指标越高越好。
在 `runs/diner-six/top3.csv` 中，哪家餐厅在顾客 `U1004` 的推荐列表中排第一？

[复用同一个 Rust 会话](ensemble.md#serve-one-diner-at-a-time)，依次为 28 位顾客推荐餐厅。
把这 84 条推荐与 CSV 文件逐条对照。对顾客 `U1004` 来说，哪两家餐厅得分相同？

```sh
{{#include ../design/start.txt:rankserve}}
```

[用同样的三个模型比较 `k=10` 时的表现](ensemble-session.md#compare-one-request)。
选择 **Restaurants · Rows**。模型加载后，每次查询耗时从 6.63 微秒降至 5.76 微秒。
切换到 **Peak RAM**。哪种方法在六轮测试中的内存峰值都更低？
这两项指标都是越低越好。

### 为每位顾客推荐三家餐厅

先训练模型，再[为每位顾客单独排序候选餐厅](ranking.md#serve-one-list-at-a-time)。

```sh
cargo tabrivet train examples/restaurants/ranking.yaml --run runs/dining
cargo run --no-default-features --example rank_session -- runs/dining/best.safetensors
```

查看 `U1004` 的第一条推荐。餐厅 `135106` 在输入列表中排第八（`index = 7`），排序后位居第一。得分相同时，输入中靠前的行优先。

接着用 `venue.yaml` [加入餐厅 ID](rank-inputs.md#try-two-restaurant-models)，比较两次输出的首行和末行。输入通道从 38 个增加到 169 个，但在 64 位 Mac 上，两个会话各自保留的缓冲区仍为 224 字节。

## 9. 看看哪件商品进入了前十名

```sh
{{#include ../design/start.txt:shoppers}}
```

在[第 27 课](shoppers.md#follow-the-purchase)中，用 Online Retail 验证集（随机种子 42）比较排名。计入最多 200 位偏好相似的顾客的投票后，顾客 1754 的推荐列表中，商品 115（玻璃茶杯）从第 17 名升至第 9 名；顾客 1512 的列表中，商品 53（午餐袋）从第 10 名降至第 12 名。

只有前 10 名计分。NDCG@10 ↑ 越高越好。试着在查看器中切换 `Gain` 和 `Loss`，或在第 2 步修改 `shopper`、`product` 和 `k`。这些操作只会改变显示的投票明细。

## 10. 哪个频率的声音最大？

运行 `cargo notebooks airfoil`。在验证集的[第 15 次扫频](airfoil.md#follow-a-sweep)中，`Raw` 和 `Logged` 哪条曲线与实测曲线一样，在 4,000 Hz 处达到峰值？
在[第 28 课](notebooks.md)的第 5 步中改用 `sweep = 12`，只重新运行这个单元格。
在 200 Hz 处，哪个预测值更接近实测值？

运行 `cargo notebooks ramps`，在第 32 课中[跟踪 Airfoil 的 500 Hz 读数](piecewise.md)。
`examples/airfoil/ramp5.yaml` 中的 `piecewise_bins` 用 5 个斜坡函数表示频率。
在第 4 步改用 `i = 3`（400 Hz），哪个函数的值变了？

在第 5 步试试超出训练范围的频率：低于最小值时，5 个输出都保持为 0；高于最大值时，都保持为 1。
再看 `examples/piecewise.rs` 中的 `None`：频率缺失时，5 个输出也都是 0，但缺失标志从 0 变为 1。
比较验证集上的 RMSE ↓（单位为 dB），越小越好。

运行 `cargo notebooks ensemble`，在第 33 课的第 3 步[比较三个预测值](ensemble.md)。
把 `row` 从 `1` 改为 `17`，重新运行该单元格。
第 17 行的麦克风读数是 110.515 dB。随机种子为 42 时的预测值和三个预测值的平均值，哪个更接近这个读数？
绝对误差越小越好。

## 11. 机器人加入乐队，这条新闻该放在哪个版面？

运行 `cargo notebooks headlines`。[第 29 课](notebooks.md)中的 16 条新闻标题都是虚构的。
试着[改写标题](headlines.md#rewrite-the-headline)：从 `Robot joins band on stage` 中删去 `on stage`。
模型认识的词里，哪个词不见了？哪个主题超过了 `entertainment`？

对照一下答案：`stage` 不见了，`technology` 跃居首位。

## 12. 两条关于汤的评价，模型能分辨出差别吗？

运行 `cargo notebooks reviews`。在[第 30 课](notebooks.md)中，[试试两条虚构的餐厅点评](reviews.md#try-a-review)：
`Delightful soup` 和 `Disappointing soup`。两条点评里都没有模型认识的词，所以只看单词时，
模型给出的好评概率都是 **50.37%**。再加上连续三个字符组成的片段，哪条的好评概率更高？为什么？

对照一下答案：`Delightful soup` 以 **94.01%** 领先，另一条只有 **3.14%**。
`Delightful` 里的 `del`、`eli` 和 `lig` 也出现在训练时见过的 `delights` 里。

```sh
{{#include ../design/start.txt:bundle}}
```

[查看保存的模型](bundles.md)。它用到了 **84 个单词**和 **349 个三字符片段**。
`labels` 的第二项是 `positive`。打开 `runs/soup.csv`，核对 `p_positive` 列的前两个值。

在同一个 Rust 会话中[试发三条消息](messages.md#try-three-messages)，最后一条重复第一条的内容。
第一条和第三条消息的 `p_positive` 值相同吗？

```sh
{{#include ../design/start.txt:messages}}
```

相同，都是 **94.01%**。第二条消息的值是 **3.14%**。

[一次计算同时得到概率和向量](text-pair.md#read-the-two-scores)。
比较 `runs/soup-vectors.csv` 中的 `embedding_0` 和 `embedding_1`。
对第二条评论来说，哪个原始分数更高？

```sh
{{#include ../design/start.txt:withvector}}
```

代表负面评价的 `embedding_0` 得分更高：**1.71**，而正面评价的得分是 **−1.71**。
[比较一次调用和两次调用](text-pair.md#compare-one-message)。
用 ReLU 32 处理 6 月的新闻标题时，合并为一次调用后，预热后每条消息的处理时间缩短了 **37.25%**。

```sh
{{#include ../design/start.txt:groups}}
```

打开 `runs/focus.svg`，[按主题比较这六条评论](groups.md#six-reviews)。
`dish` 组的四条评论都分对了，`mixed` 组的两条评论只分对了一条。
哪一组的**对数损失 ↓** 更高？

**哪条新闻标题排在前面？**

[用 BM25 搜索六条虚构的新闻标题](story-search.md#try-three-queries)。
打开 `runs/harbor.csv`。搜索 `Ferry` 时，为什么 `index` 列中的 2 排在 4 前面？
搜索 `Orchard` 时，为什么一行结果也没有？

```sh
{{#include ../design/start.txt:story}}
```

两条关于渡轮的标题得分都是 **1.112357**。得分相同时，目录中靠前的行优先。
没有标题包含 `Orchard`，所以 `empty_lists` 的值为 **1**。

[比较两组真实新闻的搜索结果](story-search.md#follow-one-query)。
在 6 月的第 0 号查询中，两种方法都在前 5 条结果中找到了 2 条关于同一事件的标题。
如果显示前 10 条，哪种方法能再找到 2 条？

[看看标题 14936 在三种 BM25 搜索引擎中的排名](story-engines.md#follow-one-title)。
它为什么从第 10 名升到第 9 名？只有 `bm25` 库给它的分数比标题 3859 高。
在另外两种引擎中，两条标题得分相同，编号较小的排在前面。

[试试将 Unique 目录的索引上限设为 3 MiB](story-build.md#choose-a-limit)。
BM25 索引没有超出上限。处理相同的标题，为什么 TF-IDF 需要多用 395,272 字节？

[保存索引，再搜索一次](story-search.md#save-the-index-for-later)。
`text query` 直接读取索引，无需再读取目录。比较 `runs/reopened.csv` 和
`runs/harbor.csv`。4 条结果应该完全一致，包括分数和同分时的排列顺序。

```sh
{{#include ../design/start.txt:savedstory}}
{{#include ../design/start.txt:harbor}}
```

在[第 37 课](story-search.md#try-three-queries)的第 5 步中，把 `Ferry` 换成 `Harbor lighthouse`。
第 0 行和第 2 行的新闻已经读过了。先猜一猜，排除这两行后，哪两条标题会排在前两位？

现在[只搜索第 1、3、4 行](story-search.md#search-only-available-titles)。
在 `runs/available.csv` 中，哪条标题排在第二位？

```sh
{{#include ../design/start.txt:within}}
```

## 13. 钟声能持续几秒？

假设一口钟响了四次，分别持续 6 秒、6 秒、2 秒和 10 秒。每次的输入都一样。如果只能给出一个预测值，你会选几秒？

```sh
{{#include ../design/start.txt:bells}}
```

比较两个 `seconds.csv` 文件。不加权时，我们测得的预测值是 **6 秒**。
在设置了 `training.weight_column: share` 的例子里，四行数据在同一个批次中。
前两行的权重为零，10 秒那一行的权重是 2 秒那一行的三倍。最优预测值是 **(2 + 3 × 10) / 4 = 8 秒**。

为什么 **RMSE ↓** 反而从 3 秒升到约 3.61 秒？因为验证时，3 秒和 9 秒这两行的权重相同。[试着调整权重](row-weights.md#change-one-weight)。
在 `skip.yaml` 中，前两行单独组成一个批次。看看训练时是否跳过了第一个批次，只更新了一次。

在[第 35 课](weighted-evaluation.md#count-the-listeners)中，两个预测值都保持不变。每段录音算一票时，预测值为 8 秒的 **RMSE ↓** 是 3.606 秒。3 秒的录音有 1 人听过，9 秒的录音有 3 人听过。改为每位听众算一票，RMSE 就降到 2.646 秒。试试 `--prediction short`。为什么预测值为 6 秒时，两种算法得出的 RMSE 都是 3 秒？

```sh
{{#include ../design/start.txt:listeners}}
```

在[第 36 课](cross-validation.md#nine-trips-two-stops)中，公交站的显示屏总是提示还要等 4 分钟。
在 Market 站等了 8 次，每次预测都差 1 分钟；在 Hill 站只等了 1 次，预测差了 7 分钟。
把 9 次等车记录合在一起算，**RMSE ↓** 为 2.517 分钟；两个车站各自的 RMSE 取平均则是 4 分钟。
如果在开平方之前给两个车站相同的权重，结果就是 5 分钟。
使用 `--equal-groups stop` 可自动统计每个车站的等车次数。
在互动练习中，把 Hill 站的误差改成 1 分钟，看看三个结果是不是一样了。

```sh
{{#include ../design/start.txt:stops}}
```

运行 `cargo xtask sections --archive --by-section`，[比较两个新闻栏目](sections.md#follow-one-section)。
在训练数据中，第五次点击时有 **29,826** 人打开了 `frontpage`，**401** 人打开了 `bbs`。
让每个栏目的总权重相同后，预测第六次点击时，两组的**对数损失 ↓** 都会降低吗？

[预测区间与类别集合](calibration.md) · [更多示例](recipes.md) · [配置](config.md) · [语言](languages.md)
