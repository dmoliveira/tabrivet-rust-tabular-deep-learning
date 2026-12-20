# TabRivet を始めよう

花の種類を分類した後、読者ごとに本を推薦します。Git、Rust 1.90 以降、Cargo を用意してください。CPU での学習は Rust だけで実行できます。サンプルデータはプロジェクトに含まれています。

## 1. データを確認する

```sh
{{#include ../design/start.txt:check}}
```

学習用が 90 行、検証用が 30 行であることを確認します。4 つの測定値からアヤメの 3 種類を見分けます。テスト用の 30 行は最後の評価まで使いません。

大きなデータセットは[外付けドライブに保存](config.md#use-an-external-drive)できます。
`TABRIVET_DATA_ROOT` に既存のフォルダーの絶対パスを設定し、
`cargo xtask data-root` で確認します。YAML には `"@data/bike/train.csv"` と書きます。

## 2. 学習を中断して再開する

```sh
{{#include ../design/start.txt:train}}
```

最初のコマンドは重みを 7 回更新したところで停止します。`resume` で重みと行の順序を復元し、続きから学習します。中断中は CSV を変更しないでください。別の実験には新しいディレクトリを使います。

## 3. 評価して予測結果を保存する

```sh
{{#include ../design/start.txt:score}}
```

`best.safetensors` には検証用データで `log_loss` が最も小さかったモデルが入っています。自信を持って間違えるほど損失は大きくなります。一方、正解率 `accuracy` は高いほど良い指標です。

`runs/flowers/predictions.csv` には入力と同じ順序で、予測したクラスと 3 種類の確率が並びます。

`confusion_matrix` の行は実際の品種、列は予測した品種を表します。対角線以外の数値は誤分類の件数です。

`top2.csv` には花ごとに確率の高い順に 2 つの品種が並びます。`top_k_accuracy` の `k = 2` を見ると、正解が上位 2 候補に含まれていた割合が分かります。[英大文字 26 文字でも試してみましょう](classification.md#shortlist-three-letters)。

[手書き数字 1 つに対して候補を 3 つ出してみましょう](ensemble-review.md#shortlist-three-digits)。検証データの画像 414 で、リストの候補を 2 つから 3 つに増やします。どの数字が加わりますか？ 最初の 2 つの候補の確率は変わりましたか？

[ニュースのカテゴリを 3 つ提案してみましょう](class-session.md#follow-one-reader)。
検証データの訪問者 13 について、**Seed 42**、**Seed 7**、**Seed 123** の結果を **Mean** の結果と比べます。
カテゴリごとに 3 つの確率の平均を取ると、初めて候補に入るのはどのカテゴリですか？
読者はそのカテゴリを選びましたか？

[同じ 3 つのカテゴリを提案するのにかかる時間を測ってみましょう](class-speed.md#time-the-same-list)。
**MSNBC · Mean** で **Dense · 512** を選び、**Rows/s** を **Calls/s** で割ります。
結果が 512 を下回るのはなぜですか？

[複数の読者で同じリストを共有してみましょう](row-groups.md#compare-the-batches)。
**MSNBC** と **CSR** を選び、**Whole file** と **32** で **Retained bytes** の値を比べます。
バッチが小さいと、**Grouped** でメモリ使用量が増えることがあるのはなぜですか？

### 1 回の学習で 3 通りの予測を得る

```sh
{{#include ../design/start.txt:shared}}
```

`runs/petals` で、検証データの最初の花が virginica である確率（`probability_2`）を比べます。
`first.csv` はメンバー 0 の予測、`mean.csv` は [3 メンバーの平均](ensemble.md#train-three-members-together) です。

`widths.svg` を開き、花弁の幅が 1.5 cm と 1.6 cm のグループで
[2 件の誤り](groups.md#two-missed-flowers)を探しましょう。各グループの花は何輪ですか？

`cargo notebooks petals` を実行し、[第38課](shared-ensemble.md#try-two-flowers)で
`row` を `1` から `13` に変えましょう。3 メンバーとも花の種類を間違えました。
それぞれが出した確率を平均すると、正しい種類を当てられますか？
Digits の[モデルのサイズを比べましょう](shared-ensemble.md#compare-file-size-and-ram)。
398,880 → 142,680 バイト。テストデータでのログ損失 ↓ は上がりましたか、下がりましたか？

車の評価データで、[単独のネットワークと重みを共有する 3 つのネットワークを比較](tuning.md#compare-one-network-with-three-shared-members)します。
**42 + 7**、**All three** の順に選びます。それぞれ、検証データでの平均ログ損失 ↓ が
小さいのはどちらですか？ シード **123** を加えると結果はどれだけ変わりますか？

### 分類確率を調整する

英字を識別するモデルの[確率を校正](classification.md#adjust-the-probabilities)するには、`calibration.csv` を使います。クラスの順位は変わりません。評価専用の `test.csv` で校正前後の対数損失（**log loss ↓**）を比べます。値が小さいほど良い結果です。

```sh
{{#include ../design/start.txt:probabilities}}
```

`runs/probabilities/before.svg` と `after.svg` を開き、各帯で平均信頼度（円）と正解率（ひし形）を比べてみましょう。[信頼度プロットについて詳しく見る](classification.md#plot-reliability)。

[2 つの手書き数字を比べてみましょう](shared-temperature.md#try-the-same-guess-twice)。
シード **42** で **Fitted** を選びます。モデルは 6 行目も 10 行目も **9** と予測します。
実際に **5** が書かれているのはどちらですか？ 予測の確信度が上がると、
その行の対数損失が大きくなるのはなぜでしょうか？
`cargo notebooks prism` を実行して `digit.svg` を開きます。[679 行目](shared-temperature.md#can-the-first-two-guesses-both-gain-probability)では
4 と 5 の確率がどちらも上がります。確率が最も下がる数字はどれですか？

[2 通りのバッチサイズを比較します](shared-scratch.md#try-two-batch-sizes)。
**Spambase** で **Heap requests** を選び、**Dense · 1** から **Dense · 32**
に切り替えます。**Reuse** では、メール 425 通の処理に必要なメモリ確保の
リクエストが 439 回で済むのはなぜでしょうか？

[同じメールの処理時間を測ります](shared-speed.md#compare-one-call-with-a-batch)。
**Scaled · full** と **Dense · 32** はそのままにします。
**Rows/s** と **Calls/s** を比較します。
呼び出し 1 回あたりの平均行数が 32 行未満になるのはなぜでしょうか？
最後の呼び出しではメールを何通処理するでしょうか？

[固定幅を試します](residual-speed.md#compare-the-two-builds)。
**Spambase** で **Scaled · top 1** と **Rows · 32** を選びます。
**Warm call** と **p99** を比較します。
**Fixed** は両方の指標で 6 回とも勝ちましたか？

[購入者と商品のキーをたどります](shared-categories.md#compare-the-input-buffers)。
**Mean** と **Direct · 1** のまま、バケット数を **256** から **128** に減らします。
**Dense scratch** で呼び出しごとのヒープ確保が 1 回で済むのはなぜでしょうか？

## 4. YAML で本の推薦を設定する

```yaml
{{#include ../examples/shelf/recommend.yaml}}
```

`target` は関連度、`group` は訪問を識別する列、`categorical` はカテゴリとして扱う列です。訪問 ID 順に行を並べ、同じ訪問のデータを学習用と検証用に分けないでください。

```sh
{{#include ../design/start.txt:books}}
```

`runs/books/books.csv` には読者ごとに 2 冊の推薦が、`vectors.csv` には候補ごとに 16 次元のベクトルが出力されます。数値を予測する場合は `examples/mpg/regression.yaml` を試してください。

```sh
{{#include ../design/start.txt:bookmarks}}
```

[レッスン 34](rank-map.md#move-the-second-bookmark) では、どちらのリストでも読者が気に入った本が先頭にあります。もう 1 冊を 5 位から 2 位に上げると、**MAP@5 ↑** は **0.70 から 1.00** に上がりますが、MRR@5 は 1 のままです。手順 2 で `second = 3` に変えると、MAP@3 はどうなりますか？

`cargo notebooks regression` の **RMSE ↓** は燃費の予測誤差をマイル毎ガロンで表します。大きな誤差ほど重く評価され、値は小さいほど良好です。[結果とグラフを見る](evaluation.md)。

[Bench Atlas](bench-atlas.md) で TabRivet、XGBoost、scikit-learn を比較しましょう。
**Bike Sharing** を選び、次に **Warm p95** を選びます。64 行をまとめて送ると
応答にどれだけ時間がかかりますか？ 予測誤差とメモリ使用量のピークも確認しましょう。

[IEEE-CIS](bench-atlas.md#how-many-frauds-can-reviewers-catch) で
**Frauds found** と **ROC-AUC** を比べてください。取引の 1% しか確認できない
場合でも、取引履歴は不正の検出に役立ちますか？

[Olist](bench-atlas.md#which-orders-will-arrive-late) で **Average precision** が
最も高いモデルはどれですか？確認できる注文が 96 件だけの場合も、
そのモデルが最も多くの配送遅延を見つけますか？
[4週間](bench-atlas.md#what-if-we-wait-four-weeks)待つと、配送の遅れを新たに何件確認できましたか？
Route では、[どのラベルを追加すると](bench-atlas.md#which-labels-changed-the-winner)首位が入れ替わりましたか？
[数値をランプ関数で表したとき](bench-atlas.md#do-ramps-help-on-olist)、配送の遅れを 16 件見つけたのはどのモデルですか？

[Concrete](bench-atlas.md#what-if-you-train-again) で **Seed 123** を選びます。
RMSE が小さいのは XGBoost のどちらのバージョンですか？ **Ramps 32** とも比べてみましょう。
[未知の配合](bench-atlas.md#do-ramps-still-help-with-extra-features)では、
検証誤差が最も小さいモデルがテストでも最も良い結果を出しますか？

```sh
{{#include ../design/start.txt:analyze}}
```

`runs/cars.svg` で[相関のヒートマップ](analysis.md)を開きます。車体が重いほど、燃料 1 ガロンあたりの走行距離が短くなる傾向があります（**r = −0.89**）。2 台分の馬力の値が欠けているため、馬力を含むセルの集計対象は 278 台です。

`runs/calendar.svg` で[自転車のレンタルデータ](analysis.md#plot-category-shift)を確認しましょう。7〜9 月に当たるのは、学習用の 547 日のうち 92 日、検証用の 92 日のうち全日です。**83.18%** は月ごとの日数の割合がどれだけ変わったかを表し、予測誤差を示すものではありません。

同じ車の重量と馬力を一緒に入れ替えると、検証用の 58 台で 10 回の入れ替え後、RMSE は平均 5.30 mpg 増加しました。RMSE は低いほど良い指標です。これはモデルがその特徴量にどれだけ依存するかを測るもので、因果関係を示すものではありません。[関連する入力をまとめて入れ替える](embeddings.md#shuffle-related-inputs-together)。

```sh
{{#include ../design/start.txt:shuffle}}
```

[Microsoft Web の検証](msweb.md#when-a-shuffle-helps)では、テキストを入れ替えると NDCG@10 ↑ が平均 0.00045 上がったため、報告されるランキング損失の増加量は負になります。

次は `cargo playbook --peer-votes` を試し、各参照訪問者が見た他の領域に 1 票を分配できるようにします。平均信頼度の代わりにこの方法を使うと、seed 42 で [Microsoft Web の検証](msweb.md#when-a-shuffle-helps)の NDCG@10 ↑ は 0.54914 から 0.56576 に上がりました。[ピア投票のレシピ](peer-votes.md)。

`cargo xtask peer-links --archive` で投票ルールだけを試せます。[各領域のリンクを 10 本に絞る](peer-votes.md#how-many-links-do-you-need)と、グラフの保存容量は元の 15% になり、隠した訪問先を当てた件数は 2,625 件から 2,622 件になりました。

`cargo xtask sparse-inputs --archive` を実行し、MSNBC の検証用データに含まれる同じ訪問者について、[CPU で密形式と圧縮行格納形式（CSR）の入力を比べましょう](sparse-inputs.md#follow-one-visitor)。
バッチサイズ 8,192、1 スレッドで、プロセス全体のピーク RAM 使用量の中央値 ↓ は 10.33 MiB から 7.24 MiB に下がりました。予測結果は同じでした。

`cargo xtask embedding-reuse --archive` を実行し、隠れ層の計算を 2 回行う代わりに、[正規化前の元の埋め込みベクトルを再利用しましょう](embedding-reuse.md#keep-the-original-vector)。
同じ訪問者 37,053 人を対象に、先ほどの CSR の設定で測ると、埋め込みの生成と予測にかかる合計時間の中央値 ↓ は 21.91 ms から 14.40 ms に短縮されました。予測結果は同じでした。

`cargo notebooks shuffle` を実行します。ファイルは 1 月から始まります。最初に選ぶ 32 日分に 7 月のデータは入るでしょうか。
[1、4、18 バッチ分のデータを混ぜて](packing.md#which-days-can-meet)比べましょう。7 月に届くのは 18 バッチの場合だけで、検証データでの平均ポアソン逸脱度 ↓ も最小でした。

[MSNBC の実験](suffix.md#follow-five-clicks)で訪問者 91 を選び、深さを 5 にしましょう。
最後のクリックは `misc` です。訓練データで 5 回のクリックがすべて一致したのは 1 例だけで、次も `misc` でした。
強さを 1 から 100 に上げると、予測の 1 位が `misc`（83.92%）から `local`（58.74%）に変わり、検証データの実際の次のクリックと一致します。
[短い履歴の出現回数](clicks.md#fit-and-reuse-history-counts)が 1 例よりも強く予測に影響することがあります。今回は正解しましたが、いつもそうとは限りません。

`cargo notebooks similar` を実行し、[第19課で一つの文字を追ってみましょう](letter-neighbors.md#follow-a-letter)。
検証データの 9 行目は D です。訓練データで最も近い行の文字は、標準化した入力で比べると H、学習した埋め込みベクトルで比べると D です。
12 行目も試してみましょう。今度は入力で比べたほうが正しい文字を見つけられます。

`cargo notebooks digits` を実行し、[第20課で一つの数字を追ってみましょう](digit-votes.md#follow-a-digit)。訓練データの 3 例に投票してもらいます。検証データの 205 行目では、票を混ぜると誤った 8 が正しい 1 に変わりますが、337 行目では正しい 2 が誤った 1 に変わります。2 行を比べ、次に 48 回と 769 回の探索を比べましょう。どちらも 760 件正解ですが、ログ損失 ↓（低いほど良い）は変わりますか？

`cargo xtask compact-index --archive` を実行し、[2 文字の順位が入れ替わる様子](compact-index.md#when-two-letters-swap)を見てみましょう。Letters の検証データの 1169 行目では、`--index-precision int8` の丸めによって 3 票目が変わり、予測が正解の E から不正解の S に変わります。

`cargo notebooks links` を実行し、[第15課で商品ごとのリンク数を変えてみましょう](graph-sweep.md)。
128 商品を対象に購入者 1 人につき 1 票とすると、検証データの recall@50 ↑ は 50 本で最高（70.84%）でした。
一方、並べ替え前の NDCG@10 ↑ は 5 本で最高（0.3180）でした。どちらも値が高いほど良好です。

`cargo notebooks trolley` を実行してみましょう。同梱の 128 商品を検索してから上位 5 件を絞り込むと、購入者 0 におすすめできる商品は 1 件も残りません。条件を満たす 102 商品だけを検索すると、5 件見つかります。Int8 を使うと、5 位から 4 位に上がるのはどの商品でしょうか？ [第39課で試してみましょう](dense-filter.md#try-the-search-in-rust)。
ステップ 7 では、ゼロ以外の値だけを列番号と一緒に保存しても、スコアは同じです。[この方法なら必ずメモリを節約できるでしょうか？](csr-cosine.md#when-does-csr-save-space)

`cargo xtask repeats --archive` を実行し、[初回購入の的中数を比べましょう](repeats.md)。
2,877 商品で再購入ボーナスを 1 にすると、上位 10 件で初回購入を 28 件予測できました。
3 枠に 1 枠をその人がまだ買っていない商品に割り当てると、297 件に増えました。
`cargo notebooks repeats` を実行し、128 商品で[同じルールを RankNet と組み合わせてみましょう](repeats.md#let-ranknet-fill-the-shelf)。
上位 10 件での初回購入の的中数は 366 件から 463 件に増えました。

`cargo run --example history` で[購入者 0 の履歴を見てみましょう](retail.md#follow-one-shopper-across-windows)。
8 月 1 日時点で、履歴にある 21 商品のうち 10 商品は直前の 30 日間に購入したものです。
`-- --within-days 8` を追加すると、何商品が該当しますか。

10 月 1 日時点の[購入履歴を 3 行取得しましょう](retail.md#look-up-one-shopper)。
購入者 0 の同じ履歴が 2 回表示され、その間に `1,3976,,` が入るのはなぜでしょうか。

```sh
{{#include ../design/start.txt:counts}}
```

`--products 128` を追加して[購入記録だけを読み込みます](retail.md#work-from-events-alone)。
商品名がなくても同じ CSV が得られますか。
次に `--max-events 79149` を追加します。[何件目で上限を超えますか。](purchase-csv.md#try-eight-receipts)

[レシート8枚の例](purchase-csv.md#export-every-earlier-buyer)で `--all-shoppers` を試してみましょう。
2日目と5日目で、顧客8の行番号が変わるのはなぜでしょうか。

[リクエストごとにおすすめの一覧を作ります](live-profiles.md#move-the-date)。
`--before 304` を `--before 365` に変えると、購入者 3976 の一覧で
商品 116 が先頭に来ます。なぜでしょうか。日付を 372 に変えてみましょう。
`no_candidates` と `no_profile` はどう違いますか。

```sh
{{#include ../design/start.txt:live}}
```

[顧客 9 のプロフィールに含まれる単語をたどってみましょう](inverted-cosine.md#follow-one-word)。
推薦候補のうち、プロフィールと共通の単語がある商品は 36 点だけです。
スコアが 0 の玄関マット（ID 0）が 37 位に入るのはなぜでしょうか。
`--explain 22` に変えてみてください。

```sh
{{#include ../design/start.txt:postings}}
```

[スコアが正の商品のみを残します](live-profiles.md#stop-at-the-last-positive-score)。
顧客 598 の結果が `no_profile` ではなく `no_positive` になるのはなぜでしょうか。

[タイルの幅](inverted-cosine.md#reuse-32-product-sums)を 32 から 1 に変えてみましょう。
リストの参照回数が 104 回から 3,120 回に増えても、玄関マットが 37 位のままなのはなぜでしょうか。

`cargo notebooks buckets` を実行し、第 31 課で[2 つの商品を比べてみましょう](hash-buckets.md#follow-two-products)。
バケット数が 256 のとき、購入者 203 の 2 つのキーはどちらもバケット 159 に入ります。
**Hash 1,024** に切り替えると、再購入の確率が高いのはどちらですか。XGBoost の決定木でも同じ結果になりますか。

`cargo xtask decay --archive` を実行し、[最近の購入を重視してみましょう](decay.md#compare-the-same-buyers)。
2,877 商品を対象に 10〜11 月の購入を予測すると、38 人の買い物客で上位 10 件の初回購入の的中数が 0 件から 1 件以上に増えました。
**Over 30 days ago** を選ぶと、そのうち 36 人は前回の購入から 30 日を超えていたと分かります。なぜ NDCG@10 ↑ は下がったのでしょうか。

[在庫のある 8 商品](features.md#recommend-only-available-products)で試してみましょう。
購入者 0 へのおすすめの 1 位はランチバッグです。`--within` のリストから `4` を外して
もう一度実行すると、どの商品が新たに上位 3 位に入りますか？

[コサイン類似度と BM25 を比べましょう](buyer-bm25.md#who-gets-a-match)。
商品数は 2,877、**All**、**First-time** のまま **Top 20** を選びます。
どちらの方法も、617 人が初めて買う商品を少なくとも 1 つ当てました。
両方の方法で予測が当たったのは何人でしょうか。

`cargo notebooks snap` を実行します。[顧客 2738](buyer-bm25.md#follow-shopper-2738) の
表示を **Top 4** から **Top 5** に切り替えます。カードゲームが出てくるのはどちらの方法でしょうか。

[3 人の顧客と候補に入らなかった皿の例](sparse-reports.md#try-three-shoppers)を試してみましょう。
3 番目の候補のスコアは **−1** です。この候補を加えると、再現率 ↑ が
**16.7% から 33.3%** に倍増するのはなぜでしょうか。

```sh
{{#include ../design/start.txt:sparse_reports}}
```

[レポートの処理時間を比べます](sparse-reports.md#how-long-does-a-report-take)。
商品数は **2,877**、スコアは **Full** のまま、**Discovery** から **Ranking** に切り替えます。
CSR が読み飛ばせる 300,039 件のスコアは、どの顧客のものでしょうか？

`cargo xtask hybrid-age --archive` を実行し、[テキスト検索だけを変更してみましょう](hybrid-age.md#change-one-search)。
2,877 商品を対象に、**Text** と **Recall@50** ↑ を選びます。
テキスト検索でのみ最近の購入を重視すると、再現率は 30.35% から 31.23% に上がりました。
128 商品に切り替えても、再現率は上がるでしょうか。

`cargo notebooks diversity` を実行し、[レッスン 18](diversity.md#move-the-red-clock) で赤い時計の順位を確認しましょう。
テキストの類似度に対するペナルティを 8 にすると、ある買い物客の棚で赤い時計が 2 位から 5 位に下がります。
検証用の全棚でテキストの平均重複度 ↓ が 0.1195 から 0.1012 に下がります。
同じ棚に似た商品が並びにくくなる一方で、順位付けの精度はわずかに落ち、検証時の NDCG@10 ↑ は 0.5131 から 0.5071 に下がります。

## 5. 予測区間を確認する

アワビの殻の輪紋の数を予測します。`calibration.csv` で区間の幅を決め、`test.csv` で被覆率を測ります。どちらのファイルも学習やモデルの選択には使いません。

```sh
{{#include ../design/start.txt:intervals}}
```

`runs/rings/regions.csv` の `lower` と `upper` は下限と上限です。`coverage` は実測値が区間に入った行の割合です。目標の 90% は全体に対するもので、個々の予測を保証するものではありません。

貝殻ごとに予測区間の幅を変えるには、`--upper-model` で
[2 つの分位点回帰モデル](calibration.md#vary-the-width-by-row)を組み合わせます。

`cargo notebooks robust` を実行し、[レッスン 17 の頑健性テスト](robust.md)を試しましょう。
この人工的なストレステストでは、学習データの輪紋数を 20 件ごとに 10 倍します（122 ラベル）。
変更していない同じ 453 個の貝殻について、3 つのシードで検証 RMSE の平均を比べると、MSE での学習は 4.32 輪、Huber δ=0.25 での学習は 2.09 輪です。RMSE ↓ は低いほど良い指標です。
元のラベルでは MSE が勝ちました。

同じ改変済みラベルと Huber δ=0.25 を使うと、[頑健なスケーリング](scaling.md)で検証 RMSE の平均が 2.086 輪から 2.017 輪に下がりました。`cargo xtask robust --scaling --archive` で確認できます。

今度は δ を固定する代わりに、`training` に `huber_cutoff: 1.0` を指定して、[Huber 損失の切り替え点を 1 輪に固定](scaling.md#hold-the-cutoff-at-one-ring)してみましょう。同じ改変済みの輪数データで、検証 RMSE の平均（低いほど良い）は標準スケーリングの 2.058 輪から頑健なスケーリングの 2.017 輪に下がりました。3 つのシードすべてで頑健なスケーリングが優位でした。

`cargo notebooks classification` を実行すると、品種ごとの誤分類を確認できます。
[Rust ノートブック](notebooks.md)では、テストデータを使わず、同じ乱数シードで[設定を比較](tuning.md)することもできます。

## 6. Rust で予測を追い、ベンチマークを読む

```sh
{{#include ../design/start.txt:signals}}
```

[第23課で電力使用量を追ってみましょう](energy.md#follow-a-reading)。検証データの `t=1011` と `t=1017` を比べると、実測値は 870 Wh から 110 Wh に下がります。どちらも予測の起点は `t-6` です。予測誤差 ↓ は小さいほど良好です。

[第24課で動作の記録を見比べましょう](motion.md#follow-a-window)。`row = 173` と `row = 0` はどちらも同じ人が立っている区間です。モデルは 173 番を「座っている」と誤判定しました。正解率 ↑ は高いほど良好です。

学習用と検証用の両方に同じ人のデータがあるでしょうか？ `group-folds` の出力で確認しましょう。フォールド 0 では、3 人分の 1,078 区間を検証に使います。学習用の 4,884 区間はすべて残りの 14 人のデータです。[人ごとに分ける場合と行ごとにランダムに分ける場合を比べましょう](folds.md)。

[`audit-labels`](time-folds.md#which-labels-are-missing) で `--test-start 20` を `--test-start 21` に変えてみましょう。どの注文の配達結果が加わると、検証時点で確認できた配達の遅延率が 0% から 50% に上がりますか？

`time-folds` の例では、15:30 に 16:30 の電力使用量を予測します。[両方の間隔を 4 行に縮めてみましょう](time-folds.md#move-the-clock)。モデルの選択に使う最後の測定値が届くのは 15:40 で、予測時刻に 10 分遅れます。

両方の間隔を 5 行に戻して `backtest` を実行し、[5 週間のレポート](time-folds.md#fit-and-score-all-five-weeks)で `pooled` と `equal_fold` を比べてみましょう。RMSE ↓ は 90.03 Wh から 89.60 Wh に変わるのに、MAE ↓ は 48.58 Wh のままなのはなぜでしょうか。

元の CSV で [`score-folds`](time-folds.md#rescore-the-saved-forecasts) を実行してみましょう。
評価がデータの 7,630 行目から始まるのはなぜでしょうか。先頭の 7,629 件は過去の測定値です。
`rows` が予測した 5,040 件だけを数えていることを確かめてください。

[出力ファイルの 2,017 件目](score-folds.md#match-a-prediction-to-a-reading)を選び、
**Expanding** から **Rolling** に切り替えてみましょう。
実測値は 640 Wh のままなのに、予測値が変わるのはなぜでしょうか。

[ベンチマークアトラスで Online Retail のテスト結果を確認しましょう](atlas-ranking.md#online-retail)。候補は 428,928 件です。購入者ごとに分けた 3,351 グループのうち、実際に購入した商品を含む 1,521 グループだけが NDCG@10 ↑（高いほど良い）の評価対象です。

## 7. 確認する件数を決める

```sh
{{#include ../design/start.txt:review}}
```

どちらの課でもシードを 42 に固定し、検証データだけを使います。[第25課](spam.md#choose-a-review-budget)では、Spambase のメール 875 通のうち 10% を確認しましょう。選んだ 87 通のうち 86 通が迷惑メールです（適合率 ↑）。それでも迷惑メール全 333 通の 25.83% にすぎません（再現率 ↑）。`review_percent = 20` にすると、333 通のうち 173 通が見つかります。

[第26課](bank.md#follow-the-calls)の Bank では、モデルが一度も `yes` と予測しないのに、正解率 ↑ は 88.93% です。実際には、後の期間の通話 8,238 件のうち 912 件で申し込みがありました。`parts = 3` を `parts = 2` に変え、予測した申し込み件数と実際の件数を比べましょう。

[全体で 1 つのリストと曜日別の 5 つのリストを比べてみましょう](groups.md#one-queue-or-five)。
上位 10% を確認すると、曜日別では 109 件、全体では 107 件の契約が見つかります。
50% まで確認すると、どちらが多くなりますか。

[CSV の読み込み時間の比較](analysis.md#compare-the-same-csv-twice)で
**Bank · Grouped** を選びます。1 回目と 4 回目の両方で **Reuse** のほうが
速いでしょうか。`cargo xtask csv-speed --archive` で全 6 組の結果を確認できます。

次は Spambase で別々に学習した 3 つのモデルの予測確率を平均します。

```sh
{{#include ../design/start.txt:inbox}}
```

`runs/inbox/budgets.svg` を開きましょう。[全体を 1 つのリストにまとめて](ensemble-review.md#where-did-20-places-go)上位 10% を確認すると、87 通のうち 86 通が迷惑メールです。81 グループのそれぞれで上位 10% を選ぶと、確認するメールが合計 67 通に減るのはなぜでしょうか。

## 8. RankNet が比較する店の組み合わせを調べる

```sh
{{#include ../design/start.txt:preferences}}
```

シードを 42 にすると、最初の更新には利用者 `U1010` の評価が使われます。8 店から 2 店を選ぶ組み合わせは 28 通りです。RankNet は同点の 11 組を除き、残り 17 組の比較結果を 1 回の更新に使います。

最初のペア `[71, 74]` は、0 から数えたデータの行番号です。行 71（評価 1）が行 74（評価 0）に勝ちます。[第05課](rank-pairs.md#follow-one-update)で `update = 72` に変えて、利用者が 8 人だけの小さなブロックを確認しましょう。

`cargo xtask rank-weighting --archive` を実行し、[同じペアで両方の方法を試しましょう](rank-weighting.md#try-the-same-pairs)。上位での順位の入れ替えに大きな重みを付けても、ランキングが良くなるとは限りません。Online Retail の検証では Swap が選ばれましたが、3 つのシードでのテスト結果を平均すると、NDCG@10 ↑ は 0.45724（Uniform）から 0.45666（Swap）にわずかに下がりました。値が高いほど良い結果です。

### いつ学習を止めるか

```sh
{{#include ../design/start.txt:stopping}}
```

`runs/diner-stopping/report.json` で、2 つの設定のシード 123 の結果を比べましょう。
`best_epoch` は採用したエポック、`completed_epochs` は改善を待った期間を含む総エポック数です。
`min_delta: 0.01` にすると、学習は 16 エポックから 6 エポックに短縮されました。
検証データの **NDCG@10 ↑** は 0.8821 から 0.8573 に下がりました。高いほど良いスコアです。
[初めての利用者へのおすすめはどう変わったでしょうか。](stopping.md#did-shorter-training-help)

2 番目のコマンドは、再学習せずに[付属のログを読み取ります](stopping.md#replay-a-saved-run)。
`patience: 0` では 17 エポック目のスコアが必要です。
ログは 16 エポック目までしかないため、`insufficient_history` と表示されます。

### 学習は何回必要？

```sh
{{#include ../design/start.txt:search}}
```

プレビューでは学習を実行しません。探索用のシードを `2026` にすると、12 通りの設定から **1、3、6、8** 番が選ばれます。
各設定で同じ 3 つの学習用シードを使うので、`fits` は 36 回ではなく **12** 回です。
[4 通りだけ試すと、どの設定を見逃すでしょうか？](tuning.md#what-did-four-trials-miss)

[探索を 2 回に分けて](tuning.md#finish-a-search-in-stages)実行してみましょう。

```sh
{{#include ../design/start.txt:recovery}}
```

最初のコマンドは 6 回の学習を終えて一時停止します。`next_trial: 6` と
`next_seed: 42` を確認してください。次のコマンドは保存済みの 6 個のモデルを
検証し、残りの 6 個を学習して、設定 **6** を選びます。設定 1 と 3 の結果には
`recovery: "reused"` と表示されます。

[所要時間とメモリ使用量を比べてみましょう](tuning.md#how-much-work-does-recovery-save)。
最初からやり直す場合に比べ、再開すると中央値で **2.93 秒** 短縮できました。
保存済みの 6 モデルが使ったのは、全 88 エポックのうち 30 エポックだけです。なぜでしょうか。

次に[探索する設定を 6 通りに増やします](tuning.md#grow-a-completed-search)。
12 個のモデルは新しいフォルダにコピーされます。追加で学習するのは設定 4 と 10 だけです。
前回の最高スコアを上回るのはどちらでしょうか。

```sh
{{#include ../design/start.txt:extend}}
```

[それぞれの探索で選ばれた設定を比較しましょう](tuning.md#is-it-faster-to-extend-the-search)。
探索の拡張には **1.72 秒**、すべての再学習には **4.19 秒**かかりました。
平均では設定 10 が上回ります。シード 42 で飲食店の順位付けがより正確なのはどちらでしょうか。

設定 10 の 3 つのモデルで各飲食店にスコアを付けてから、[平均スコア順に並べましょう](ensemble.md#rank-the-mean-score)。

```sh
{{#include ../design/start.txt:rankmean}}
```

検証データの NDCG@10 ↑ は、統合したリストでは **0.8687**、3 モデルの評価値の平均は **0.8658** です。高いほど良いスコアです。
`runs/diner-six/top3.csv` で `U1004` へのおすすめの 1 位はどの店でしょうか。

28 人全員の候補を[同じ Rust セッションで順位付け](ensemble.md#serve-one-diner-at-a-time)し、
84 件のおすすめを CSV と比べてみましょう。`U1004` の候補で同じ点数になった 2 店はどれでしょうか。

```sh
{{#include ../design/start.txt:rankserve}}
```

[同じ 3 モデルで `k=10` の結果を比べましょう](ensemble-session.md#compare-one-request)。
**Restaurants · Rows** を選ぶと、モデルの読み込み後の処理時間が
1 件あたり 6.63 µs から 5.76 µs に短縮されたことがわかります。
**Peak RAM** に切り替えてみましょう。6 回ともメモリ使用量が少なかったのは
どちらの方法ですか。どちらの指標も小さいほど良い値です。

### 1 人に 3 店ずつおすすめする

モデルを学習させてから、[1 人分ずつ候補の店を順位付けしましょう](ranking.md#serve-one-list-at-a-time)。

```sh
cargo tabrivet train examples/restaurants/ranking.yaml --run runs/dining
cargo run --no-default-features --example rank_session -- runs/dining/best.safetensors
```

`U1004` の最初の結果を見てください。入力リストで 8 番目（`index = 7`）だった店 `135106` が 1 位です。スコアが同じ場合は、入力で先に出てくる行が優先されます。

次に `venue.yaml` で[店舗 ID を追加](rank-inputs.md#try-two-restaurant-models)し、出力の最初と最後の行を比べてください。入力チャネルは 38 から 169 に増えますが、64 ビットの Mac で各セッションが確保するバッファはどちらも 224 バイトです。

## 9. 上位 10 件に入る商品を調べる

```sh
{{#include ../design/start.txt:shoppers}}
```

[第27課](shoppers.md#follow-the-purchase)では、Online Retail の検証データ（シード 42）で順位を比べましょう。好みの似た購入者を最大 200 人まで集めて票を加えると、購入者 1754 では商品 115（紅茶用グラス）が 17 位から 9 位に上がり、購入者 1512 では商品 53（ランチバッグ）が 10 位から 12 位に下がります。

得点に反映されるのは 1～10 位だけです。NDCG@10 ↑ は高いほど良い指標です。ビューアで `Gain` と `Loss` を切り替えるか、ステップ 2 で `shopper`、`product`、`k` を変えてみましょう。変わるのは票の表示だけです。

## 10. どの周波数で音が最も大きくなる？

`cargo notebooks airfoil` を実行します。
検証データの [15 番目の周波数掃引](airfoil.md#follow-a-sweep)で、実測値と同じく 4,000 Hz でピークを迎えるのは `Raw` と `Logged` のどちらでしょうか。
[第28課](notebooks.md)のステップ 5 で `sweep = 12` に変更し、そのセルだけを再実行しましょう。
200 Hz ではどちらの予測が実測値に近いですか。

`cargo notebooks ramps` を実行し、第 32 課で [Airfoil の 500 Hz の測定値を追ってみましょう](piecewise.md)。
`examples/airfoil/ramp5.yaml` の `piecewise_bins` では、周波数を 5 本のランプ関数で表します。
ステップ 4 で `i = 3`（400 Hz）に変えると、どの関数の値が変わりますか？

ステップ 5 で、訓練データの最低周波数を下回ると 5 つの値がすべて 0 のまま、最高周波数を上回るとすべて 1 のままになることを確認しましょう。
`examples/piecewise.rs` の `None` でも 5 つの値はすべて 0 ですが、欠損フラグは 0 から 1 に変わります。
検証データの RMSE ↓（dB）は小さいほど良い値です。

`cargo notebooks ensemble` を実行し、第 33 課のステップ 3 で [3 つの予測値を比べてみましょう](ensemble.md)。
`row` を `1` から `17` に変え、そのセルをもう一度実行します。
行番号 17 のマイクの測定値（110.515 dB）に近いのは、シード 42 の予測値と 3 つの予測値の平均のどちらですか？
絶対誤差は小さいほど良い値です。

## 11. ロボットがバンドに加入！ どの面に載せる？

`cargo notebooks headlines` を実行します。[第29課](notebooks.md)の見出しは 16 件とも架空のものです。
`Robot joins band on stage` から `on stage` を削って、[見出しを書き換えてみましょう](headlines.md#rewrite-the-headline)。
モデルが知っている単語の一覧から、どの単語が消えますか。`entertainment` を追い抜くのはどの分野でしょうか。

答え合わせ：`stage` が消え、`technology` が首位に立ちます。

## 12. スープの感想が 2 件。モデルは違いを見分けられる？

`cargo notebooks reviews` を実行します。[第30課](notebooks.md)で、架空のレストランの口コミ
`Delightful soup` と `Disappointing soup` を[試してみましょう](reviews.md#try-a-review)。
どちらにもモデルが知っている単語がないため、単語だけで判定すると、好意的な口コミである確率はどちらも **50.37%** です。
連続する 3 文字の組も加えると、どちらの確率が高くなりますか。それはなぜでしょうか。

答え合わせ：`Delightful soup` が **94.01%** で、もう一方は **3.14%** です。
`Delightful` の `del`、`eli`、`lig` は、学習時に出てきた `delights` にも含まれています。

```sh
{{#include ../design/start.txt:bundle}}
```

[保存したモデルを確認しましょう](bundles.md)。**84 個の単語**と**349 種類の連続する 3 文字の組**を使っています。
`labels` の 2 番目は `positive` です。`runs/soup.csv` を開き、`p_positive` 列の最初の 2 件を確認してください。

同じ Rust セッションで [3 件のメッセージを試しましょう](messages.md#try-three-messages)。
最後に最初のメッセージをもう一度送ります。1 件目と 3 件目の `p_positive` は同じ値になるでしょうか。

```sh
{{#include ../design/start.txt:messages}}
```

はい、どちらも **94.01%** です。2 件目は **3.14%** です。

[確率とベクトルを一度に求めましょう](text-pair.md#read-the-two-scores)。
`runs/soup-vectors.csv` の `embedding_0` と `embedding_1` を比べてください。
2 件目のレビューでは、どちらのスコアが高いでしょうか。

```sh
{{#include ../design/start.txt:withvector}}
```

否定的な評価を表す `embedding_0` が **1.71** で、肯定的な評価の
**−1.71** より高くなります。[呼び出しが 1 回と 2 回の場合を比べましょう](text-pair.md#compare-one-message)。
6 月の見出しを ReLU 32 で処理すると、呼び出しを 1 回にまとめることで、
ウォームアップ後の 1 件あたりの時間が **37.25%** 短縮されました。

```sh
{{#include ../design/start.txt:groups}}
```

`runs/focus.svg` を開き、[6 件のレビューを話題別に比べましょう](groups.md#six-reviews)。
`dish` では 4 件すべてを正しく分類できましたが、`mixed` では 2 件のうち
1 件だけでした。**対数損失 ↓** が大きいのはどちらでしょうか。

**どちらの見出しが先に表示される？**

[架空の見出し 6 件を BM25 で検索してみましょう](story-search.md#try-three-queries)。
`runs/harbor.csv` を開きます。`Ferry` で検索すると、なぜ `index` 列に
4 より先に 2 が表示されるのでしょうか。`Orchard` の結果が 1 行もないのはなぜでしょうか。

```sh
{{#include ../design/start.txt:story}}
```

フェリーに関する 2 件の見出しのスコアは、どちらも **1.112357** です。
同点なら、カタログで先に出てくる行が優先されます。
`Orchard` を含む見出しはないので、`empty_lists` は **1** です。

[実際のニュースの検索結果を比べてみましょう](story-search.md#follow-one-query)。
6 月のクエリ 0 では、どちらの方法でも上位 5 件のうち 2 件が同じ出来事を扱っています。
上位 10 件まで表示すると、さらに 2 件見つかるのはどちらの方法でしょうか？

[3 つの BM25 検索エンジンで見出し 14936 を追ってみましょう](story-engines.md#follow-one-title)。
なぜ 10 位から 9 位に上がるのでしょうか？ 見出し 3859 よりも高いスコアを
付けたのは `bm25` ライブラリだけです。ほかの 2 つでは同点になり、ID の小さいほうが先に並びます。

[Unique カタログで上限を 3 MiB に設定してみましょう](story-build.md#choose-a-limit)。
BM25 のインデックスは上限内に収まります。同じ見出しでも TF-IDF ではなぜ 395,272 バイト余分に必要なのでしょうか？

[インデックスを保存して、もう一度検索してみましょう](story-search.md#save-the-index-for-later)。
`text query` はカタログの代わりにインデックスを読み込みます。
`runs/reopened.csv` と `runs/harbor.csv` を比べてください。
4 件の結果は、スコアも同点のときの順序も一致するはずです。

```sh
{{#include ../design/start.txt:savedstory}}
{{#include ../design/start.txt:harbor}}
```

[第37課](story-search.md#try-three-queries)の手順 5 で、`Ferry` を `Harbor lighthouse` に変えてみましょう。
行 0 と行 2 の記事はすでに読んだので、検索対象から外します。
残った見出しのうち、どの 2 件が上位に来るか予想してみましょう。

今度は[行 1、3、4 だけを検索](story-search.md#search-only-available-titles)します。
`runs/available.csv` で 2 位に入った見出しはどれですか？

```sh
{{#include ../design/start.txt:within}}
```

## 13. 鐘の音は何秒続く？

架空の鐘が 6 秒、6 秒、2 秒、10 秒鳴りました。入力は毎回同じです。4 回とも同じ長さを予測するなら、何秒にしますか。

```sh
{{#include ../design/start.txt:bells}}
```

2 つの `seconds.csv` を比べてみましょう。重みなしで実測した予測値は **6 秒**でした。
`training.weight_column: share` を指定した例では、4 行が 1 バッチに収まります。
最初の 2 行の重みはゼロで、10 秒の行の重みは 2 秒の行の 3 倍です。最適な予測値は **(2 + 3 × 10) / 4 = 8 秒**です。

なぜ **RMSE ↓** は 3 秒から約 3.61 秒に増えたのでしょうか。検証では 3 秒と 9 秒を同じ重みで扱うからです。[重みを変えてみましょう](row-weights.md#change-one-weight)。
`skip.yaml` では最初の 2 行だけで 1 バッチになります。最初のバッチがスキップされ、更新が 1 回になるか確かめてください。

[レッスン 35](weighted-evaluation.md#count-the-listeners) では、2 つの予測値は変えません。録音ごとに 1 票と数えると、予測値が 8 秒のときの **RMSE ↓** は 3.606 秒です。3 秒の録音を聞いた人は 1 人、9 秒の録音を聞いた人は 3 人です。聞いた人 1 人につき 1 票と数えると、RMSE は 2.646 秒に下がります。`--prediction short` を試してみましょう。予測値が 6 秒だと、どちらの数え方でも RMSE が 3 秒になるのはなぜでしょうか。

```sh
{{#include ../design/start.txt:listeners}}
```

[レッスン 36](cross-validation.md#nine-trips-two-stops) では、案内板にいつも「バス到着まであと 4 分」と表示されます。
Market では 8 回とも予測が 1 分ずつ外れ、Hill では唯一の予測が 7 分外れました。
全 9 回をまとめた **RMSE ↓** は 2.517 分、停留所ごとの RMSE の平均は 4 分です。
平方根を取る前に両方の停留所に同じ重みを与えると 5 分になります。
`--equal-groups stop` を指定すると、停留所ごとにバスを待った回数を自動で数えます。
画面上の演習で Hill の誤差を 1 分に変えて、3 つの値が一致することを確かめましょう。

```sh
{{#include ../design/start.txt:stops}}
```

`cargo xtask sections --archive --by-section` を実行し、[ニュースの 2 つの欄を比べてみましょう](sections.md#follow-one-section)。
学習データでは、5 回目のクリックで `frontpage` を開いた人は **29,826 人**、`bbs` を開いた人は **401 人**です。
各欄の重みの合計をそろえると、6 回目のクリックを予測する際の **対数損失 ↓** は両方のグループで下がるでしょうか。

[予測区間とクラス集合](calibration.md) · [その他の例](recipes.md) · [設定](config.md) · [言語](languages.md)
