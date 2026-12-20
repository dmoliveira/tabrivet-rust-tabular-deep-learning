# TabRivet 시작하기

꽃의 종류를 분류한 다음 독자별로 책을 추천해 봅니다. Git, Rust 1.90 이상과 Cargo를 설치하세요. CPU 학습은 Rust로 실행되며 예제 데이터는 프로젝트에 들어 있습니다.

## 1. 데이터 확인하기

```sh
{{#include ../design/start.txt:check}}
```

학습용 데이터 90행과 검증용 데이터 30행을 확인하세요. 모델은 네 가지 측정값으로 붓꽃 세 종류를 구분합니다. 테스트용 30행은 최종 평가에만 사용하세요.

대용량 데이터는 [외장 드라이브에 저장](config.md#use-an-external-drive)할 수 있습니다.
`TABRIVET_DATA_ROOT`에 기존 폴더의 절대 경로를 지정하고 `cargo xtask data-root`로
확인하세요. YAML에는 `"@data/bike/train.csv"`처럼 적습니다.

## 2. 학습 중단하고 재개하기

```sh
{{#include ../design/start.txt:train}}
```

첫 번째 명령은 가중치를 일곱 번 갱신한 뒤 멈춥니다. `resume`은 가중치와 행 순서를 복원하고 중단한 지점부터 학습을 이어 갑니다. 중단한 동안 CSV 파일을 수정하지 마세요. 새 실험에는 새 디렉터리를 사용하세요.

## 3. 평가하고 예측 결과 저장하기

```sh
{{#include ../design/start.txt:score}}
```

`best.safetensors`에는 검증 데이터에서 `log_loss`가 가장 낮은 모델이 저장됩니다. 틀린 답에 높은 확률을 줄수록 손실이 커집니다. `accuracy`는 정답을 맞힌 비율로, 높을수록 좋습니다.

`runs/flowers/predictions.csv`에서 입력 순서대로 예측한 클래스와 세 클래스의 확률을 확인하세요.

`confusion_matrix`에서 행은 실제 품종을, 열은 예측한 품종을 나타냅니다. 대각선 밖의 숫자는 잘못 분류한 꽃의 수입니다.

`top2.csv`에는 각 꽃에 대해 확률이 가장 높은 두 품종이 표시됩니다. `top_k_accuracy`에서 `k = 2`를 보면 두 후보 중에 정답이 포함된 비율을 알 수 있습니다. [알파벳 대문자 26개로도 실습해 보세요](classification.md#shortlist-three-letters).

[손으로 쓴 숫자 하나에 대해 후보 세 개를 확인해 보세요](ensemble-review.md#shortlist-three-digits). 검증 데이터의 414번 이미지에서 목록의 후보를 두 개에서 세 개로 늘리세요. 어떤 숫자가 새로 나타나나요? 처음 두 후보의 확률이 달라졌나요?

[뉴스 섹션 세 개를 추천해 보세요](class-session.md#follow-one-reader).
검증 데이터의 13번 방문자에 대해 **Seed 42**, **Seed 7**, **Seed 123**의 결과를 **Mean**의 결과와 비교하세요.
섹션별로 세 확률의 평균을 냈을 때만 나타나는 섹션은 무엇인가요?
독자가 그 섹션을 선택했나요?

[같은 뉴스 섹션 세 개를 추천하는 데 걸리는 시간을 재 보세요](class-speed.md#time-the-same-list).
**MSNBC · Mean**에서 **Dense · 512**를 선택한 다음 **Rows/s**를 **Calls/s**로 나누세요.
왜 결과가 512보다 작을까요?

[여러 독자가 하나의 목록을 공유하도록 해 보세요](row-groups.md#compare-the-batches).
**MSNBC**와 **CSR**을 선택한 다음 **Whole file**과 **32**의 **Retained bytes** 값을 비교하세요.
배치가 작을 때 **Grouped**가 메모리를 더 많이 쓸 수 있는 이유는 무엇인가요?

### 한 번 학습해 세 가지 예측 얻기

```sh
{{#include ../design/start.txt:shared}}
```

`runs/petals`에서 검증 데이터의 첫 번째 꽃이 virginica일 확률(`probability_2`)을 비교하세요.
`first.csv`는 멤버 0의 예측값이고 `mean.csv`는 [세 멤버의 평균값](ensemble.md#train-three-members-together)입니다.

`widths.svg`를 열고 꽃잎 너비가 1.5cm와 1.6cm인 두 그룹에서
[잘못 예측한 꽃 두 송이](groups.md#two-missed-flowers)를 찾아보세요. 각 그룹에는 꽃이 몇 송이씩 있나요?

`cargo notebooks petals`를 실행하세요. [38과](shared-ensemble.md#try-two-flowers)에서
`row`를 `1`에서 `13`으로 바꿔 보세요. 세 멤버 모두 꽃의 종류를 틀렸습니다.
각 멤버가 예측한 확률의 평균을 내면 꽃의 종류를 맞힐 수 있을까요?
Digits의 [모델 크기를 비교하세요](shared-ensemble.md#compare-file-size-and-ram).
398,880 → 142,680바이트. 테스트 데이터에서 로그 손실 ↓은 늘었나요, 줄었나요?

자동차 평가 데이터로 [단일 네트워크와 가중치를 공유하는 네트워크 세 개를 비교하세요](tuning.md#compare-one-network-with-three-shared-members).
**42 + 7**을 선택한 다음 **All three**로 바꿔 보세요. 각각 어떤 모델의
평균 검증 로그 손실 ↓이 더 낮나요? 시드 **123**을 추가하면 결과가 얼마나 달라지나요?

### 분류 확률 조정하기

`calibration.csv`로 영문자 인식 모델의 [예측 확률을 보정하세요](classification.md#adjust-the-probabilities).
신뢰도는 달라져도 클래스 순위는 그대로입니다. 평가용으로 따로 둔 `test.csv`에서
보정 전후의 로그 손실(**log loss ↓**)을 비교하세요. 값이 작을수록 좋습니다.

```sh
{{#include ../design/start.txt:probabilities}}
```

`runs/probabilities/before.svg`와 `after.svg`를 열어 각 구간의 평균 신뢰도(원)와 정확도(마름모)를 비교해 보세요. [신뢰도 그래프 더 알아보기](classification.md#plot-reliability).

[손으로 쓴 숫자 두 개를 비교해 보세요](shared-temperature.md#try-the-same-guess-twice).
시드를 **42**로 두고 **Fitted**를 선택하세요. 모델은 6번째 행과 10번째 행을
모두 **9**로 예측합니다. 실제로 **5**가 쓰인 행은 어느 쪽인가요?
모델의 확신이 커질수록 그 행의 로그 손실이 커지는 이유는 무엇인가요?
`cargo notebooks prism`을 실행하고 `digit.svg`를 여세요. [679번째 행](shared-temperature.md#can-the-first-two-guesses-both-gain-probability)에서는
4와 5의 확률이 모두 올라갑니다. 확률이 가장 많이 떨어지는 숫자는 무엇인가요?

[두 배치 크기를 비교해 보세요](shared-scratch.md#try-two-batch-sizes).
**Spambase**에서 **Heap requests**를 선택하고 **Dense · 1**을 **Dense · 32**로
바꿔 보세요. **Reuse**로 이메일 425통을 처리할 때 메모리 할당 요청이
439번이면 충분한 이유는 무엇인가요?

[같은 이메일을 처리하는 데 걸리는 시간을 재 보세요](shared-speed.md#compare-one-call-with-a-batch).
**Scaled · full**과 **Dense · 32** 설정을 그대로 두세요.
**Rows/s**와 **Calls/s**를 비교해 보세요.
호출당 평균 행 수가 32행보다 적은 이유는 무엇인가요?
마지막 호출에서는 이메일을 몇 통 처리하나요?

[고정 너비를 사용해 보세요](residual-speed.md#compare-the-two-builds).
**Spambase**에서 **Scaled · top 1**과 **Rows · 32**를 선택하세요.
**Warm call**과 **p99**를 비교해 보세요.
**Fixed**가 두 지표 모두에서 여섯 번 다 이겼나요?

[구매자와 상품을 묶은 키를 따라가 보세요](shared-categories.md#compare-the-input-buffers).
**Mean**과 **Direct · 1**을 그대로 두고 해시 버킷 수를 **256**에서 **128**로 줄이세요.
이제 **Dense scratch**가 호출할 때마다 힙 메모리를 한 번만 할당해도 되는 이유는 무엇인가요?

## 4. YAML로 도서 추천 설정하기

```yaml
{{#include ../examples/shelf/recommend.yaml}}
```

`target`은 관련도 점수, `group`은 방문 ID를 나타냅니다. `categorical`에는 범주형 열을 나열합니다. 방문 ID 순으로 정렬하고 데이터를 나눌 때 같은 방문에 속한 행은 한곳에 두세요.

```sh
{{#include ../design/start.txt:books}}
```

`runs/books/books.csv`에는 독자마다 추천 도서 두 권이 들어 있습니다. `vectors.csv`에는 후보마다 16차원 벡터가 저장됩니다. 숫자를 예측하려면 `examples/mpg/regression.yaml`을 사용해 보세요.

```sh
{{#include ../design/start.txt:bookmarks}}
```

[34강](rank-map.md#move-the-second-bookmark)에서는 두 목록 모두 독자가 좋아하는 책으로 시작합니다. 독자가 좋아하는 다른 책을 5위에서 2위로 올리면 **MAP@5 ↑**는 **0.70에서 1.00으로** 오르지만 MRR@5는 1로 유지됩니다. 2단계에서 `second = 3`으로 바꾸면 MAP@3은 어떻게 달라질까요?

`cargo notebooks regression`에서 **RMSE ↓**는 연비 예측 오차를 갤런당 마일로 나타냅니다. 큰 오차에 더 큰 가중치를 주며, 낮을수록 좋습니다. [결과와 그래프 보기](evaluation.md).

[Bench Atlas](bench-atlas.md)에서 TabRivet, XGBoost, scikit-learn을 비교해 보세요.
**Bike Sharing**을 고른 뒤 **Warm p95**를 선택하세요. 64행을 한 번에 요청하면
응답까지 얼마나 걸리나요? 예측 오차와 최대 메모리 사용량도 확인하세요.

[IEEE-CIS](bench-atlas.md#how-many-frauds-can-reviewers-catch)에서
**Frauds found**와 **ROC-AUC**를 비교해 보세요. 전체 거래의 1%만 검토할 수
있을 때도 거래 이력이 사기 탐지에 도움이 될까요?

[Olist](bench-atlas.md#which-orders-will-arrive-late)에서 **Average precision**이
가장 높은 모델은 무엇인가요? 주문 96건만 검토할 수 있을 때도 이 모델이
배송 지연을 가장 많이 찾아낼까요?
[4주](bench-atlas.md#what-if-we-wait-four-weeks)를 더 기다리면 배송 지연을 몇 건 더 확인할 수 있나요?
Route에서는 [어떤 레이블을 추가했을 때](bench-atlas.md#which-labels-changed-the-winner) 1위가 바뀌었나요?
[숫자를 램프 함수로 표현했을 때](bench-atlas.md#do-ramps-help-on-olist) 배송 지연 16건을 찾아낸 모델은 무엇인가요?

[Concrete](bench-atlas.md#what-if-you-train-again)에서 **Seed 123**을 선택하세요.
어느 XGBoost 버전의 RMSE가 더 낮나요? **Ramps 32**와도 비교해 보세요.
[새로운 배합](bench-atlas.md#do-ramps-still-help-with-extra-features)에서는
검증 오차가 가장 작은 모델이 테스트에서도 가장 좋은 결과를 내나요?

```sh
{{#include ../design/start.txt:analyze}}
```

`runs/cars.svg`에서 [상관관계 히트맵](analysis.md)을 열어 보세요. 차가 무거울수록 연료 1갤런으로 달릴 수 있는 거리가 짧아지는 경향이 있습니다(**r = −0.89**). 두 대의 마력 값이 빠져 있어 마력과 관련된 칸에는 278대의 데이터만 반영됩니다.

`runs/calendar.svg`에서 [자전거 대여 데이터](analysis.md#plot-category-shift)를 확인하세요. 학습 기간 547일 중 92일이 7~9월에 속하지만 검증 기간 92일은 모두 이 세 달에 속합니다. **83.18%**는 월별 일수 비율이 얼마나 달라졌는지를 나타내며 예측 오차가 아닙니다.

같은 자동차의 무게와 마력을 함께 섞으면 검증용 자동차 58대에서 10회 섞기의 평균 RMSE가 5.30 mpg 증가합니다. RMSE는 낮을수록 좋습니다. 이는 모델이 해당 특성에 얼마나 의존하는지를 측정할 뿐, 인과관계를 뜻하지 않습니다. [관련 입력을 함께 섞기](embeddings.md#shuffle-related-inputs-together).

```sh
{{#include ../design/start.txt:shuffle}}
```

[Microsoft Web 검증](msweb.md#when-a-shuffle-helps)에서 텍스트를 섞으면 NDCG@10 ↑가 평균 0.00045 올라가므로, 보고된 순위 손실 증가량은 음수입니다.

다음으로 `cargo playbook --peer-votes`를 실행해 각 참조 방문자가 본 다른 영역에 한 표를 나눠 주도록 할 수 있습니다. 평균 신뢰도를 대신한 이 방법은 seed 42에서 [Microsoft Web 검증](msweb.md#when-a-shuffle-helps)의 NDCG@10 ↑를 0.54914에서 0.56576으로 높였습니다. [동료 투표 레시피](peer-votes.md).

`cargo xtask peer-links --archive`로 투표 규칙만 시험해 보세요. [영역마다 링크를 10개만 남기면](peer-votes.md#how-many-links-do-you-need) 그래프 저장 공간은 원래의 15%로 줄고, 숨긴 방문 기록을 맞힌 건수는 2,625건에서 2,622건으로 줄었습니다.

`cargo xtask sparse-inputs --archive`를 실행하고 MSNBC 검증 데이터의 동일한 방문자들을 대상으로 [CPU에서 밀집 입력과 압축 희소 행(CSR) 입력을 비교해 보세요](sparse-inputs.md#follow-one-visitor).
배치 크기 8,192에 스레드 하나를 사용했을 때 프로세스 전체의 최대 RAM 사용량 중앙값 ↓이 10.33 MiB에서 7.24 MiB로 줄었습니다. 예측 결과는 같았습니다.

`cargo xtask embedding-reuse --archive`를 실행하고 은닉층 연산을 두 번 하는 대신 [정규화 전의 원본 임베딩을 재사용해 보세요](embedding-reuse.md#keep-the-original-vector).
앞서 사용한 CSR 설정으로 같은 방문자 37,053명을 처리했을 때 임베딩 생성과 예측에 걸린 총시간의 중앙값 ↓이 21.91 ms에서 14.40 ms로 줄었습니다. 예측 결과는 같았습니다.

`cargo notebooks shuffle`을 실행하세요. 파일은 1월부터 시작합니다. 처음 뽑은 32일에 7월도 포함될 수 있을까요?
[배치 1개, 4개, 18개를 각각 섞어 보세요](packing.md#which-days-can-meet). 18개를 섞을 때만 7월까지 포함되며 검증 데이터에서 평균 포아송 이탈도 ↓ 역시 가장 낮았습니다.

[MSNBC 실험](suffix.md#follow-five-clicks)에서 방문자 91을 선택하고 깊이를 5로 설정하세요.
마지막 클릭은 `misc`입니다. 훈련 데이터에서 다섯 번의 클릭이 순서까지 일치한 사례는 하나뿐이고, 다음 클릭도 `misc`였습니다.
강도를 1에서 100으로 높여 보세요. 예측 1순위가 `misc`(83.92%)에서 `local`(58.74%)로 바뀌어 검증 데이터의 실제 다음 클릭과 일치합니다.
[더 짧은 클릭 기록의 등장 횟수](clicks.md#fit-and-reuse-history-counts)가 사례 하나보다 예측에 더 큰 영향을 줄 수 있습니다. 이번에는 도움이 됐지만 항상 그런 건 아닙니다.

`cargo notebooks similar`를 실행하고 [19과에서 글자 하나를 따라가 보세요](letter-neighbors.md#follow-a-letter).
검증 데이터의 9번 행은 D입니다. 훈련 데이터에서 가장 가까운 행의 글자는 표준화한 입력으로 비교하면 H이고, 학습한 임베딩으로 비교하면 D입니다.
12번 행도 시도해 보세요. 이번에는 입력으로 비교해야 정답을 찾을 수 있습니다.

`cargo notebooks digits`를 실행하고 [20과에서 숫자 하나를 따라가 보세요](digit-votes.md#follow-a-digit). 훈련 예시 3개가 투표하게 합니다. 검증 데이터의 205번 행에서는 투표를 섞으면 틀린 8이 정답인 1로 바뀌지만, 337번 행에서는 정답인 2가 틀린 1로 바뀝니다. 두 행을 비교한 다음 탐색 48회와 769회를 비교해 보세요. 둘 다 760개를 맞혀도 로그 손실 ↓(낮을수록 좋음)은 달라지나요?

`cargo xtask compact-index --archive`를 실행하고 [두 글자의 순위가 바뀌는 모습](compact-index.md#when-two-letters-swap)을 확인하세요. Letters 검증 데이터의 1169번째 행에서는 `--index-precision int8`로 반올림하면 세 번째 표가 달라져 예측이 정답 E에서 오답 S로 바뀝니다.

`cargo notebooks links`를 실행하고 [15과에서 상품당 링크 수를 바꿔 보세요](graph-sweep.md).
상품 128개에 대해 구매자마다 한 표씩 주면 검증 데이터의 recall@50 ↑는 링크가 50개일 때 가장 높았습니다(70.84%).
재정렬 전 NDCG@10 ↑는 5개일 때 가장 높았습니다(0.3180). 두 지표 모두 높을수록 좋습니다.

`cargo notebooks trolley`를 실행하세요. 함께 제공된 상품 128개를 검색한 뒤 상위 5개에 필터를 적용하면 구매자 0에게 추천할 상품이 하나도 남지 않습니다. 조건을 충족하는 상품 102개만 검색하면 5개가 나옵니다. Int8을 사용하면 어떤 상품이 5위에서 4위로 올라갈까요? [39과에서 직접 해 보세요](dense-filter.md#try-the-search-in-rust).
7단계에서는 0이 아닌 값과 해당 열 번호만 저장해도 점수가 같습니다. [이 방법이 항상 메모리를 절약할까요?](csr-cosine.md#when-does-csr-save-space)

`cargo xtask repeats --archive`를 실행하고 [첫 구매 적중 수를 비교하세요](repeats.md).
상품 2,877개에 재구매 보너스 1을 적용하니 상위 10개 추천에서 첫 구매를 28건 맞혔습니다.
세 번째 자리마다 고객이 아직 사지 않은 상품을 추천하자 297건으로 늘었습니다.
`cargo notebooks repeats`를 실행하고 상품 128개에 [같은 규칙과 RankNet을 함께 적용해 보세요](repeats.md#let-ranknet-fill-the-shelf).
상위 10개 추천에서 첫 구매 적중 수가 366건에서 463건으로 늘었습니다.

`cargo run --example history`로 [고객 0의 구매 기록을 살펴보세요](retail.md#follow-one-shopper-across-windows).
8월 1일 직전 30일 동안 구매한 상품은 기록에 있는 21개 중 10개입니다.
명령 끝에 `-- --within-days 8`을 추가하면 몇 개가 해당할까요?

10월 1일을 기준으로 [구매 기록 세 행을 조회해 보세요](retail.md#look-up-one-shopper).
고객 0의 구매 기록이 두 번 나오고 그 사이에 `1,3976,,`이 있는 이유는 무엇일까요?

```sh
{{#include ../design/start.txt:counts}}
```

`--products 128`을 추가해 [구매 기록만 읽어 보세요](retail.md#work-from-events-alone).
상품 이름이 없어도 같은 CSV가 나오나요?
이제 `--max-events 79149`를 추가하세요. [몇 번째 레코드에서 한도를 넘나요?](purchase-csv.md#try-eight-receipts)

[영수증 8장 예제](purchase-csv.md#export-every-earlier-buyer)에서 `--all-shoppers`를 사용해 보세요.
2일 차와 5일 차에 고객 8의 행 번호가 다른 이유는 무엇일까요?

[요청마다 추천 목록을 만들어 보세요](live-profiles.md#move-the-date).
`--before 304`를 `--before 365`로 바꾸면 왜 구매자 3976의 추천 목록에서
상품 116이 첫 번째로 나올까요? 날짜를 372로 바꿔 보세요.
`no_candidates`와 `no_profile`은 어떻게 다른가요?

```sh
{{#include ../design/start.txt:live}}
```

[고객 9의 프로필에 있는 단어를 하나씩 따라가 보세요](inverted-cosine.md#follow-one-word).
추천 후보 중 이름에 프로필과 같은 단어가 들어 있는 상품은 36개뿐입니다.
점수가 0인 현관 매트(ID 0)가 왜 37위에 올랐을까요? `--explain 22`로 바꿔 보세요.

```sh
{{#include ../design/start.txt:postings}}
```

[점수가 양수인 상품만 남겨 보세요](live-profiles.md#stop-at-the-last-positive-score).
고객 598의 결과가 `no_profile`이 아니라 `no_positive`인 이유는 무엇일까요?

[타일 너비](inverted-cosine.md#reuse-32-product-sums)를 32에서 1로 줄여 보세요.
목록 조회 횟수가 104회에서 3,120회로 늘어도 현관 매트는 왜 그대로 37위일까요?

`cargo notebooks buckets`를 실행하고 31과에서 [두 상품을 비교해 보세요](hash-buckets.md#follow-two-products).
버킷이 256개일 때 고객 203의 키 두 개는 모두 159번 버킷에 들어갑니다.
**Hash 1,024**로 바꾸면 어느 상품의 재구매 확률이 더 높을까요? XGBoost의 결정 트리도 같은 답을 내놓을까요?

`cargo xtask decay --archive`를 실행하고 [최근 구매에 더 높은 가중치를 주세요](decay.md#compare-the-same-buyers).
상품 2,877개를 대상으로 10~11월 구매를 예측하니, 고객 38명의 상위 10개 추천에서 첫 구매 적중 수가 0건에서 1건 이상으로 늘었습니다.
**Over 30 days ago**를 선택해 보세요. 이 중 36명은 마지막 구매 후 30일이 넘었습니다. 그런데 왜 NDCG@10 ↑는 낮아졌을까요?

[재고가 있는 상품 8개](features.md#recommend-only-available-products)로 실험해 보세요.
고객 0에게 가장 먼저 추천하는 상품은 도시락 가방입니다. `--within` 목록에서 `4`를
빼고 예제를 다시 실행하면 어떤 상품이 새로 상위 3개에 들까요?

[코사인 유사도와 BM25를 비교해 보세요](buyer-bm25.md#who-gets-a-match).
상품 2,877개, **All**, **First-time**을 그대로 두고 **Top 20**을 선택하세요.
두 방법 모두 각각 617명이 처음 구매한 상품을 하나 이상 맞혔습니다.
두 방법이 모두 맞힌 구매자는 몇 명인가요?

`cargo notebooks snap`을 실행하세요. [고객 2738](buyer-bm25.md#follow-shopper-2738)의
목록을 **Top 4**에서 **Top 5**로 바꿔 보세요. 어느 방법이 카드 게임을 추천하나요?

[고객 세 명과 추천 목록에서 빠진 접시 예제](sparse-reports.md#try-three-shoppers)를 실행해 보세요.
세 번째 추천 상품의 점수는 **−1**인데, 이 상품을 추가하면 왜 재현율 ↑이
**16.7%에서 33.3%**로 두 배가 될까요?

```sh
{{#include ../design/start.txt:sparse_reports}}
```

[보고서 한 건의 처리 시간을 비교하세요](sparse-reports.md#how-long-does-a-report-take).
상품 수는 **2,877**개로, 점수는 **Full**로 두고 **Discovery**에서 **Ranking**으로 바꿔 보세요.
CSR이 읽지 않아도 되는 점수 300,039개는 어떤 고객의 점수인가요?

`cargo xtask hybrid-age --archive`를 실행하고 [텍스트 검색만 변경해 보세요](hybrid-age.md#change-one-search).
상품 2,877개를 대상으로 **Text**와 **Recall@50** ↑를 선택하세요.
텍스트 검색에서만 최근 구매에 더 높은 가중치를 주니 재현율이 30.35%에서 31.23%로 올랐습니다.
상품 128개로 바꿔도 재현율이 오를까요?

`cargo notebooks diversity`를 실행하고 [18과](diversity.md#move-the-red-clock)에서 빨간 시계의 순위를 확인해 보세요.
텍스트 유사도에 대한 페널티를 8로 설정하면 한 고객의 추천 목록에서 빨간 시계가 2위에서 5위로 내려갑니다.
검증용 진열대 전체에서 텍스트 평균 중복도 ↓가 0.1195에서 0.1012로 낮아집니다.
같은 진열대에 놓인 상품끼리 덜 비슷해지지만 순위 정확도는 조금 떨어져 검증 NDCG@10 ↑가 0.5131에서 0.5071로 내려갑니다.

## 5. 예측 구간 확인하기

전복 껍데기의 성장 고리 수를 예측합니다. `calibration.csv`로 구간의 폭을 정하고 `test.csv`로 실제 관측값이 구간에 포함되는 비율을 측정합니다. 두 파일 모두 학습이나 모델 선택에 사용하지 마세요.

```sh
{{#include ../design/start.txt:intervals}}
```

`runs/rings/regions.csv`에서 `lower`와 `upper`는 하한과 상한입니다. `coverage`는 실제 값이 예측 구간에 들어온 행의 비율입니다. 목표인 90%는 전체에 대한 기준이며 개별 예측을 보장하지 않습니다.

전복 껍데기마다 예측 구간의 폭을 다르게 하려면 `--upper-model`로 [두 분위수 회귀 모델](calibration.md#vary-the-width-by-row)을 함께 사용하세요.

`cargo notebooks robust`를 실행해 [17과의 강건성 실험](robust.md)을 해 보세요.
이 인위적인 스트레스 테스트에서는 학습 데이터의 고리 수를 20번째마다 10배로 만듭니다(라벨 122개).
변경하지 않은 동일한 껍데기 453개에서 세 시드의 평균 검증 RMSE를 비교하면 MSE 학습은 4.32개, Huber δ=0.25 학습은 2.09개입니다. RMSE ↓는 낮을수록 좋습니다.
원래 라벨에서는 MSE가 더 좋았습니다.

동일하게 변경한 라벨과 Huber δ=0.25를 사용한 상태에서 [강건 스케일링](scaling.md)을 적용하자 고리 수의 평균 검증 RMSE가 2.086개에서 2.017개로 낮아졌습니다. `cargo xtask robust --scaling --archive`로 확인하세요.

이번에는 δ를 고정하는 대신 `training` 아래에 `huber_cutoff: 1.0`을 추가해 [Huber 손실의 전환점을 고리 한 개로 고정해 보세요](scaling.md#hold-the-cutoff-at-one-ring). 앞에서 고리 수를 바꾼 데이터를 그대로 사용했을 때 평균 검증 RMSE(낮을수록 좋음)는 표준 스케일링에서 2.058개, 강건 스케일링에서 2.017개였습니다. 세 시드 모두 강건 스케일링에서 더 낮았습니다.

`cargo notebooks classification`을 실행하면 품종별 분류 오류를 확인할 수 있습니다.
[Rust 노트북](notebooks.md)에서는 테스트 데이터를 사용하지 않고 같은 난수 시드로 [설정을 비교](tuning.md)할 수도 있습니다.

## 6. Rust로 예측을 따라가고 벤치마크 결과 확인하기

```sh
{{#include ../design/start.txt:signals}}
```

[23과에서 전력 사용량을 살펴보세요](energy.md#follow-a-reading). 검증 데이터의 `t=1011`과 `t=1017`을 비교하면 실제 사용량이 870 Wh에서 110 Wh로 줄어듭니다. 두 경우 모두 예측 기준 시점은 `t-6`입니다. 예측 오차 ↓는 작을수록 좋습니다.

[24과에서 두 동작 구간을 비교해 보세요](motion.md#follow-a-window). `row = 173`을 `row = 0`으로 바꿔 보세요. 두 구간 모두 같은 사람이 서 있었지만 모델은 173번 행에서 앉아 있다고 잘못 판단했습니다. 정확도 ↑는 높을수록 좋습니다.

학습 데이터와 검증 데이터에 같은 사람이 있을까요? `group-folds`의 결과를 확인해 보세요. 폴드 0에서는 세 사람의 동작 구간 1,078개를 검증용으로 따로 둡니다. 학습용 구간 4,884개는 모두 나머지 14명의 데이터입니다. [사람별로 나눌 때와 행을 무작위로 나눌 때를 비교해 보세요](folds.md).

[`audit-labels`](time-folds.md#which-labels-are-missing)에서 `--test-start 20`을 `--test-start 21`로 바꿔 보세요. 어떤 주문의 배송 결과가 추가되면서 검증 시점에 관측한 배송 지연율이 0%에서 50%로 올라가나요?

`time-folds` 예제에서는 15:30에 16:30의 전력 사용량을 예측합니다. [두 간격을 모두 4행으로 줄여 보세요](time-folds.md#move-the-clock). 모델 선택에 쓰는 마지막 측정값은 15:40에야 도착합니다. 예측 시각보다 10분 늦습니다.

두 간격을 다시 5행으로 설정하고 `backtest`를 실행하세요. [5주간의 보고서](time-folds.md#fit-and-score-all-five-weeks)에서 `pooled`와 `equal_fold`를 비교해 보세요. RMSE ↓는 90.03 Wh에서 89.60 Wh로 바뀌는데 MAE ↓는 왜 48.58 Wh로 같을까요?

원본 CSV로 [`score-folds`](time-folds.md#rescore-the-saved-forecasts)를 실행하세요.
평가가 7,630번째 데이터 행에서 시작하는 이유는 무엇일까요? 앞의 7,629개 측정값은 과거 기록입니다.
`rows`에 예측한 5,040건만 집계되는지 확인하세요.

[내보낸 파일의 2,017번째 레코드](score-folds.md#match-a-prediction-to-a-reading)를 선택하고
**Expanding**에서 **Rolling**으로 바꿔 보세요.
실측값은 640 Wh로 같은데 예측값은 왜 달라질까요?

[벤치마크 아틀라스에서 Online Retail 테스트 결과를 확인하세요](atlas-ranking.md#online-retail). 후보 428,928건을 구매자별로 나눈 3,351개 그룹 중 실제 구매 상품이 있는 1,521개 그룹만 NDCG@10 ↑ 계산에 포함됩니다. 이 값은 높을수록 좋습니다.

## 7. 검토할 건수 정하기

```sh
{{#include ../design/start.txt:review}}
```

두 과 모두 시드를 42로 고정하고 검증 데이터만 사용하세요. [25과](spam.md#choose-a-review-budget)에서 Spambase 이메일 875통 중 10%를 확인해 보세요. 선택한 87통 중 86통이 스팸이지만(정밀도 ↑), 전체 스팸 333통의 25.83%에 불과합니다(재현율 ↑). `review_percent = 20`으로 바꾸면 333통 중 173통을 찾습니다.

[26과](bank.md#follow-the-calls)의 Bank 데이터에서 모델은 한 번도 `yes`라고 예측하지 않았는데도 정확도 ↑가 88.93%입니다. 실제로는 이후 통화 8,238건 중 가입 건수가 912건이었습니다. `parts = 3`을 `parts = 2`로 바꾸고 예상 가입 건수와 실제 가입 건수를 비교해 보세요.

[전체 명단 하나와 요일별 명단 다섯 개를 비교해 보세요](groups.md#one-queue-or-five).
상위 10%를 검토하면 요일별 명단에서는 가입자 109명을, 전체 명단에서는
107명을 찾습니다. 50%까지 검토하면 어느 쪽이 더 많이 찾을까요?

[CSV 읽기 시간 비교](analysis.md#compare-the-same-csv-twice)에서 **Bank · Grouped**를
선택하세요. 1회차와 4회차 모두 **Reuse**가 더 빨리 끝나나요?
`cargo xtask csv-speed --archive`를 실행하면 여섯 쌍의 측정값을 모두 볼 수 있습니다.

이번에는 Spambase로 따로 학습한 모델 세 개의 예측 확률을 평균 내 보세요.

```sh
{{#include ../design/start.txt:inbox}}
```

`runs/inbox/budgets.svg`를 여세요. [전체 목록](ensemble-review.md#where-did-20-places-go)에서 상위 10%를 확인하면 87통 중 86통이 스팸입니다. 81개 그룹에서 각각 상위 10%를 고르면 확인할 이메일이 총 67통으로 줄어드는 이유는 무엇일까요?

## 8. RankNet이 비교하는 식당 쌍 확인하기

```sh
{{#include ../design/start.txt:preferences}}
```

시드를 42로 고정하면 첫 업데이트에 고객 `U1010`이 매긴 평점이 쓰입니다. 식당 8곳에서 두 곳씩 고르면 총 28쌍이 나옵니다. RankNet은 평점이 같은 11쌍을 건너뛰고 나머지 17쌍의 비교 결과를 한 번의 업데이트에 사용합니다.

첫 번째 쌍 `[71, 74]`의 두 숫자는 0부터 세는 데이터 행 번호입니다. 71번 행(1점)이 74번 행(0점)을 이깁니다. [05과](rank-pairs.md#follow-one-update)에서 `update = 72`로 바꾸고 고객이 8명뿐인 작은 블록을 확인해 보세요.

`cargo xtask rank-weighting --archive`를 실행하고 [같은 쌍에 두 방법을 적용해 보세요](rank-weighting.md#try-the-same-pairs). 상위권에서 순위를 맞바꿀 때 더 큰 가중치를 줘도 순위가 항상 더 정확해지는 건 아닙니다. Online Retail 검증에서는 Swap이 선택됐지만, 시드 3개로 테스트한 결과 NDCG@10 ↑ 평균은 0.45724(Uniform)에서 0.45666(Swap)으로 조금 낮아졌습니다. 점수가 높을수록 좋습니다.

### 학습을 언제 멈추면 좋을까요?

```sh
{{#include ../design/start.txt:stopping}}
```

`runs/diner-stopping/report.json`에서 두 설정의 시드 123 결과를 비교해 보세요.
`best_epoch`는 선택한 에포크이고 `completed_epochs`는 점수가 나아지기를 기다린 기간까지 포함한 전체 에포크 수입니다.
`min_delta: 0.01`로 설정하니 학습이 16에포크에서 6에포크로 줄었습니다.
검증 데이터의 **NDCG@10 ↑**은 0.8821에서 0.8573으로 떨어졌습니다. 점수가 높을수록 좋습니다.
[새 고객에게 식당을 추천할 때는 어땠을까요?](stopping.md#did-shorter-training-help)

두 번째 명령은 다시 학습하지 않고 [예제 로그를 읽습니다](stopping.md#replay-a-saved-run).
`patience: 0`이면 17번째 에포크의 점수가 필요합니다.
로그는 16번째 에포크에서 끝나므로 `insufficient_history`가 표시됩니다.

### 모델을 몇 번 학습할까요?

```sh
{{#include ../design/start.txt:search}}
```

미리보기에서는 모델을 학습하지 않습니다. 탐색 시드를 `2026`으로 설정하면 12가지 설정 중 **1, 3, 6, 8**번을 뽑습니다.
각 설정에 같은 학습 시드 세 개를 쓰므로 `fits`는 36회가 아니라 **12**회입니다.
[네 가지만 시도하면 무엇을 놓칠까요?](tuning.md#what-did-four-trials-miss)

[두 번에 나누어 탐색을 완료해 보세요](tuning.md#finish-a-search-in-stages).

```sh
{{#include ../design/start.txt:recovery}}
```

첫 번째 명령은 모델 6개를 학습한 뒤 일시 정지합니다. `next_trial: 6`과
`next_seed: 42`를 확인하세요. 두 번째 명령은 저장된 모델 6개를 검증하고
나머지 6개를 학습한 뒤 설정 **6**을 선택합니다. 설정 1과 3의 결과에서
`recovery: "reused"`를 찾아보세요.

[실행 시간과 메모리 사용량을 비교해 보세요](tuning.md#how-much-work-does-recovery-save).
처음부터 다시 시작하는 대신 탐색을 이어서 실행하면 절약한 시간의 중앙값은
**2.93초**였습니다. 저장된 모델 6개를 학습하는 데 전체 88에포크 중 30에포크만 걸린 이유는 뭘까요?

이제 [탐색할 설정을 6개로 늘려 보세요](tuning.md#grow-a-completed-search).
기존 모델 12개를 새 폴더로 복사하므로 설정 4와 10만 추가로 학습하면 됩니다.
둘 중 어느 설정이 이전 최고 점수를 뛰어넘을까요?

```sh
{{#include ../design/start.txt:extend}}
```

[두 탐색에서 선택한 설정을 비교해 보세요](tuning.md#is-it-faster-to-extend-the-search).
탐색 범위를 넓히는 데 **1.72초**, 처음부터 다시 학습하는 데 **4.19초**가 걸렸습니다.
평균 점수는 설정 10이 더 높습니다. 시드 42에서는 어느 설정이 식당 순위를 더 정확히 매길까요?

설정 10의 모델 3개로 각 식당에 점수를 매긴 다음 [평균 점수로 순위를 정해 보세요](ensemble.md#rank-the-mean-score).

```sh
{{#include ../design/start.txt:rankmean}}
```

검증 데이터에서 통합 목록의 NDCG@10 ↑는 **0.8687**이고, 모델 3개의 NDCG@10 평균은 **0.8658**입니다. 높을수록 좋습니다.
`runs/diner-six/top3.csv`에서 고객 `U1004`의 추천 목록 1위는 어느 식당일까요?

고객 28명 모두에게 [하나의 Rust 세션을 재사용해 보세요](ensemble.md#serve-one-diner-at-a-time).
추천 결과 84건을 CSV와 비교해 보세요. `U1004`에게 같은 점수를 받은 두 식당은 어디일까요?

```sh
{{#include ../design/start.txt:rankserve}}
```

[같은 세 모델로 `k=10`일 때의 성능을 비교해 보세요](ensemble-session.md#compare-one-request).
**Restaurants · Rows**를 선택하세요. 모델을 불러온 뒤 쿼리당 처리 시간이
6.63µs에서 5.76µs로 줄었습니다. **Peak RAM**으로 바꿔 보세요.
여섯 번 모두 최대 메모리 사용량이 더 낮았던 방법은 무엇인가요?
두 지표 모두 낮을수록 좋습니다.

### 한 사람당 식당 세 곳 추천하기

모델을 학습시킨 다음 [고객별로 후보 식당에 순위를 매겨 보세요](ranking.md#serve-one-list-at-a-time).

```sh
cargo tabrivet train examples/restaurants/ranking.yaml --run runs/dining
cargo run --no-default-features --example rank_session -- runs/dining/best.safetensors
```

`U1004`의 첫 번째 결과를 확인하세요. 입력 목록에서 여덟 번째(`index = 7`)였던 식당 `135106`이 1위입니다. 점수가 같으면 입력 목록에서 앞에 있는 행이 우선합니다.

이번에는 `venue.yaml`로 [식당 ID를 추가](rank-inputs.md#try-two-restaurant-models)하고 출력의 첫 줄과 마지막 줄을 비교하세요. 입력 채널이 38개에서 169개로 늘어도 64비트 Mac에서 각 세션이 확보한 버퍼 크기는 224바이트로 같습니다.

## 9. 상위 10위 안에 드는 상품 확인하기

```sh
{{#include ../design/start.txt:shoppers}}
```

[27과](shoppers.md#follow-the-purchase)에서 Online Retail 검증 데이터(시드 42)로 순위를 비교해 보세요. 취향이 비슷한 고객 최대 200명의 표를 더하면 고객 1754의 추천 목록에서 상품 115(유리 찻잔)는 17위에서 9위로 오릅니다. 반면 고객 1512의 목록에서 상품 53(도시락 가방)은 10위에서 12위로 내려갑니다.

1~10위만 점수에 반영됩니다. NDCG@10 ↑는 높을수록 좋습니다. 뷰어에서 `Gain`과 `Loss`를 번갈아 선택하거나 2단계에서 `shopper`, `product`, `k`를 바꿔 보세요. 투표 내역 화면만 달라집니다.

## 10. 어느 주파수에서 소리가 가장 클까요?

`cargo notebooks airfoil`을 실행하세요.
검증 데이터의 [15번째 주파수 스윕](airfoil.md#follow-a-sweep)에서 `Raw`와 `Logged` 중 실측값처럼 4,000 Hz에서 최댓값을 보이는 곡선은 어느 쪽인가요?
[28과](notebooks.md) 5단계에서 `sweep = 12`로 바꾸고 해당 셀만 다시 실행하세요.
200 Hz에서는 어느 예측값이 실측값에 더 가까운가요?

`cargo notebooks ramps`를 실행하고 32과에서 [Airfoil의 500 Hz 측정값을 따라가 보세요](piecewise.md).
`examples/airfoil/ramp5.yaml`의 `piecewise_bins` 설정은 주파수를 램프 함수 다섯 개로 표현합니다.
4단계에서 `i = 3`(400 Hz)으로 바꾸면 어느 함수의 값이 달라지나요?

5단계에서 학습 범위를 벗어난 주파수를 확인해 보세요. 최솟값보다 낮으면 다섯 값이 모두 0으로, 최댓값보다 높으면 모두 1로 고정됩니다.
`examples/piecewise.rs`에서 주파수가 `None`일 때도 다섯 값이 모두 0이지만 결측 플래그는 0에서 1로 바뀝니다.
검증 데이터의 RMSE ↓(dB)는 낮을수록 좋습니다.

`cargo notebooks ensemble`을 실행하고 33과 3단계에서 [예측값 세 개를 비교해 보세요](ensemble.md).
`row`를 `1`에서 `17`로 바꾸고 해당 셀을 다시 실행하세요.
17번 행의 마이크 측정값(110.515 dB)에 더 가까운 것은 시드 42로 얻은 예측값인가요, 아니면 세 예측값의 평균인가요?
절대 오차는 작을수록 좋습니다.

## 11. 로봇이 밴드에 합류했어요. 어느 면에 실을까요?

`cargo notebooks headlines`를 실행하세요. [29과](notebooks.md)에 나오는 기사 제목 16개는 모두 연습용으로 지어낸 거예요.
`Robot joins band on stage`에서 `on stage`를 빼고 [제목을 바꿔 보세요](headlines.md#rewrite-the-headline).
모델이 아는 단어 목록에서 어떤 단어가 사라지나요? 어떤 주제가 `entertainment`를 앞지르나요?

답을 확인해 보세요. `stage`가 사라지고 `technology`가 선두에 올라요.

## 12. 수프에 대한 두 가지 평가, 모델이 구별할 수 있을까요?

`cargo notebooks reviews`를 실행하세요. [30과](notebooks.md)에서 연습용으로 지어낸 식당 리뷰
`Delightful soup`와 `Disappointing soup`를 [비교해 보세요](reviews.md#try-a-review).
두 리뷰 모두 모델이 아는 단어가 하나도 없어서 단어만 보면 긍정적인 리뷰일 확률이 **50.37%**로 같아요.
연속된 세 글자 묶음도 추가하면 어느 쪽의 확률이 더 높아질까요? 왜 그럴까요?

답을 확인해 보세요. `Delightful soup`가 **94.01%**로 다른 리뷰의 **3.14%**보다 높아요.
`Delightful`의 `del`, `eli`, `lig`는 학습 때 본 `delights`에도 들어 있어요.

```sh
{{#include ../design/start.txt:bundle}}
```

[저장한 모델을 확인해 보세요](bundles.md). **단어 84개**와 **세 글자 묶음 349개**를 사용해요.
`labels`에서 `positive`는 두 번째예요. `runs/soup.csv`를 열고 `p_positive` 열의 처음 두 값을 확인하세요.

같은 Rust 세션에서 [메시지 세 개를 테스트해 보세요](messages.md#try-three-messages).
첫 번째 메시지를 마지막에 한 번 더 보내요. 첫 번째와 세 번째 메시지의 `p_positive` 값이 같을까요?

```sh
{{#include ../design/start.txt:messages}}
```

네, 둘 다 **94.01%**예요. 두 번째 메시지는 **3.14%**예요.

[확률과 벡터를 한 번에 구해 보세요](text-pair.md#read-the-two-scores).
`runs/soup-vectors.csv`에서 `embedding_0`과 `embedding_1`을 비교하세요.
두 번째 리뷰에서는 어느 점수가 더 높은가요?

```sh
{{#include ../design/start.txt:withvector}}
```

부정 평가를 나타내는 `embedding_0`이 **1.71**로, 긍정 평가의 **−1.71**보다 높아요.
[한 번 호출할 때와 두 번 호출할 때를 비교해 보세요](text-pair.md#compare-one-message).
ReLU 32로 6월 기사 제목을 처리할 때 한 번에 호출하니 워밍업 후 메시지당 처리 시간이 **37.25%** 줄었어요.

```sh
{{#include ../design/start.txt:groups}}
```

`runs/focus.svg`를 열고 [리뷰 여섯 개를 주제별로 비교해 보세요](groups.md#six-reviews).
모델은 `dish` 그룹에서는 네 개를 모두 맞혔지만 `mixed` 그룹에서는
두 개 중 하나만 맞혔습니다. 어느 그룹의 **로그 손실 ↓**이 더 클까요?

**어느 기사 제목이 먼저 나올까요?**

[BM25로 가상의 기사 제목 여섯 개를 검색해 보세요](story-search.md#try-three-queries).
`runs/harbor.csv`를 열어 보세요. `Ferry`를 검색하면 왜 `index` 열에 4보다 2가 먼저 나올까요?
`Orchard`에 해당하는 행은 왜 하나도 없을까요?

```sh
{{#include ../design/start.txt:story}}
```

여객선에 관한 두 제목의 점수는 모두 **1.112357**입니다. 점수가 같으면
카탈로그에서 앞에 있는 행이 먼저 나옵니다. `Orchard`가 들어간 제목이
없어서 `empty_lists`의 값은 **1**입니다.

[실제 뉴스 검색 결과 두 목록을 비교해 보세요](story-search.md#follow-one-query).
6월의 0번 검색어로 두 방법 모두 상위 5개 결과에서 같은 사건을 다룬 제목을
2개씩 찾았습니다. 상위 10개까지 표시하면 어떤 방법이 2개를 더 찾을까요?

[세 가지 BM25 검색 엔진에서 14936번 제목을 따라가 보세요](story-engines.md#follow-one-title).
왜 10위에서 9위로 올라갔을까요? `bm25` 라이브러리만 이 제목에 3859번보다
높은 점수를 줬습니다. 나머지 두 엔진에서는 점수가 같아서 번호가 작은 제목이 먼저 나옵니다.

[Unique 카탈로그의 색인 크기를 3 MiB로 제한해 보세요](story-build.md#choose-a-limit).
BM25 색인은 이 한도를 넘지 않습니다. 같은 제목인데 TF-IDF는 왜 395,272바이트가 더 필요할까요?

[색인을 저장하고 다시 검색해 보세요](story-search.md#save-the-index-for-later).
`text query`는 목록 대신 색인을 읽습니다. `runs/reopened.csv`와
`runs/harbor.csv`를 비교해 보세요. 검색 결과 네 개의 점수와 동점일 때의
순서까지 모두 같아야 합니다.

```sh
{{#include ../design/start.txt:savedstory}}
{{#include ../design/start.txt:harbor}}
```

[37과](story-search.md#try-three-queries) 5단계에서 `Ferry`를 `Harbor lighthouse`로 바꿔 보세요.
0번 행과 2번 행의 기사는 이미 읽었으니 두 행을 제외합니다.
남은 제목 중 어떤 두 개가 1위와 2위에 오를지 예상해 보세요.

이번에는 [1번, 3번, 4번 행에서만 검색해 보세요](story-search.md#search-only-available-titles).
`runs/available.csv`에서 2위를 차지한 제목은 무엇인가요?

```sh
{{#include ../design/start.txt:within}}
```

## 13. 종소리는 몇 초 동안 울릴까요?

가상의 종이 6초, 6초, 2초, 10초 동안 울렸습니다. 입력은 매번 같습니다. 네 번 모두 같은 값을 예측해야 한다면 몇 초를 고르시겠어요?

```sh
{{#include ../design/start.txt:bells}}
```

두 `seconds.csv` 파일을 비교해 보세요. 가중치 없이 실행했을 때 예측값은 **6초**였습니다.
`training.weight_column: share`를 지정한 예에서는 네 행이 한 배치에 들어갑니다.
처음 두 행의 가중치는 0이고 10초 행의 가중치는 2초 행의 세 배입니다. 최적의 예측값은 **(2 + 3 × 10) / 4 = 8초**입니다.

**RMSE ↓**가 3초에서 약 3.61초로 늘어난 이유는 뭘까요? 검증에서는 3초와 9초에 같은 가중치를 주기 때문입니다. [가중치를 바꿔 보세요](row-weights.md#change-one-weight).
`skip.yaml`에서는 처음 두 행만으로 한 배치를 만듭니다. 첫 배치를 건너뛰고 한 번만 업데이트하는지 확인해 보세요.

[35과](weighted-evaluation.md#count-the-listeners)에서는 두 예측값을 그대로 둡니다. 녹음마다 한 표씩 주면 예측값이 8초일 때 **RMSE ↓**는 3.606초입니다. 3초짜리 녹음은 한 명이, 9초짜리 녹음은 세 명이 들었습니다. 들은 사람마다 한 표씩 주면 RMSE가 2.646초로 낮아집니다. `--prediction short`를 써 보세요. 예측값이 6초일 때는 어느 쪽으로 계산해도 RMSE가 3초인 이유가 뭘까요?

```sh
{{#include ../design/start.txt:listeners}}
```

[36과](cross-validation.md#nine-trips-two-stops)에서는 안내판에 버스가 항상 4분 뒤에 도착한다고 나옵니다.
Market 정류장에서는 여덟 번 모두 1분씩 빗나갔고, Hill 정류장에서는 딱 한 번 기다렸는데 7분 빗나갔습니다.
아홉 번을 한데 모아 계산한 **RMSE ↓**는 2.517분이고, 두 정류장의 RMSE를 평균하면 4분입니다.
제곱근을 구하기 전에 두 정류장에 같은 가중치를 주면 5분입니다.
`--equal-groups stop`을 지정하면 정류장별로 버스를 기다린 횟수를 자동으로 셉니다.
대화형 실습에서 Hill의 오차를 1분으로 바꿔 세 값이 같아지는지 확인해 보세요.

```sh
{{#include ../design/start.txt:stops}}
```

`cargo xtask sections --archive --by-section`을 실행하고 [뉴스 섹션 두 개를 비교해 보세요](sections.md#follow-one-section).
훈련 데이터에서 다섯 번째 클릭으로 `frontpage`를 연 사람은 **29,826명**, `bbs`를 연 사람은 **401명**입니다.
섹션별 가중치의 합을 같게 하면 여섯 번째 클릭을 예측할 때 두 그룹 모두 **로그 손실 ↓**이 줄어들까요?

[예측 구간과 클래스 집합](calibration.md) · [다른 예제](recipes.md) · [설정](config.md) · [언어](languages.md)
