# TabRivet ile ilk adımlar

Bu örnekte çiçek türlerini belirleyecek ve okurlara kitap önereceksiniz.
Git, Rust 1.90 veya daha yeni bir sürüm ve Cargo gerekir. CPU üzerinde
eğitim Rust ile yapılır. Örnek veriler projeye dahildir.

## 1. Verileri kontrol edin

```sh
{{#include ../design/start.txt:check}}
```

Eğitim için 90, doğrulama için 30 satır olduğunu kontrol edin. Model,
dört ölçümden yararlanarak üç süsen türünü ayırt eder. 30 satırlık test
kümesini son değerlendirmeye kadar kullanmayın.

Daha büyük veri kümeleri için [harici disk kullanın](config.md#use-an-external-drive).
`TABRIVET_DATA_ROOT` değişkenine mevcut bir klasörün mutlak yolunu atayın.
Yolu `cargo xtask data-root` ile kontrol edin. YAML dosyasına `"@data/bike/train.csv"` yazın.

## 2. Eğitimi duraklatıp sürdürün

```sh
{{#include ../design/start.txt:train}}
```

İlk komut yedi güncellemeden sonra durur. `resume` ağırlıkları ve satır
sırasını geri yükler, ardından eğitime kaldığı yerden devam eder.
Bu sırada CSV dosyalarını değiştirmeyin. Her deney için yeni bir klasör seçin.

## 3. Modeli değerlendirin ve tahminleri kaydedin

```sh
{{#include ../design/start.txt:score}}
```

`best.safetensors`, doğrulama verilerinde en düşük `log_loss` değerini
veren modeli içerir. Modelin çok emin olduğu yanlış tahminler bu kaybı
daha fazla artırır. `accuracy` doğru tahminlerin oranıdır. Bu oran ne
kadar yüksekse o kadar iyidir.
`runs/flowers/predictions.csv` dosyasında her çiçek için tahmin edilen
sınıf ve üç olasılık bulunur. Satır sırası girdiyle aynıdır.

`confusion_matrix` içinde satırlar gerçek türü, sütunlar tahmini gösterir.
Ana köşegen dışındaki sayılar hataları gösterir. `top2.csv` her çiçek için
en olası iki türü listeler. Gerçek türün bu iki seçenek arasında yer alma
oranını görmek için `top_k_accuracy` altında `k = 2` değerine bakın.
[26 harfle de deneyin](classification.md#shortlist-three-letters).

[Elle yazılmış bir rakam için üç tahmin deneyin](ensemble-review.md#shortlist-three-digits).
Doğrulama kümesindeki 414 numaralı görüntü için listedeki seçenek sayısını ikiden üçe çıkarın.
Listeye hangi rakam eklendi? İlk iki seçeneğin olasılıkları değişti mi?

[Üç haber kategorisi önerin](class-session.md#follow-one-reader).
Doğrulama kümesindeki 13 numaralı ziyaretçi için **Seed 42**, **Seed 7** ve **Seed 123** sonuçlarını **Mean** sonucuyla karşılaştırın.
Hangi kategori yalnızca her kategori için üç olasılığın ortalamasını aldığınızda görünüyor?
Okur bu kategoriyi seçti mi?

[Aynı üç haber kategorisini önermenin ne kadar sürdüğünü ölçün](class-speed.md#time-the-same-list).
**MSNBC · Mean** için **Dense · 512** seçeneğini belirleyin, ardından **Rows/s** değerini **Calls/s** değerine bölün.
Sonuç neden 512’nin altında kalıyor?

[Birden fazla okur için aynı listeyi kullanın](row-groups.md#compare-the-batches).
**MSNBC** ve **CSR** ile **Whole file** ve **32** için **Retained bytes** değerlerini karşılaştırın.
**Grouped** küçük gruplarda neden daha fazla bellek kullanabilir?

### Tek eğitimle üç tahmin alın

```sh
{{#include ../design/start.txt:shared}}
```

`runs/petals` klasöründe doğrulama kümesindeki ilk çiçek için `probability_2`
değerlerini karşılaştırın. `first.csv`, 0 numaralı üyenin çiçeğin virginica
olma olasılığına ilişkin tahminini, `mean.csv` ise [üç üyenin ortalamasını](ensemble.md#train-three-members-together) gösterir.

`widths.svg` dosyasını açın. Taç yaprağı genişliği 1,5 ve 1,6 cm olan
çiçeklerdeki [iki hatayı bulun](groups.md#two-missed-flowers). Her grupta kaç çiçek var?

`cargo notebooks petals` komutunu çalıştırın. [38. derste](shared-ensemble.md#try-two-flowers)
`row` değerini `1` yerine `13` yapın. Üç üye de çiçeğin türünü yanlış tahmin etti.
Olasılıkların ortalamasını alırsanız doğru türü bulabilir misiniz?
Digits için [model boyutlarını karşılaştırın](shared-ensemble.md#compare-file-size-and-ram):
398.880 → 142.680 bayt. Test verilerinde log kaybı ↓ arttı mı, azaldı mı?

Otomobil verilerinde [tek bir ağı, ağırlıkları paylaşan üç ağla karşılaştırın](tuning.md#compare-one-network-with-three-shared-members).
Önce **42 + 7**, sonra **All three** seçeneğini seçin. Her durumda hangi
modelin ortalama doğrulama log kaybı ↓ daha düşük? **123** tohumunu eklemek
sonucu ne kadar değiştiriyor?

### Sınıflandırma olasılıklarını ayarlayın

Harf tanıma modelinin [olasılıklarını ayarlamak](classification.md#adjust-the-probabilities)
için `calibration.csv` dosyasını kullanın. Güven düzeyi değişse de sınıf
sıralaması aynı kalır. Yalnızca test için ayırdığınız `test.csv` üzerinde
ayar öncesi ve sonrası **log loss ↓** değerlerini karşılaştırın. Düşük değer daha iyidir.

```sh
{{#include ../design/start.txt:probabilities}}
```

`runs/probabilities/before.svg` ve `after.svg` dosyalarını açıp her bantta ortalama güveni (daire) doğrulukla (baklava) karşılaştırın. [Güvenilirlik grafiği hakkında bilgi edinin](classification.md#plot-reliability).

[Elle yazılmış iki rakamı karşılaştırın](shared-temperature.md#try-the-same-guess-twice).
Başlangıç değeri **42** iken **Fitted** seçeneğini seçin. Model hem
6. hem de 10. satırda **9** tahmininde bulunuyor. Hangi satırda
aslında **5** yazıyor? Modelin güveni arttıkça o satırın logaritmik
kaybı neden artıyor?
`cargo notebooks prism` komutunu çalıştırıp `digit.svg` dosyasını açın.
[679. satırda](shared-temperature.md#can-the-first-two-guesses-both-gain-probability) hem 4’ün hem 5’in olasılığı artıyor. Hangi rakamın olasılığı en çok düşüyor?

[İki farklı grup boyutunu karşılaştırın](shared-scratch.md#try-two-batch-sizes).
**Spambase** için **Heap requests** ölçüsünü seçin ve **Dense · 1** yerine
**Dense · 32** ayarını deneyin. **Reuse** ile 425 iletiyi işlemek için
neden yalnızca 439 bellek ayırma isteği yeterli?

[Aynı iletilerin işlenme süresini ölçün](shared-speed.md#compare-one-call-with-a-batch).
**Scaled · full** ve **Dense · 32** ayarlarını koruyun.
**Rows/s** ve **Calls/s** değerlerini karşılaştırın.
Çağrı başına ortalama satır sayısı neden 32’den az?
Son çağrıda kaç ileti var?

[Sabit bir genişlik deneyin](residual-speed.md#compare-the-two-builds).
**Spambase** için **Scaled · top 1** ve **Rows · 32** seçeneklerini belirleyin.
**Warm call** ve **p99** değerlerini karşılaştırın.
**Fixed** her iki zaman ölçümünde de altı turun tamamını kazandı mı?

[Alıcı ve ürün anahtarını izleyin](shared-categories.md#compare-the-input-buffers).
**Mean** ve **Direct · 1** seçili kalsın. Karma kovası sayısını **256** yerine **128** yapın.
**Dense scratch** artık neden her çağrıda yalnızca bir kez bellek ayırıyor?

## 4. YAML ile kitap önerin

```yaml
{{#include ../examples/shelf/recommend.yaml}}
```

`target` ilgililik düzeyini, `group` ziyaret kimliğini, `categorical` ise
kategorik sütunları belirtir. Satırları ziyaret kimliğine göre sıralayın.
Aynı ziyarete ait tüm satırları tek bir veri kümesinde tutun.

```sh
{{#include ../design/start.txt:books}}
```

`runs/books/books.csv` her okur için iki kitap önerisi içerir. `vectors.csv`
her aday için 16 boyutlu bir vektör içerir. Sayısal bir değer tahmin etmek
için `examples/mpg/regression.yaml` örneğini deneyin.

```sh
{{#include ../design/start.txt:bookmarks}}
```

[34. derste](rank-map.md#move-the-second-bookmark) her iki listenin başında da
okurun sevdiği bir kitap var. Sevdiği diğer kitap beşinci sıradan ikinci
sıraya çıkınca **MAP@5 ↑** değeri **0,70’ten 1,00’e** yükseliyor.
MRR@5 ise 1’de kalıyor. İkinci adımda `second = 3` yapın. MAP@3 nasıl değişiyor?

`cargo notebooks regression` örneğinde **RMSE ↓** hatayı galon başına mil
cinsinden ölçer. Büyük hatalara daha fazla ağırlık verir. RMSE ne kadar
düşükse o kadar iyidir. [Sonuçlar ve grafikler](evaluation.md).

[Bench Atlas](bench-atlas.md) ile TabRivet, XGBoost ve scikit-learn’ü karşılaştırın.
Önce **Bike Sharing**, sonra **Warm p95** seçeneğini seçin. 64 satırlık bir
istek ne kadar sürüyor? Tahmin hatasını ve en yüksek bellek kullanımını da inceleyin.

[IEEE-CIS](bench-atlas.md#how-many-frauds-can-reviewers-catch) için
**Frauds found** ile **ROC-AUC** değerlerini karşılaştırın. İşlemlerin
yalnızca %1’ini inceleyebiliyorsanız işlem geçmişi işe yarıyor mu?

[Olist](bench-atlas.md#which-orders-will-arrive-late) verilerinde
**Average precision** değeri en yüksek olan model hangisi? Yalnızca
96 siparişi inceleyebildiğinizde de en çok gecikmeyi bu model mi buluyor?
[Dört hafta](bench-atlas.md#what-if-we-wait-four-weeks) bekleyince kaç gecikmeli teslimat daha ortaya çıktı?
Route’ta [hangi etiketler](bench-atlas.md#which-labels-changed-the-winner) kazananı değiştirdi?
[Sayısal değerleri doğrusal rampalarla kodladığınızda](bench-atlas.md#do-ramps-help-on-olist) hangi model geciken 16 siparişi buluyor?

[Concrete](bench-atlas.md#what-if-you-train-again) için **Seed 123** seçin.
Hangi XGBoost sürümünün RMSE değeri daha düşük? **Ramps 32** ile karşılaştırın.
[Yeni karışımlarda](bench-atlas.md#do-ramps-still-help-with-extra-features)
doğrulama hatası en düşük model, testte de en düşük hatayı veriyor mu?

```sh
{{#include ../design/start.txt:analyze}}
```

`runs/cars.svg` dosyasındaki [korelasyon haritasını](analysis.md) açın.
Daha ağır araçlar genellikle bir galon yakıtla daha az mil yol katetmiş
(**r = −0,89**). İki aracın motor gücü bilgisi eksik olduğu için motor
gücüyle ilgili hücrelerde yalnızca 278 araç hesaba katılır.

`runs/calendar.svg` dosyasında [bisiklet kiralama verilerini](analysis.md#plot-category-shift)
inceleyin. 547 eğitim gününün 92’si ve 92 doğrulama gününün tamamı
temmuz–eylül dönemine denk gelir. **%83,18** değeri tahmin hatasını
değil, günlerin aylara göre dağılımındaki değişimi gösterir.

Aynı arabadaki ağırlık ve motor gücünü birlikte karıştırınca, 58 doğrulama
aracında 10 karıştırmanın ortalamasında RMSE 5,30 mpg arttı. Düşük RMSE daha
iyidir. Bu, modelin bu özelliklere ne ölçüde dayandığını ölçer; nedenselliği
değil. [İlişkili girdileri birlikte karıştırma](embeddings.md#shuffle-related-inputs-together).

```sh
{{#include ../design/start.txt:shuffle}}
```

[Microsoft Web doğrulamasında](msweb.md#when-a-shuffle-helps) metni karıştırmak NDCG@10 ↑ değerini ortalama 0,00045 artırdı; bu yüzden bildirilen sıralama kaybı artışı negatiftir.

Sonraki deneme olarak `cargo playbook --peer-votes` komutuyla her referans ziyaretçisinin gördüğü diğer alanlara bir oy dağıtmasını sağlayabilirsin. Ortalama güvenin yerine bu yöntem kullanıldığında [Microsoft Web doğrulamasında](msweb.md#when-a-shuffle-helps) NDCG@10 ↑, seed 42 ile 0,54914'ten 0,56576'ya yükseldi. [Eş oyları tarifi](peer-votes.md).

Yalnızca oy kuralını denemek için `cargo xtask peer-links --archive` komutunu çalıştır. [Alan başına on bağlantı](peer-votes.md#how-many-links-do-you-need) tutulduğunda grafın kapladığı alan ilk boyutunun %15’ine indi ve 2.625 yerine 2.622 gizli ziyaret bulundu.

`cargo xtask sparse-inputs --archive` komutunu çalıştır ve MSNBC doğrulama
kümesindeki aynı ziyaretçiler için [CPU’da iki girdi biçimini karşılaştır](sparse-inputs.md#follow-one-visitor):
yoğun ve satır bazında sıkıştırılmış seyrek (CSR). Yığın boyutu 8.192 iken
tek iş parçacığıyla tüm sürecin en yüksek RAM kullanımının medyanı ↓
10,33 MiB’den 7,24 MiB’ye düştü. Tahminler değişmedi.

`cargo xtask embedding-reuse --archive` komutunu çalıştır ve verileri gizli
katmanlardan iki kez geçirmek yerine [özgün gömme vektörlerini normalleştirmeden yeniden kullan](embedding-reuse.md#keep-the-original-vector).
Yukarıdaki CSR ayarlarıyla aynı 37.053 ziyaretçi için gömme vektörlerini
oluşturma ve tahmin yapma süreleri toplamının medyanı ↓ 21,91 ms’den
14,40 ms’ye düştü. Tahminler değişmedi.

`cargo notebooks shuffle` komutunu çalıştır. Dosya ocak ayında başlıyor. İlk seçilen
32 gün arasında temmuzdan bir gün olabilir mi? [1, 4 ya da 18 grubu karıştır](packing.md#which-days-can-meet).
Yalnızca 18 grupluk blok temmuza ulaşır. Doğrulama verisinde ortalama Poisson sapması ↓ da bu ayarda en düşük çıktı.

[MSNBC deneyinde](suffix.md#follow-five-clicks) 91 numaralı ziyaretçiyi seç ve derinliği 5’e
ayarla. Son tıklama `misc` bölümünde. Eğitim verilerinde beş tıklamanın
da aynı sırada olduğu tek örnekte sonraki tıklama yine `misc` bölümünde.
Gücü 1’den 100’e çıkar. İlk sıradaki tahmin `misc` (%83,92) yerine
`local` (%58,74) oluyor. Doğrulama verilerinde de sonraki tıklama `local`
bölümünde. [Daha kısa dizilerin görülme sıklığı](clicks.md#fit-and-reuse-history-counts)
tek bir örnekten daha etkili olabilir. Bu kez işe yaradı ama her zaman yaramaz.

`cargo notebooks similar` komutunu çalıştır ve [19. derste bir harfin izini sür](letter-neighbors.md#follow-a-letter).
Doğrulama verisinin 9. satırındaki harf D. Eğitim verisindeki en yakın
satırda standartlaştırılmış girdilere göre H, öğrenilen gömme vektörlerine
göre D var. 12. satırı dene: Bu kez doğru harfi girdilerle buluyorsun.

`cargo notebooks digits` komutunu çalıştır ve [20. derste bir rakamın izini sür](digit-votes.md#follow-a-digit). Üç eğitim örneğine oy verdir. Doğrulama verisinin 205. satırında oyları birleştirmek yanlış 8'i doğru 1'e; 337. satırında ise doğru 2'yi yanlış 1'e çevirir. Satırları, ardından 48 ve 769 aramayı karşılaştır: İkisi de 760 doğru sonuç verse de log kaybı ↓ (düşük olması daha iyi) değişiyor mu?

`cargo xtask compact-index --archive` komutunu çalıştır ve [iki harfin nasıl yer değiştirdiğini](compact-index.md#when-two-letters-swap) izle. Letters doğrulama verisinin 1169. satırında `--index-precision int8` ile yapılan yuvarlama üçüncü oyu değiştirir. Doğru yanıt E iken model artık S der.

`cargo notebooks links` komutunu çalıştır ve [15. derste ürün başına bağlantı sayısını değiştir](graph-sweep.md).
128 ürün için her alıcıya bir oy verildiğinde doğrulama verisinde en yüksek recall@50 ↑
50 bağlantıyla (%70,84), yeniden sıralamadan önce en yüksek NDCG@10 ↑ ise
5 bağlantıyla (0,3180) elde edildi. Her iki ölçütte de yüksek değer daha iyidir.

`cargo notebooks trolley` komutunu çalıştır. Örnekteki 128 ürün arasında arama
yapıp ilk beş sonucu filtrelediğinde 0 numaralı alıcıya hiç öneri kalmaz.
Yalnızca koşulları karşılayan 102 ürün arasında arama yaptığında ise beş öneri
çıkar. Int8 ile hangi ürün beşinci sıradan dördüncü sıraya yükselir?
[39. dersi dene](dense-filter.md#try-the-search-in-rust).
7. adımda seyrek satırlarla aynı puanları elde edersin.
[Seyrek satırlar her zaman daha az yer kaplar mı?](csr-cosine.md#when-does-csr-save-space)

`cargo xtask repeats --archive` komutuyla [ilk kez alınan ürünlere yönelik isabetleri karşılaştır](repeats.md).
2.877 üründe tekrar satın alma bonusu 1 iken ilk 10 öneride 28 isabet vardı.
Her üçüncü sırayı müşterinin daha önce almadığı bir ürüne ayırınca bu sayı 297’ye çıktı.
128 ürün için `cargo notebooks repeats` komutunu çalıştır ve [aynı kuralı
RankNet ile dene](repeats.md#let-ranknet-fill-the-shelf). İlk 10 öneride
ilk kez alınan ürünlere yönelik isabet sayısı 366’dan 463’e çıktı.

`cargo run --example history` komutuyla [0 numaralı müşterinin alışverişlerine bak](retail.md#follow-one-shopper-across-windows).
Bu müşteri 1 Ağustos’tan önceki 30 günde alışveriş geçmişindeki 21 ürünün 10’unu aldı.
Komutun sonuna `-- --within-days 8` eklersen kaç ürün sayılır?

1 Ekim itibarıyla [alışveriş geçmişinden üç satır iste](retail.md#look-up-one-shopper).
0 numaralı müşterinin alışveriş listesi neden iki kez görünüyor? Aradaki `1,3976,,` ne anlama geliyor?

```sh
{{#include ../design/start.txt:counts}}
```

[Yalnızca alışveriş kayıtlarını okumak](retail.md#work-from-events-alone) için `--products 128` ekleyin.
Ürün adları olmadan da aynı CSV dosyasını alıyor musunuz?
Şimdi `--max-events 79149` ekleyin. [Hangi kayıt sınırı aşıyor?](purchase-csv.md#try-eight-receipts)

[Sekiz fiş örneğinde](purchase-csv.md#export-every-earlier-buyer) `--all-shoppers` seçeneğini deneyin.
8 numaralı müşterinin satır numarası 2. gün ile 5. gün arasında neden değişiyor?

[Her istek için bir liste oluşturun](live-profiles.md#move-the-date).
`--before 304` yerine `--before 365` yazın. 3976 numaralı müşterinin
listesinde neden artık 116 numaralı ürün ilk sırada? Bir de 372. günü
deneyin. `no_candidates` ile `no_profile` arasındaki fark nedir?

```sh
{{#include ../design/start.txt:live}}
```

[9 numaralı müşterinin profilindeki sözcükleri izleyin](inverted-cosine.md#follow-one-word).
Önerilebilecek ürünlerden yalnızca 36’sının adında profildeki sözcüklerden
biri geçiyor. Paspas (ID 0) sıfır puanla neden 37. sırada?
`--explain 22` seçeneğini deneyin.

```sh
{{#include ../design/start.txt:postings}}
```

[Yalnızca pozitif puanları tutun](live-profiles.md#stop-at-the-last-positive-score).
598 numaralı müşteri için neden `no_profile` yerine `no_positive` görünüyor?

[Blok genişliğini](inverted-cosine.md#reuse-32-product-sums) 32’den 1’e
düşürün. Listelere erişim sayısı 104’ten 3.120’ye çıktığı hâlde paspas
neden 37. sırada kalıyor?

`cargo notebooks buckets` komutunu çalıştır ve 31. derste [iki ürünü karşılaştır](hash-buckets.md#follow-two-products).
256 grup kullanıldığında 203 numaralı müşterinin iki anahtarı da 159.
gruba düşer. **Hash 1,024** seçeneğine geç. Müşterinin hangi ürünü tekrar
satın alma olasılığı daha yüksek? XGBoost karar ağaçları da aynı yanıtı veriyor mu?

`cargo xtask decay --archive` komutunu çalıştır ve [yakın tarihli alışverişlere daha fazla ağırlık ver](decay.md#compare-the-same-buyers).
2.877 ürünle yapılan ekim ve kasım testinde 38 müşterinin ilk 10 önerisinde
ilk kez alınan ürünlere yönelik isabet sayısı sıfırdan en az bire çıktı.
**Over 30 days ago** seçeneğini seç: Bu müşterilerin 36’sı en son 30 günden
uzun süre önce alışveriş yapmıştı. NDCG@10 ↑ neden düştü?

[Stoktaki sekiz ürünle](features.md#recommend-only-available-products) dene.
0 numaralı müşteriye ilk olarak bir beslenme çantası öneriliyor.
`--within` listesinden `4` değerini çıkar ve örneği tekrar çalıştır.
İlk üçe hangi ürün giriyor?

[Kosinüs benzerliği ile BM25’i karşılaştır](buyer-bm25.md#who-gets-a-match).
2.877 ürün, **All** ve **First-time** ayarlarını koruyup **Top 20**’yi seç.
Her yöntem 617 alıcının ilk kez satın aldığı en az bir ürünü doğru tahmin
etti. Kaç alıcı için iki yöntem de doğru tahminde bulundu?

`cargo notebooks snap` komutunu çalıştır. [2738 numaralı müşteri](buyer-bm25.md#follow-shopper-2738)
için **Top 4** yerine **Top 5** seç. Hangi yöntem oyun kartlarını öneriyor?

[Üç müşteri ve listede yer almayan bir tabak örneğini](sparse-reports.md#try-three-shoppers) dene.
Üçüncü önerinin puanı **−1** olmasına rağmen bu öneri eklenince hatırlama oranı ↑
neden **%16,7’den %33,3’e** çıkarak iki katına çıkıyor?

```sh
{{#include ../design/start.txt:sparse_reports}}
```

[Rapor sürelerini karşılaştır](sparse-reports.md#how-long-does-a-report-take).
2.877 ürün ve **Full** seçiliyken **Discovery** yerine **Ranking** seç.
CSR’nin okumadan atlayabildiği 300.039 puan hangi müşterilere ait?

`cargo xtask hybrid-age --archive` komutunu çalıştır ve [yalnızca metin aramasını değiştir](hybrid-age.md#change-one-search).
2.877 ürün için **Text** ve **Recall@50** ↑ seçeneklerini seç.
Yalnızca metin aramasında yakın tarihli alışverişlere daha fazla ağırlık verildiğinde hatırlama oranı %30,35’ten %31,23’e yükseldi.
128 ürüne geçtiğinde de bu oran yükseliyor mu?

`cargo notebooks diversity` komutunu çalıştır ve [18. derste](diversity.md#move-the-red-clock)
kırmızı saatin sırasına bak. Metin benzerliği cezasını 8 yapınca bir
müşterinin rafında kırmızı saat 2. sıradan 5. sıraya geriliyor.
Tüm doğrulama raflarında ortalama metin örtüşmesi ↓ 0,1195’ten 0,1012’ye
düşüyor. Aynı raftaki ürünler birbirine daha az benziyor ama sıralama
doğruluğu biraz azalıyor: doğrulama verilerinde NDCG@10 ↑ 0,5131’den
0,5071’e düşüyor.

## 5. Tahmin aralığını kontrol edin

Model, denizkulağı kabuğundaki halka sayısını tahmin eder. Aralık genişliğini
belirlemek için `calibration.csv`, kapsama oranını ölçmek için `test.csv`
kullanın. Bu iki dosyayı eğitim ve model seçimi dışında tutun.

```sh
{{#include ../design/start.txt:intervals}}
```

`runs/rings/regions.csv` dosyasında `lower` alt sınırı, `upper` üst
sınırı gösterir. `coverage` gerçek değerlerin ne kadarının aralıkta
kaldığını belirtir. %90 hedefi ortalama için geçerlidir, her bir kabuk
için garanti vermez. Aralık genişliğini kabuğun özelliklerine göre
ayarlamak için `--upper-model` ile [iki kantil modelini](calibration.md#vary-the-width-by-row) birleştirin.

`cargo notebooks robust` komutunu çalıştırın ve [17. dersteki dayanıklılık deneyini](robust.md) yapın.
Bu yapay stres testinde her 20. eğitim örneğinin halka sayısını onla çarpın (122 etiket).
Değiştirilmemiş aynı 453 kabukta üç tohumun ortalama doğrulama RMSE değerini karşılaştırın: MSE ile eğitim 4,32 halka, Huber δ=0,25 ile eğitim 2,09 halka verir; RMSE ↓ ne kadar düşükse o kadar iyidir.
Orijinal etiketlerde MSE kazanmıştır.

Değiştirilmiş aynı etiketler ve Huber δ=0,25 ile [dayanıklı ölçeklendirme](scaling.md) ortalama doğrulama RMSE’sini 2,086’dan 2,017 halkaya düşürdü. `cargo xtask robust --scaling --archive` ile doğrulayın.

Şimdi δ’yı sabitlemek yerine `training` altına `huber_cutoff: 1.0` ekleyerek [Huber eşiğini bir halkada sabitleyin](scaling.md#hold-the-cutoff-at-one-ring). Aynı değiştirilmiş halka sayılarıyla ortalama doğrulama RMSE’si (ne kadar düşükse o kadar iyi) standart ölçeklendirmede 2,058 halkadan dayanıklı ölçeklendirmede 2,017 halkaya düştü. Dayanıklı ölçeklendirme üç tohumda da daha iyi sonuç verdi.

Türlere göre sınıflandırma hatalarını görmek için `cargo notebooks classification` çalıştırın.
[Rust not defterlerinde](notebooks.md) aynı rastgele sayı tohumlarıyla test verilerini kullanmadan
[ayarları karşılaştırabilirsiniz](tuning.md).

## 6. Sinyalleri ve sıralamaları karşılaştır

```sh
{{#include ../design/start.txt:signals}}
```

[23. Rust dersinde](energy.md#follow-a-reading) doğrulama kümesindeki iki
ölçümü karşılaştır: `t=1011` (870 Wh) ve `t=1017` (110 Wh). İkinci değer
ne zaman tahmin ediliyor? İlk ölçümün yapıldığı `t-6` anında.
RMSE ↓ ne kadar düşükse o kadar iyi.

[24. derste](motion.md#follow-a-window) doğrulama kümesinde `row = 173`
yerine `row = 0` seç. Her iki zaman penceresinde de aynı kişi ayakta.
Model 173. satırda kişinin oturduğunu sanıyor. Doğruluk oranı ↑ ne kadar
yüksekse o kadar iyi.

Her iki kümede de kimin verileri var? `group-folds` çıktısına bak.
0 numaralı katta üç kişiye ait 1.078 zaman penceresi doğrulama için ayrılır.
Eğitimdeki 4.884 zaman penceresinin tamamı diğer 14 kişiye aittir.
[Kişiye göre gruplama ile satırları rastgele bölmeyi karşılaştır](folds.md).

[`audit-labels`](time-folds.md#which-labels-are-missing) komutunda
`--test-start 20` yerine `--test-start 21` yaz. Hangi teslimat,
doğrulamada gözlenen gecikme oranını %0’dan %50’ye çıkarıyor?

`time-folds` örneğinde 16:30 için tahmin 15:30’da yapılır.
[Her iki aralığı da dört satıra indir](time-folds.md#move-the-clock).
Model seçiminde kullanılan son ölçüm 15:40’ta, yani on dakika geç gelir.

İki aralığı da tekrar beş satıra çıkarıp `backtest` komutunu çalıştır.
[Beş haftalık raporda](time-folds.md#fit-and-score-all-five-weeks)
`pooled` ile `equal_fold` değerlerini karşılaştır. RMSE ↓ neden
90,03 Wh’den 89,60 Wh’ye değişirken MAE ↓ 48,58 Wh’de kalıyor?

Özgün CSV dosyasıyla [`score-folds`](time-folds.md#rescore-the-saved-forecasts)
komutunu çalıştır. Değerlendirme neden 7.630. satırda başlıyor?
İlk 7.629 ölçüm geçmiş verileri oluşturuyor. `rows` alanının yalnızca
5.040 tahmini saydığını doğrula.

[Dışa aktarılan dosyadaki 2.017. kaydı bul](score-folds.md#match-a-prediction-to-a-reading).
**Expanding** seçeneğinden **Rolling** seçeneğine geç. Ölçüm 640 Wh
olarak kalırken tahmin neden değişiyor?

[Kıyaslama atlasında Online Retail’i bul](atlas-ranking.md#online-retail).
Test kümesinde 428.928 aday ve 3.351 liste var. Yalnızca satın alınan
ürün içeren 1.521 liste NDCG@10 ↑ hesabına giriyor. Puan ne kadar yüksekse o kadar iyi.

## 7. Kaç iletiyi inceleyebilirsin?

```sh
{{#include ../design/start.txt:review}}
```

İki derste de tohum değerini 42 yap ve yalnızca doğrulama verilerini
kullan. [25. derste](spam.md#choose-a-review-budget) Spambase’deki
875 iletinin %10’unu incele. Seçilen 87 iletinin 86’sı spam (kesinlik ↑).
Ancak bu, toplam 333 spam iletinin yalnızca %25,83’ü (duyarlılık ↑).
`review_percent = 20` ayarıyla 333 iletinin 173’ünü yakalarsın.

[26. derste](bank.md#follow-the-calls) model, Bank verilerinde bir kez
bile `yes` tahmininde bulunmadan %88,93 doğruluk ↑ elde ediyor. Oysa
sonraki 8.238 görüşmenin 912’sinde müşteri vadeli hesap açmış.
`parts = 3` yerine `parts = 2` yaz ve tahmin edilen hesap sayısıyla
gerçek sayıyı karşılaştır.

[Tek listeyle beş listeyi karşılaştır](groups.md#one-queue-or-five).
İlk %10’u incelediğinde günlük listelerde vadeli hesap açan 109 kişiyi,
tek listede ise 107 kişiyi bulursun. %50’de hangisi daha fazlasını bulur?

[CSV okuma sürelerini karşılaştırırken](analysis.md#compare-the-same-csv-twice)
**Bank · Grouped** seçeneğini seç. **Reuse** hem 1. hem de 4. turda
daha mı hızlı? Altı ölçüm çiftini görmek için `cargo xtask csv-speed --archive` komutunu çalıştır.

Şimdi Spambase üzerinde ayrı ayrı eğitilen üç modelin tahmin ettiği olasılıkların ortalamasını al.

```sh
{{#include ../design/start.txt:inbox}}
```

`runs/inbox/budgets.svg` dosyasını aç. [Tek bir listenin](ensemble-review.md#where-did-20-places-go)
ilk %10’unu incelersen 87 iletinin 86’sı spam çıkar. 81 grubun her birinden
ilk %10’u seçtiğinde neden toplamda yalnızca 67 iletiyi inceliyorsun?

## 8. RankNet hangi restoranları karşılaştırıyor?

```sh
{{#include ../design/start.txt:preferences}}
```

Tohum değeri 42 olduğunda ilk güncellemede `U1010` kodlu müşterinin
verdiği puanlar kullanılır. Sekiz restorandan 28 çift oluşur. RankNet
puanları eşit olan 11 çifti atlar ve kalan 17 karşılaştırmayı tek bir
güncellemede kullanır.

İlk çiftteki `[71, 74]` sayıları sıfırdan başlayan veri satırı
numaralarıdır. 1 puan alan 71. satır, 0 puan alan 74. satırı geçer.
[05. derste](rank-pairs.md#follow-one-update) `update = 72` yazıp
yalnızca sekiz müşteriden oluşan kısa bloğu incele.

`cargo xtask rank-weighting --archive` komutunu çalıştır ve [iki yöntemi de aynı çiftlerde dene](rank-weighting.md#try-the-same-pairs).
Listenin üst sıralarındaki yer değişimlerine daha fazla ağırlık vermek
sıralamayı her zaman iyileştirmez. Online Retail’de doğrulama sonuçlarına
göre Swap seçildi, ancak üç farklı tohumla yapılan testlerde ortalama
NDCG@10 ↑ puanı 0,45724’ten (Uniform) 0,45666’ya (Swap) geriledi.
Puan ne kadar yüksekse o kadar iyi.

### Eğitimi ne zaman durdurmalı?

```sh
{{#include ../design/start.txt:stopping}}
```

`runs/diner-stopping/report.json` dosyasında iki ayar için de tohum
değeri 123 olan sonuçları bul. `best_epoch` seçilen turu gösterir.
`completed_epochs` iyileşme beklenen turları da sayar. `min_delta: 0.01`
ayarında eğitim 16 yerine 6 turda bitti. Doğrulama verilerinde
**NDCG@10 ↑** 0,8821’den 0,8573’e düştü. Yüksek puan daha iyidir.
[Peki, yeni müşterilere yapılan öneriler nasıldı?](stopping.md#did-shorter-training-help)

İkinci komut, yeniden eğitim yapmadan [örnek kaydı okur](stopping.md#replay-a-saved-run).
`patience: 0` için 17. turun sonucu gerekir. Kayıt 16. turda bittiği için
`insufficient_history` sonucunu görürsün.

### Model kaç kez eğitilecek?

```sh
{{#include ../design/start.txt:search}}
```

Önizleme eğitimi başlatmaz. Arama tohumu `2026` olduğunda 12 ayar arasından
**1, 3, 6 ve 8** numaralı olanlar seçilir. Her ayar için aynı üç eğitim
tohumu kullanılır. Bu yüzden `fits` alanında 36 yerine **12** görürsün.
[Yalnızca dört ayar denersen neyi kaçırırsın?](tuning.md#what-did-four-trials-miss)

[Aramayı iki oturumda tamamlamayı](tuning.md#finish-a-search-in-stages) dene:

```sh
{{#include ../design/start.txt:recovery}}
```

İlk komut altı modeli eğittikten sonra duraklar. `next_trial: 6` ve
`next_seed: 42` değerlerini kontrol et. İkinci komut kayıtlı altı modeli
doğrular, kalan altı modeli eğitir ve **6** numaralı ayarı seçer.
1 ve 3 numaralı ayarların sonuçlarında `recovery: "reused"` ifadesini ara.

[Süre ve bellek kullanımını karşılaştır](tuning.md#how-much-work-does-recovery-save).
Baştan başlamak yerine kaldığın yerden devam ettiğinde ortanca zaman
kazancı **2,93 saniye** oldu. Kaydedilen altı model için neden 88 eğitim
turunun yalnızca 30’u gerekti?

[Aramayı altı ayara genişlet](tuning.md#grow-a-completed-search).
12 model yeni klasöre kopyalanır. Yalnızca 4 ve 10 numaralı ayarlar için
eğitim gerekir. Hangisi önceki en iyi sonucu geçiyor?

```sh
{{#include ../design/start.txt:extend}}
```

[İki kazananı karşılaştır](tuning.md#is-it-faster-to-extend-the-search).
Aramayı genişletmek **1,72 sn**, tüm modelleri yeniden eğitmek **4,19 sn**
sürdü. Ortalamada 10 numaralı ayar kazanıyor. Rastgelelik tohumu 42
olduğunda hangisi restoranları daha iyi sıralıyor?

10 numaralı ayarın üç modeliyle her restorana puan ver, ardından
[restoranları ortalama puana göre sırala](ensemble.md#rank-the-mean-score).

```sh
{{#include ../design/start.txt:rankmean}}
```

Doğrulama verilerinde birleşik listenin NDCG@10 ↑ puanı **0,8687**,
üç modelin NDCG@10 puanlarının ortalaması ise **0,8658**. Yüksek puan
daha iyidir. `runs/diner-six/top3.csv` dosyasında `U1004` için hangi
restoran ilk sırada?

28 müşterinin tamamı için [aynı Rust oturumunu kullan](ensemble.md#serve-one-diner-at-a-time).
84 öneriyi CSV dosyasıyla karşılaştır. `U1004` için hangi iki restoran
aynı puanı aldı?

```sh
{{#include ../design/start.txt:rankserve}}
```

[`k=10` için aynı üç modeli karşılaştır](ensemble-session.md#compare-one-request).
**Restaurants · Rows** seçeneğini seç. Modeller yüklendikten sonra
sorgu başına süre 6,63 µs’den 5,76 µs’ye düştü. **Peak RAM** görünümüne
geç. Hangi yöntem altı turun hepsinde daha az bellek kullandı?
Her iki ölçümde de düşük değer daha iyidir.

### Her müşteriye üç restoran öner

Modeli eğit, ardından [her müşterinin listesini ayrı ayrı sırala](ranking.md#serve-one-list-at-a-time).

```sh
cargo tabrivet train examples/restaurants/ranking.yaml --run runs/dining
cargo run --no-default-features --example rank_session -- runs/dining/best.safetensors
```

`U1004` için ilk sonuca bak. `135106` numaralı restoran girdi listesinde
sekizinci sıradayken (`index = 7`) ilk sıraya çıktı.
Puanlar eşitse girdide daha önce gelen satır öncelik kazanır.

Şimdi `venue.yaml` ile [restoran kimliğini ekle](rank-inputs.md#try-two-restaurant-models).
İki çıktının ilk ve son satırlarını karşılaştır. Girdi kanalı sayısı
38’den 169’a çıkıyor ama 64 bitlik bir Mac’te her oturum yine 224 bayt
tampon alanı ayırıyor.

## 9. Hangi ürün ilk ona giriyor?

```sh
{{#include ../design/start.txt:shoppers}}
```

[27. ders](shoppers.md#follow-the-purchase): Online Retail (doğrulama,
tohum değeri 42). Benzer tercihlere sahip en fazla 200 müşterinin
oyları eklenince sıraların nasıl değiştiğini karşılaştır: müşteri 1754,
ürün 115 (çay bardağı), 17 → 9; müşteri 1512, ürün 53 (beslenme çantası),
10 → 12.

Yalnızca ilk 10 sıra sayılır. NDCG@10 ↑ ne kadar yüksekse o kadar iyi.
Görüntüleyicide `Gain` ile `Loss` arasında geçiş yap veya 2. adımda
`shopper`, `product` ve `k` değerlerini değiştir. Yalnızca oy görünümü değişir.

## 10. Ses hangi frekansta en yüksek düzeye ulaşır?

`cargo notebooks airfoil` komutunu çalıştır. Doğrulama verilerindeki
[15. frekans taramasında](airfoil.md#follow-a-sweep) hangi eğri ölçümler
gibi 4.000 Hz’de tepe noktasına ulaşıyor: `Raw` mı, `Logged` mı?
[28. dersin](notebooks.md) 5. adımında `sweep = 12` ayarını yap ve yalnızca
o hücreyi yeniden çalıştır. 200 Hz’de hangi tahmin ölçüme daha yakın?

`cargo notebooks ramps` komutunu çalıştır ve 32. derste [Airfoil verisindeki 500 Hz ölçümünü izle](piecewise.md).
`examples/airfoil/ramp5.yaml` dosyasındaki `piecewise_bins` ayarı frekans
için beş rampa tanımlar. 4. adımda `i = 3` (400 Hz) değerini dene.
Hangi rampanın değeri değişiyor?

Beşinci adımda sınırları dene. Beş rampa da eğitim verisindeki
en düşük frekansın altında 0’da, en yüksek frekansın üstünde 1’de kalır.
Frekans eksikse (`examples/piecewise.rs` dosyasında `None`) beşi de yine
0 olur ama eksik değer işareti 0’dan 1’e çıkar.
Doğrulama kümesindeki RMSE ↓ değerlerini dB cinsinden karşılaştır:
ne kadar düşükse o kadar iyi.

`cargo notebooks ensemble` komutunu çalıştır ve 33. dersin 3. adımında
[üç tahmini karşılaştır](ensemble.md). `row` değerini `1` yerine `17` yap
ve o hücreyi yeniden çalıştır. 17. satırdaki mikrofon ölçümüne (110,515 dB)
hangisi daha yakın: tohum değeri 42 ile elde edilen tahmin mi, yoksa üç
tahminin ortalaması mı? Mutlak hata ne kadar küçükse o kadar iyi.

## 11. Bir robot gruba katıldı. Haber hangi sayfada yer alır?

`cargo notebooks headlines` komutunu çalıştır. [29. dersteki](notebooks.md)
16 haber başlığının tümü bu alıştırma için uyduruldu.
[Başlığı yeniden yaz](headlines.md#rewrite-the-headline):
`Robot joins band on stage` başlığından `on stage` ifadesini çıkar.
Modelin tanıdığı sözcükler listesinden hangi sözcük kayboluyor?
Hangi konu `entertainment` konusunu geçiyor?

Tahminini kontrol et: `stage` kayboluyor ve `technology` öne geçiyor.

## 12. Çorba hakkında iki yorum. Model farkı anlayabiliyor mu?

`cargo notebooks reviews` komutunu çalıştır. [30. derste](notebooks.md)
[iki kurmaca restoran yorumunu dene](reviews.md#try-a-review):
`Delightful soup` ve `Disappointing soup`. İki yorumda da modelin tanıdığı
tek bir sözcük yok. Bu yüzden yalnızca sözcüklere bakıldığında iki yorumun
da olumlu olma olasılığı aynı (**%50,37**). Art arda gelen üçer karakterlik
grupları da eklediğinde hangisinin olasılığı daha yüksek çıkıyor? Neden?

Tahminini kontrol et: `Delightful soup` **%94,01** ile önde, diğeri **%3,14**.
`Delightful` içindeki `del`, `eli` ve `lig` dizileri, modelin eğitimde
gördüğü `delights` sözcüğünde de var.

```sh
{{#include ../design/start.txt:bundle}}
```

[Kaydettiğin modeli incele](bundles.md). Model **84 sözcük** ve **349 üçlü
karakter grubu** kullanıyor. `labels` listesinde `positive` ikinci sırada.
`runs/soup.csv` dosyasını açıp `p_positive` sütunundaki ilk iki değeri kontrol et.

Aynı Rust oturumunda [üç mesajı dene](messages.md#try-three-messages).
İlk mesaj en sonda tekrarlanıyor. Birinci ve üçüncü mesajın `p_positive`
değerleri aynı mı?

```sh
{{#include ../design/start.txt:messages}}
```

Evet, ikisi de **%94,01**. İkinci mesajın değeri ise **%3,14**.

[Olasılıkları ve vektörleri tek seferde hesapla](text-pair.md#read-the-two-scores).
`runs/soup-vectors.csv` dosyasında `embedding_0` ile `embedding_1`
değerlerini karşılaştır. İkinci yorumda hangi puan daha yüksek?

```sh
{{#include ../design/start.txt:withvector}}
```

`embedding_0` daha yüksek: olumsuz sınıfın puanı **1,71**, olumlu
sınıfınki **−1,71**. [Tek çağrıyı iki çağrıyla karşılaştır](text-pair.md#compare-one-message).
Haziran ayının haber başlıklarında ReLU 32 ile tek çağrı kullanmak,
ısınma sonrasında mesaj başına süreyi **%37,25** azalttı.

```sh
{{#include ../design/start.txt:groups}}
```

`runs/focus.svg` dosyasını açıp [altı yorumu konularına göre karşılaştırın](groups.md#six-reviews).
Model `dish` grubundaki dört yorumun tümünü, `mixed` grubundaki iki
yorumdan ise yalnızca birini doğru sınıflandırdı. Hangi grubun
**logaritmik kaybı ↓** daha yüksek?

**Hangi haber başlığı önce gelir?**

[BM25 ile altı hayalî haber başlığında arama yapın](story-search.md#try-three-queries).
`runs/harbor.csv` dosyasını açın. `Ferry` aramasında `index` sütununda
neden 2, 4’ten önce geliyor? `Orchard` için neden hiç satır yok?

```sh
{{#include ../design/start.txt:story}}
```

Feribotla ilgili iki başlığın da puanı **1,112357**. Puanlar eşitse
katalogda önce gelen satır öne çıkar. Hiçbir başlıkta `Orchard`
geçmediği için `empty_lists` değeri **1** olur.

[Gerçek haberlerden oluşan iki listeyi karşılaştırın](story-search.md#follow-one-query).
Haziran ayındaki 0 numaralı sorguda iki yöntem de ilk beş sonuçta aynı
olayla ilgili iki başlık buluyor. On sonuç gösterdiğinizde hangi yöntem
iki başlık daha buluyor?

[Üç BM25 arama motorunda 14936 numaralı başlığı izleyin](story-engines.md#follow-one-title).
Neden onuncu sıradan dokuzuncu sıraya yükseliyor? Yalnızca `bm25`
kütüphanesi bu başlığa 3859 numaralı başlıktan daha yüksek puan veriyor.
Diğer iki motorda puanlar eşit olduğu için küçük numaralı başlık önce geliyor.

[Unique kataloğunda 3 MiB sınırını deneyin](story-build.md#choose-a-limit).
BM25 dizini bu sınıra sığar. TF-IDF aynı başlıklar için neden 395.272 bayt daha gerektiriyor?

[Dizini kaydedip aramayı tekrarlayın](story-search.md#save-the-index-for-later).
`text query` katalog yerine dizini okur. `runs/reopened.csv` ile
`runs/harbor.csv` dosyalarını karşılaştırın. Dört sonuç da puanlar ve
eşit puanlı başlıkların sırası dâhil aynı olmalıdır.

```sh
{{#include ../design/start.txt:savedstory}}
{{#include ../design/start.txt:harbor}}
```

[37. dersin](story-search.md#try-three-queries) 5. adımında `Ferry` yerine
`Harbor lighthouse` yazın. 0 ve 2 numaralı satırlardaki haberleri zaten okudunuz.
Bu satırları aramanın dışında bırakırsanız sizce hangi iki başlık ilk iki sırada yer alır?

Şimdi [yalnızca 1, 3 ve 4 numaralı satırlarda arama yapın](story-search.md#search-only-available-titles).
`runs/available.csv` dosyasında hangi başlık ikinci sırada?

```sh
{{#include ../design/start.txt:within}}
```

## 13. Çan kaç saniye çalar?

Hayalî bir çan sırasıyla 6, 6, 2 ve 10 saniye çalıyor. Girdi hep aynı.
Dört örnek için tek bir süre tahmin etseniz kaç saniye seçerdiniz?

```sh
{{#include ../design/start.txt:bells}}
```

İki `seconds.csv` dosyasını karşılaştırın. Ağırlık kullanmadan **6 saniye**
elde ettik. `training.weight_column: share` ayarıyla dört satır da aynı
partide. İlk iki satırın ağırlığı sıfır. 10 saniyelik örneğin ağırlığı
2 saniyelik örneğinkinin üç katı. En uygun süre **(2 + 3 × 10) / 4 = 8 saniye**.

**RMSE ↓** neden 3 saniyeden yaklaşık 3,61 saniyeye çıktı? Doğrulamada
3 ve 9 saniyelik örneklerin ağırlığı eşit. [Ağırlıkları değiştirin](row-weights.md#change-one-weight).
`skip.yaml` ilk iki satırı ayrı bir partiye koyar. İlk partinin
atlanmasını ve yalnızca bir güncelleme yapılmasını bekleyin.

[35. derste](weighted-evaluation.md#count-the-listeners) iki tahmin de
sabit kalır. Her kayda bir oy verirseniz 8 saniyelik tahmin için
**RMSE ↓** değeri 3,606 saniye olur. 3 saniyelik kaydı bir kişi,
9 saniyelik kaydı üç kişi dinledi. Her dinleyiciye bir oy verirseniz
RMSE 2,646 saniyeye düşer. `--prediction short` seçeneğini deneyin.
6 saniyelik tahmin için RMSE neden her iki durumda da 3 saniye?

```sh
{{#include ../design/start.txt:listeners}}
```

[36. derste](cross-validation.md#nine-trips-two-stops) tabelada otobüsün
hep 4 dakika sonra geleceği yazıyor. Market durağında sekiz seferin
her birinde 1 dakika, Hill durağındaki tek seferde ise 7 dakika
yanılıyoruz. Dokuz seferin tamamı için **RMSE ↓** 2,517 dakika, iki
durağın RMSE değerlerinin ortalaması ise 4 dakika. Karekök almadan
önce duraklara eşit ağırlık verirsek sonuç 5 dakika oluyor.
`--equal-groups stop` her duraktaki sefer sayısını otomatik olarak hesaplar.
Etkileşimli alıştırmada Hill’deki hatayı 1 dakikaya indirin.
Üç sonuç da eşit mi?

```sh
{{#include ../design/start.txt:stops}}
```

`cargo xtask sections --archive --by-section` komutunu çalıştırıp [iki haber bölümünü karşılaştırın](sections.md#follow-one-section).
Eğitim verilerinde beşinci tıklamada **29.826** ziyaretçi `frontpage`,
**401** ziyaretçi ise `bbs` bölümündeydi. Her bölüme eşit toplam ağırlık
verince altıncı tıklama için **logaritmik kayıp ↓** her iki grupta da azalıyor mu?

[Aralıklar ve sınıflar](calibration.md) · [Diğer örnekler](recipes.md) · [Yapılandırma](config.md) · [Diller](languages.md)
