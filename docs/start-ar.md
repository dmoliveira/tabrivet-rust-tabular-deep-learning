<div lang="ar" dir="rtl">

# البدء مع TabRivet

ستتعلم تصنيف الأزهار ثم اقتراح كتب لكل قارئ. ثبّت Git وRust بالإصدار 1.90 أو أحدث وCargo. يعمل التدريب على المعالج المركزي بلغة Rust، وبيانات الأمثلة مرفقة بالمشروع.

## ١. تحقّق من البيانات

```sh
{{#include ../design/start.txt:check}}
```

تأكّد من وجود ٩٠ صفًا للتدريب و٣٠ صفًا للتحقق. يستخدم النموذج أربعة قياسات للتمييز بين ثلاثة أنواع من الأزهار. اترك صفوف الاختبار الثلاثين للتقييم النهائي.

للبيانات الكبيرة، [استخدم قرصًا خارجيًا](config.md#use-an-external-drive).
اضبط `TABRIVET_DATA_ROOT` على المسار المطلق لمجلد موجود على القرص.
تحقّق من المسار بالأمر `cargo xtask data-root`، واكتب `"@data/bike/train.csv"` في ملف YAML.

## ٢. أوقف التدريب مؤقتًا ثم استأنفه

```sh
{{#include ../design/start.txt:train}}
```

يتوقف الأمر الأول بعد سبعة تحديثات. يستعيد الأمر `resume` الأوزان وترتيب الصفوف ويواصل التدريب من حيث توقّف. لا تعدّل ملفات CSV أثناء التوقف. اختر مجلدًا جديدًا لكل تجربة.

## ٣. قيّم النموذج واحفظ التنبؤات

```sh
{{#include ../design/start.txt:score}}
```

يحفظ الملف `best.safetensors` النموذج الذي حقّق أقل قيمة لـ `log_loss` على بيانات التحقق. تزداد الخسارة كلما زادت ثقة النموذج بإجابة خاطئة. أمّا `accuracy` فهي نسبة الإجابات الصحيحة، وكلما ارتفعت كان ذلك أفضل.

افتح `runs/flowers/predictions.csv` لترى الفئة المتوقعة والاحتمالات الثلاثة لكل صف بترتيب الإدخال نفسه.

في `confusion_matrix` تمثّل الصفوف الأنواع الفعلية، وتمثّل الأعمدة الأنواع المتوقعة. تبيّن الأعداد خارج القطر الرئيسي عدد أخطاء التصنيف.

يعرض `top2.csv` النوعين الأكثر احتمالًا لكل زهرة. ابحث عن `k = 2` في `top_k_accuracy` لمعرفة نسبة الحالات التي كان فيها النوع الصحيح أحد الخيارين. [جرّب التعرّف على ٢٦ حرفًا لاتينيًا](classification.md#shortlist-three-letters).

[جرّب ثلاثة توقّعات لرقم مكتوب بخط اليد](ensemble-review.md#shortlist-three-digits).
للصورة ٤١٤ من بيانات التحقق، زِد عدد الخيارات في القائمة من اثنين إلى ثلاثة.
أيّ رقم يظهر؟ هل تغيّر احتمال أيّ من الخيارين الأوّلين؟

[اقترح ثلاثة أقسام إخبارية](class-session.md#follow-one-reader).
للزائر رقم ١٣ في بيانات التحقق، قارن نتائج <span dir="ltr">**Seed 42**</span> و<span dir="ltr">**Seed 7**</span> و<span dir="ltr">**Seed 123**</span> بنتيجة <span dir="ltr">**Mean**</span>.
أيّ قسم لا يظهر إلا عند حساب متوسط الاحتمالات الثلاثة لكل قسم؟
هل اختاره القارئ؟

[قِس الوقت اللازم لاقتراح الأقسام الثلاثة نفسها](class-speed.md#time-the-same-list).
مع <span dir="ltr">**MSNBC · Mean**</span>، اختر <span dir="ltr">**Dense · 512**</span> ثم اقسم قيمة <span dir="ltr">**Rows/s**</span> على قيمة <span dir="ltr">**Calls/s**</span>.
لماذا يقلّ الناتج عن ٥١٢؟

[شارك قائمة واحدة بين عدة قرّاء](row-groups.md#compare-the-batches).
مع <span dir="ltr">**MSNBC**</span> و<span dir="ltr">**CSR**</span>، قارن قيمة <span dir="ltr">**Retained bytes**</span> بين <span dir="ltr">**Whole file**</span> و<span dir="ltr">**32**</span>.
لماذا قد يستهلك <span dir="ltr">**Grouped**</span> ذاكرة أكبر مع الدفعات الصغيرة؟

### ثلاثة تنبؤات من تدريب واحد

```sh
{{#include ../design/start.txt:shared}}
```

في المجلد `runs/petals`، قارن قيمة `probability_2` لأول زهرة في بيانات التحقق.
يعرض `first.csv` تقدير العضو ٠ لاحتمال أن تكون الزهرة من نوع virginica،
ويعرض `mean.csv` [متوسط تقديرات الأعضاء الثلاثة](ensemble.md#train-three-members-together).

افتح <bdi dir="ltr">`widths.svg`</bdi>. [حدّد الخطأين](groups.md#two-missed-flowers)
عند عرضَي البتلة ١٫٥ و١٫٦ سم. كم زهرة في كل مجموعة؟

شغّل <bdi dir="ltr">`cargo notebooks petals`</bdi>. في [الدرس ٣٨](shared-ensemble.md#try-two-flowers)،
غيّر قيمة <bdi dir="ltr">`row`</bdi> من `1` إلى `13`. أخطأ الأعضاء الثلاثة في تحديد نوع الزهرة.
هل يعطيك متوسط الاحتمالات النوع الصحيح؟
[قارن أحجام النماذج](shared-ensemble.md#compare-file-size-and-ram) لبيانات <bdi dir="ltr">Digits</bdi>:
<bdi dir="ltr">٣٩٨٬٨٨٠ → ١٤٢٬٦٨٠</bdi> بايت. هل ارتفعت الخسارة اللوغاريتمية ↓ على بيانات الاختبار أم انخفضت؟

في بيانات تقييم السيارات، [قارن شبكة واحدة بثلاث شبكات تتشارك الأوزان](tuning.md#compare-one-network-with-three-shared-members).
اختر <bdi dir="ltr">**42 + 7**</bdi> ثم <bdi dir="ltr">**All three**</bdi>.
أيّ النموذجين يحقّق متوسط خسارة لوغاريتمية أقلّ ↓ على بيانات التحقق في كل مرة؟
كيف غيّرت البذرة <bdi dir="ltr">**123**</bdi> النتيجة؟

### ضبط احتمالات التصنيف

استخدم `calibration.csv` [لمعايرة احتمالات](classification.md#adjust-the-probabilities) نموذج التعرّف على الحروف.
يتغيّر مستوى الثقة ويبقى ترتيب الفئات كما هو. قارن الخسارة اللوغاريتمية
(**log loss ↓**) قبل المعايرة وبعدها على ملف `test.csv` المخصّص للاختبار فقط. كلما انخفضت الخسارة كان ذلك أفضل.

```sh
{{#include ../design/start.txt:probabilities}}
```

افتح `runs/probabilities/before.svg` و`after.svg`، وقارن في كل نطاق بين متوسط الثقة (الدائرة) والدقة (المعين). [تعرّف على مخطط الموثوقية](classification.md#plot-reliability).

[قارن بين رقمين مكتوبين بخط اليد](shared-temperature.md#try-the-same-guess-twice).
اختر البذرة **٤٢** ثم **Fitted**. يتوقّع النموذج أن الرقم هو **٩** في
الصفّين ٦ و١٠. في أيّهما كُتب الرقم **٥**؟ لماذا تزداد الخسارة
اللوغاريتمية لهذا الصفّ كلما زادت ثقة النموذج بتوقّعه؟
شغّل <span dir="ltr">`cargo notebooks prism`</span> وافتح <span dir="ltr">`digit.svg`</span>. في [الصفّ ٦٧٩](shared-temperature.md#can-the-first-two-guesses-both-gain-probability)
يزداد احتمال كلّ من ٤ و٥. أيّ رقم انخفض احتماله أكثر من غيره؟

[قارن بين حجمين للدفعة](shared-scratch.md#try-two-batch-sizes).
في **Spambase**، اختر **Heap requests** وبدّل من
<span dir="ltr">Dense · 1</span> إلى <span dir="ltr">Dense · 32</span>.
لماذا يكفي **Reuse** أن يطلب تخصيص الذاكرة ٤٣٩ مرة لمعالجة ٤٢٥ رسالة؟

[قِس الوقت اللازم لمعالجة الرسائل نفسها](shared-speed.md#compare-one-call-with-a-batch).
أبقِ على <span dir="ltr">Scaled · full</span> و<span dir="ltr">Dense · 32</span>.
قارن بين <span dir="ltr">Rows/s</span> و<span dir="ltr">Calls/s</span>.
لماذا يقل متوسط عدد الصفوف في كل استدعاء عن ٣٢ صفًا؟
كم رسالة في الاستدعاء الأخير؟

[جرّب عرضًا ثابتًا](residual-speed.md#compare-the-two-builds).
في <span dir="ltr">**Spambase**</span>، اختر <span dir="ltr">**Scaled · top 1**</span> و<span dir="ltr">**Rows · 32**</span>.
قارن بين <span dir="ltr">**Warm call**</span> و<span dir="ltr">**p99**</span>.
هل فاز <span dir="ltr">**Fixed**</span> في الجولات الست كلها وفق كلا المقياسين؟

[تتبّع مفتاح المشتري والمنتج](shared-categories.md#compare-the-input-buffers).
أبقِ على <span dir="ltr">**Mean**</span> و<span dir="ltr">**Direct · 1**</span>،
وخفّض عدد خانات التجزئة من **256** إلى **128**.
لماذا يكفي الآن تخصيص الذاكرة مرة واحدة لكل استدعاء في <span dir="ltr">**Dense scratch**</span>؟

## ٤. استخدم YAML لاقتراح الكتب

```yaml
{{#include ../examples/shelf/recommend.yaml}}
```

يحدّد `target` درجة الملاءمة، ويمثّل `group` معرّف الزيارة، ويسرد `categorical` أعمدة الفئات. رتّب الصفوف حسب معرّف الزيارة وأبقِ كل صفوف الزيارة الواحدة في مجموعة بيانات واحدة.

```sh
{{#include ../design/start.txt:books}}
```

ستجد في `runs/books/books.csv` كتابين مقترحين لكل قارئ. يحفظ `vectors.csv` متجهًا من ١٦ قيمة لكل خيار. للتنبؤ بقيمة عددية، جرّب `examples/mpg/regression.yaml`.

```sh
{{#include ../design/start.txt:bookmarks}}
```

في [الدرس ٣٤](rank-map.md#move-the-second-bookmark)، تبدأ كلتا القائمتين بكتاب يحبّه القارئ. إذا نقلت الكتاب الآخر الذي يحبّه من المرتبة الخامسة إلى الثانية، ترتفع قيمة <bdi dir="ltr">**MAP@5 ↑**</bdi> من **٠٫٧٠ إلى ١٫٠٠**، وتبقى قيمة <bdi dir="ltr">MRR@5</bdi> عند ١. في الخطوة الثانية، جرّب <bdi dir="ltr">`second = 3`</bdi>. كيف تتغيّر قيمة <bdi dir="ltr">MAP@3</bdi>؟

في مثال `cargo notebooks regression` يقيس **RMSE ↓** خطأ التنبؤ بالأميال لكل غالون، ويعطي الأخطاء الكبيرة وزنًا أكبر. كلما انخفضت قيمته كان ذلك أفضل. [اطّلع على النتائج والرسوم البيانية](evaluation.md).

قارن بين TabRivet وXGBoost وscikit-learn في [Bench Atlas](bench-atlas.md).
اختر **Bike Sharing** ثم **Warm p95**. كم يستغرق طلب واحد يضم 64 صفًا؟
راجع أيضًا مقدار الخطأ وأقصى استهلاك للذاكرة.

في [IEEE-CIS](bench-atlas.md#how-many-frauds-can-reviewers-catch)، قارن بين
**Frauds found** و**ROC-AUC**. هل يساعد سجل المعاملات في كشف المزيد من
حالات الاحتيال إذا كنت تستطيع مراجعة ١٪ فقط من المعاملات؟

في [Olist](bench-atlas.md#which-orders-will-arrive-late)، أيّ نموذج يحقق
أعلى قيمة لمقياس **Average precision**؟ وهل يكتشف أيضًا أكبر عدد من
الطلبات المتأخرة عند مراجعة ٩٦ طلبًا؟
كم طلبًا متأخرًا إضافيًا أمكن رصده بعد
[أربعة أسابيع](bench-atlas.md#what-if-we-wait-four-weeks)؟
[أيّ النتائج غيّرت النموذج الفائز](bench-atlas.md#which-labels-changed-the-winner) عند استخدام Route؟
عند [ترميز الأعداد بمقاطع خطية](bench-atlas.md#do-ramps-help-on-olist)، أيّ نموذج اكتشف 16 طلبًا متأخرًا؟

في [Concrete](bench-atlas.md#what-if-you-train-again)، اختر **Seed 123**.
أيّ إصدار من XGBoost يحقق قيمة RMSE أقل؟ قارنه مع **Ramps 32**.
عند تقييم [خلطات جديدة](bench-atlas.md#do-ramps-still-help-with-extra-features)،
هل يحقق النموذج الأقل خطأً في التحقق أقل خطأ في الاختبار أيضًا؟

```sh
{{#include ../design/start.txt:analyze}}
```

افتح [خريطة الارتباطات](analysis.md) في `runs/cars.svg`. كانت السيارات الأثقل تقطع عادةً مسافة أقصر لكل غالون من الوقود (**معامل الارتباط −٠٫٨٩**). تفتقر سيارتان إلى بيانات قدرة المحرك، لذا تشمل الخلايا الخاصة بالقدرة ٢٧٨ سيارة فقط.

افتح `runs/calendar.svg` لعرض [بيانات تأجير الدراجات](analysis.md#plot-category-shift). تقع ٩٢ يومًا من أصل ٥٤٧ يومًا للتدريب بين يوليو وسبتمبر، وتقع أيام التحقق الـ٩٢ كلها في هذه الفترة. تقيس نسبة **٨٣٫١٨٪** التغيّر في توزيع الأيام على الأشهر، لا خطأ التنبؤ.

عند خلط وزن السيارة وقدرة محركها معًا للسيارة نفسها، زاد RMSE بمقدار ٥٫٣٠ ميلًا لكل غالون في المتوسط، عبر ١٠ عمليات خلط، لسيارات التحقق الـ٥٨. انخفاض RMSE أفضل. يقيس ذلك اعتماد النموذج على هذه السمات، لا السببية. [خلط المدخلات المرتبطة معًا](embeddings.md#shuffle-related-inputs-together).

```sh
{{#include ../design/start.txt:shuffle}}
```

في [التحقق من Microsoft Web](msweb.md#when-a-shuffle-helps)، رفع خلط النص NDCG@10 ↑ بمقدار ٠٫٠٠٠٤٥ في المتوسط، لذا فإن الزيادة المبلّغ عنها في خسارة الترتيب سالبة.

كتجربة تالية، شغّل `cargo playbook --peer-votes` ليقسّم كل زائر مرجعي صوتًا واحدًا بين المجالات الأخرى التي شاهدها. وباستبدال متوسط الثقة بهذه الطريقة، ارتفع NDCG@10 ↑ في [التحقق من Microsoft Web](msweb.md#when-a-shuffle-helps) من ٠٫٥٤٩١٤ إلى ٠٫٥٦٥٧٦ (seed 42). [وصفة تصويت الأقران](peer-votes.md).

جرّب قاعدة التصويت وحدها عبر `cargo xtask peer-links --archive`. عند الاحتفاظ [بعشرة روابط لكل قسم](peer-votes.md#how-many-links-do-you-need)، انخفضت مساحة تخزين الرسم البياني إلى ١٥٪ من حجمها الأصلي، واستعدنا ٢٦٢٢ زيارة مخفية بدلًا من ٢٦٢٥.

شغّل <span dir="ltr">`cargo xtask sparse-inputs --archive`</span> و[قارن صيغتَي الإدخال على وحدة المعالجة المركزية](sparse-inputs.md#follow-one-visitor) للزوّار أنفسهم في مجموعة التحقّق من بيانات MSNBC: الصيغة الكثيفة والصيغة المتناثرة المضغوطة حسب الصفوف (CSR).
بحجم دفعة ٨٬١٩٢ وخيط تنفيذ واحد، انخفض وسيط ذروة استهلاك ذاكرة RAM ↓ للعملية بأكملها من <span dir="ltr">١٠٫٣٣ MiB</span> إلى <span dir="ltr">٧٫٢٤ MiB</span>. لم تتغيّر التنبؤات.

شغّل <span dir="ltr">`cargo xtask embedding-reuse --archive`</span> و[أعد استخدام متجهات التضمين الأصلية قبل التطبيع](embedding-reuse.md#keep-the-original-vector) بدلًا من تمرير البيانات عبر الطبقات المخفية مرتين.
مع إعدادات CSR السابقة وللزوّار الـ٣٧٬٠٥٣ أنفسهم، انخفض وسيط الوقت الإجمالي للتضمين والتنبؤ ↓ من ٢١٫٩١ إلى ١٤٫٤٠ مللي ثانية. لم تتغيّر التنبؤات.

شغّل `cargo notebooks shuffle`. يبدأ الملف في يناير. هل يمكن أن يظهر يوم من يوليو
ضمن أول ٣٢ يومًا نختارها عشوائيًا؟ [جرّب خلط دفعة واحدة أو ٤ أو ١٨ دفعة](packing.md#which-days-can-meet).
فقط عند خلط ١٨ دفعة نصل إلى يوليو، وعندها أيضًا نحصل على أقل متوسط لانحراف بواسون ↓ على بيانات التحقق.

في [تجربة <span dir="ltr">MSNBC</span>](suffix.md#follow-five-clicks)، اختر الزائر ٩١ واضبط العمق على ٥.
ينتهي المسار بقسم <span dir="ltr">`misc`</span>. وفي المثال الوحيد المطابق للمسار كاملًا في بيانات التدريب، كانت النقرة التالية على <span dir="ltr">`misc`</span> أيضًا.
ارفع قوة الترجيح من ١ إلى ١٠٠. يتغيّر التنبؤ الأرجح من <span dir="ltr">`misc` (٨٣٫٩٢٪)</span> إلى <span dir="ltr">`local` (٥٨٫٧٤٪)</span>، وهو القسم الذي اختاره الزائر فعلًا في بيانات التحقّق.
قد يكون [لتكرار المسارات الأقصر](clicks.md#fit-and-reuse-history-counts) وزن أكبر من مثال واحد. أفاد ذلك هنا، لكن ليس دائمًا.

شغّل `cargo notebooks similar` و[تتبّع حرفًا في الدرس ١٩](letter-neighbors.md#follow-a-letter).
يمثّل الصف ٩ من بيانات التحقق الحرف D. أقرب صف في بيانات التدريب يمثّل الحرف H عند المقارنة بالمدخلات المعيارية، والحرف D عند المقارنة بمتجهات التضمين التي تعلّمها النموذج.
جرّب الصف ١٢: هذه المرة تجد الحرف الصحيح باستخدام المدخلات.

شغّل <span dir="ltr">`cargo notebooks digits`</span> و[تتبّع رقمًا في الدرس ٢٠](digit-votes.md#follow-a-digit). دع ثلاثة أمثلة من التدريب تصوّت. في صف التحقق ٢٠٥، يحوّل مزج الأصوات الرقم ٨ الخاطئ إلى ١ الصحيح؛ وفي الصف ٣٣٧، يحوّل ٢ الصحيح إلى ١ الخاطئ. قارن الصفين، ثم قارن بين ٤٨ و٧٦٩ عملية بحث: هل تتغيّر الخسارة اللوغاريتمية ↓ (الأقل أفضل)، رغم أن كليهما يعطي ٧٦٠ إجابة صحيحة؟

شغّل <span dir="ltr">`cargo xtask compact-index --archive`</span> و[شاهد كيف يتبادل حرفان موقعيهما](compact-index.md#when-two-letters-swap). في الصف ١١٦٩ من بيانات التحقق لمجموعة <span dir="ltr">Letters</span>، يغيّر التقريب عند استخدام <span dir="ltr">`--index-precision int8`</span> الصوت الثالث، فتتغيّر الإجابة من <span dir="ltr">E</span> الصحيحة إلى <span dir="ltr">S</span> الخاطئة.

شغّل `cargo notebooks links` و[غيّر عدد الروابط لكل منتج في الدرس ١٥](graph-sweep.md).
مع ١٢٨ منتجًا وصوت واحد لكل مشترٍ، بلغ <span dir="ltr">recall@50 ↑</span> أعلى قيمة في بيانات التحقق (٧٠٫٨٤٪) عند ٥٠ رابطًا لكل منتج.
أمّا <span dir="ltr">NDCG@10 ↑</span> قبل إعادة الترتيب فبلغ أعلى قيمة (٠٫٣١٨٠) عند ٥ روابط. في كلا المقياسين، القيمة الأعلى أفضل.

شغّل <span dir="ltr">`cargo notebooks trolley`</span>. عند البحث في المنتجات الـ١٢٨ المرفقة ثم تصفية أول خمس نتائج، لا يبقى أي اقتراح للمشتري رقم ٠. أمّا إذا حصرت البحث في المنتجات الـ١٠٢ المستوفية للشروط، فتحصل على خمسة اقتراحات. أيّ منتج ينتقل من المرتبة الخامسة إلى الرابعة عند استخدام <span dir="ltr">Int8</span>؟ [جرّب الدرس ٣٩](dense-filter.md#try-the-search-in-rust).
في الخطوة ٧، نحفظ القيم غير الصفرية فقط مع أرقام أعمدتها فنحصل على الدرجات نفسها. [هل نوفّر مساحة في الذاكرة دائمًا بهذه الطريقة؟](csr-cosine.md#when-does-csr-save-space)

شغّل `cargo xtask repeats --archive` و[قارن عدد التنبؤات الصحيحة بالشراء لأول مرة](repeats.md).
من بين ٢٨٧٧ منتجًا، ومع إضافة نقطة واحدة لإعادة الشراء، أصابت التوصيات العشر الأولى في ٢٨ حالة شراء لأول مرة.
وعند تخصيص موضع من كل ثلاثة لمنتج لم يسبق للعميل شراؤه، ارتفع العدد إلى ٢٩٧.
شغّل `cargo notebooks repeats` و[جرّب القاعدة نفسها مع RankNet](repeats.md#let-ranknet-fill-the-shelf) على ١٢٨ منتجًا.
ارتفع عدد التنبؤات الصحيحة بالشراء لأول مرة في التوصيات العشر الأولى من ٣٦٦ إلى ٤٦٣.

شغّل <span dir="ltr">`cargo run --example history`</span> و[تتبّع مشتريات العميل ٠](retail.md#follow-one-shopper-across-windows).
في الثلاثين يومًا السابقة للأول من أغسطس، اشترى ١٠ منتجات من أصل ٢١ منتجًا في سجلّه.
كم منتجًا يُحتسب إذا أضفت <span dir="ltr">`-- --within-days 8`</span>؟

[اطلب ثلاثة صفوف من سجلّ المشتريات](retail.md#look-up-one-shopper) قبل الأول من أكتوبر.
لماذا تتكرّر مشتريات العميل ٠ مرتين وبينهما السطر <span dir="ltr">`1,3976,,`</span>؟

```sh
{{#include ../design/start.txt:counts}}
```

أضف <span dir="ltr">`--products 128`</span> [لقراءة سجلّ المشتريات فقط](retail.md#work-from-events-alone).
هل تحصل على ملف <span dir="ltr">CSV</span> نفسه من دون أسماء المنتجات؟
أضف الآن <span dir="ltr">`--max-events 79149`</span>. [أيّ سجلّ يتجاوز الحدّ؟](purchase-csv.md#try-eight-receipts)

في [مثال الإيصالات الثمانية](purchase-csv.md#export-every-earlier-buyer)، جرّب <span dir="ltr">`--all-shoppers`</span>.
لماذا يتغيّر رقم الصفّ الخاص بالعميل ٨ بين اليوم الثاني واليوم الخامس؟

[أنشئ قائمة توصيات لكل طلب](live-profiles.md#move-the-date).
غيّر <span dir="ltr">`--before 304`</span> إلى <span dir="ltr">`--before 365`</span>.
لماذا يتصدّر المنتج ١١٦ الآن قائمة العميل ٣٩٧٦؟ جرّب اليوم ٣٧٢.
ما الفرق بين <span dir="ltr">`no_candidates`</span> و<span dir="ltr">`no_profile`</span>؟

```sh
{{#include ../design/start.txt:live}}
```

[تتبّع كلمات ملف العميل ٩](inverted-cosine.md#follow-one-word).
من بين المنتجات المؤهلة للتوصية، هناك ٣٦ منتجًا فقط تشترك أسماؤها مع الملف في كلمة واحدة على الأقل.
لماذا تحتلّ ممسحة الباب (المعرّف ٠) المرتبة ٣٧ رغم أنّ درجتها صفر؟
جرّب <span dir="ltr">`--explain 22`</span>.

```sh
{{#include ../design/start.txt:postings}}
```

[احتفظ بالنتائج ذات الدرجات الموجبة فقط](live-profiles.md#stop-at-the-last-positive-score).
لماذا يظهر للعميل ٥٩٨ <span dir="ltr">`no_positive`</span> بدلًا من <span dir="ltr">`no_profile`</span>؟

[قلّل عرض الكتلة](inverted-cosine.md#reuse-32-product-sums) من ٣٢ إلى ١.
لماذا تبقى ممسحة الباب في المرتبة ٣٧ رغم أن عدد مرات الرجوع إلى القوائم
ارتفع من ١٠٤ إلى ٣٬١٢٠؟

شغّل <span dir="ltr">`cargo notebooks buckets`</span> و[قارن بين منتجين](hash-buckets.md#follow-two-products) في الدرس ٣١.
عند استخدام ٢٥٦ مجموعة، يقع مفتاحا العميل ٢٠٣ في المجموعة ١٥٩.
اختر <span dir="ltr">**Hash 1,024**</span>. أيّ المنتجين يُرجَّح أن يشتريه العميل مرة أخرى؟
هل تعطي أشجار القرار في <span dir="ltr">XGBoost</span> الإجابة نفسها؟

شغّل <span dir="ltr">`cargo xtask decay --archive`</span> و[أعطِ المشتريات الحديثة وزنًا أكبر](decay.md#compare-the-same-buyers).
في اختبار أكتوبر ونوفمبر على ٢٬٨٧٧ منتجًا، نجحت التوصيات العشر الأولى في توقّع شراء منتج لأول مرة لدى ٣٨ مشتريًا لم تكن تصيب في توقّع أيّ شراء من هذا النوع لديهم.
اختر <span dir="ltr">**Over 30 days ago**</span>: كان قد مرّ أكثر من ٣٠ يومًا على آخر عملية شراء لدى ٣٦ منهم. فلماذا انخفض <span dir="ltr">NDCG@10 ↑</span>؟

جرّب [ثمانية منتجات متوفرة](features.md#recommend-only-available-products).
أول اقتراح للعميل ٠ هو حقيبة غداء. احذف <span dir="ltr">`4`</span> من قائمة
<span dir="ltr">`--within`</span> وشغّل المثال مجددًا. أي منتج دخل ضمن أول ثلاثة اقتراحات؟

[قارن بين تشابه جيب التمام و<span dir="ltr">BM25</span>](buyer-bm25.md#who-gets-a-match).
أبقِ على ٢٬٨٧٧ منتجًا واختر <span dir="ltr">**All**</span> و<span dir="ltr">**First-time**</span> ثم <span dir="ltr">**Top 20**</span>.
توقّعت كل طريقة بشكل صحيح شراء منتج لأول مرة لدى ٦١٧ مشتريًا. كم مشتريًا أصابت الطريقتان في توقّع مشترياته؟

شغّل <span dir="ltr">`cargo notebooks snap`</span>. في [مثال العميل ٢٧٣٨](buyer-bm25.md#follow-shopper-2738)،
انتقل من <span dir="ltr">**Top 4**</span> إلى <span dir="ltr">**Top 5**</span>. أيّ طريقة تقترح أوراق اللعب؟

جرّب [مثال العملاء الثلاثة والطبق الغائب عن القائمة](sparse-reports.md#try-three-shoppers).
لماذا تتضاعف نسبة الاسترجاع ↑ من **١٦٫٧٪** إلى **٣٣٫٣٪** عند إضافة الاقتراح الثالث
رغم أن درجته <span dir="ltr">**−1**</span>؟

```sh
{{#include ../design/start.txt:sparse_reports}}
```

[قارن زمن إعداد التقرير](sparse-reports.md#how-long-does-a-report-take).
أبقِ عدد المنتجات عند ٢٬٨٧٧ واختر **Full**، ثم بدّل من **Discovery** إلى **Ranking**.
مَن هم العملاء الذين يمكن لـ CSR تخطّي قراءة درجاتهم البالغ عددها ٣٠٠٬٠٣٩؟

شغّل <span dir="ltr">`cargo xtask hybrid-age --archive`</span> و[عدّل البحث النصي فقط](hybrid-age.md#change-one-search).
مع ٢٬٨٧٧ منتجًا، اختر <span dir="ltr">**Text**</span> و<span dir="ltr">**Recall@50** ↑</span>.
عند إعطاء المشتريات الحديثة وزنًا أكبر في البحث النصي وحده، ارتفعت نسبة الاسترجاع من ٣٠٫٣٥٪ إلى ٣١٫٢٣٪.
هل ترتفع أيضًا عند الانتقال إلى ١٢٨ منتجًا؟

شغّل `cargo notebooks diversity` وتتبّع الساعة الحمراء في [الدرس ١٨](diversity.md#move-the-red-clock).
عند ضبط عقوبة تشابه النصوص على ٨، تنتقل الساعة من المرتبة الثانية إلى الخامسة لدى أحد المتسوّقين.
ينخفض متوسط تداخل النصوص ↓ على جميع رفوف التحقّق من ٠٫١١٩٥ إلى ٠٫١٠١٢.
هذا يعني أن منتجات الرف الواحد أقل تشابهًا، لكن دقة الترتيب تتراجع قليلًا، إذ ينخفض <span dir="ltr">NDCG@10 ↑</span> على بيانات التحقّق من ٠٫٥١٣١ إلى ٠٫٥٠٧١.

## ٥. تحقّق من نطاق التنبؤ

يقدّر النموذج عدد الحلقات على صدفة أذن البحر. استخدم `calibration.csv` لتحديد عرض النطاق، وخصّص `test.csv` لقياس التغطية. استبعد الملفين من التدريب واختيار النموذج.

```sh
{{#include ../design/start.txt:intervals}}
```

في `runs/rings/regions.csv` يحدّد `lower` الحد الأدنى و`upper` الحد الأعلى. تبيّن `coverage` نسبة القيم الفعلية التي تقع داخل النطاق. الهدف هو تغطية ٩٠٪ من الحالات في المتوسط، ولا يضمن ذلك نتيجة كل حالة على حدة.

لضبط عرض نطاق التنبؤ حسب خصائص كل صدفة، استخدم `--upper-model`
للجمع بين [نموذجين لتقدير المئينات](calibration.md#vary-the-width-by-row).

شغّل `cargo notebooks robust` لتجربة [اختبار المتانة في الدرس ١٧](robust.md).
في هذا الاختبار المصطنع، نضرب عدد الحلقات في عشرة في كل صفّ عشرين من بيانات التدريب، أي في الصفوف ٢٠ و٤٠ و٦٠ وهكذا (١٢٢ قيمة مستهدفة).
قارن متوسط <span dir="ltr">RMSE ↓</span> للتحقق عبر ثلاث بذور على الصدفات الـ٤٥٣ نفسها دون تغيير: أعطى التدريب بـMSE ‏٤٫٣٢ حلقة، وبـHuber مع <span dir="ltr">δ=0.25</span> ‏٢٫٠٩ حلقة؛ وكلما انخفضت القيمة كان أفضل.
أما بالقيم الأصلية فقد تفوق MSE.

مع التسميات المعدّلة نفسها و<span dir="ltr">Huber δ=٠٫٢٥</span>، خفّض [التحجيم المتين](scaling.md) متوسط <span dir="ltr">RMSE</span> للتحقق من ٢٫٠٨٦ إلى ٢٫٠١٧ حلقة. تحقّق باستخدام <span dir="ltr">`cargo xtask robust --scaling --archive`</span>.

بدلًا من تثبيت δ، أضف الآن <span dir="ltr">`huber_cutoff: 1.0`</span> ضمن `training` [لتثبيت عتبة هوبر عند حلقة واحدة](scaling.md#hold-the-cutoff-at-one-ring). مع أعداد الحلقات المعدّلة نفسها، انخفض متوسط <span dir="ltr">RMSE</span> للتحقق (كلما انخفض كان أفضل) من ٢٫٠٥٨ حلقة مع التحجيم القياسي إلى ٢٫٠١٧ حلقة مع التحجيم المتين. تفوّق التحجيم المتين مع كلٍّ من البذور الثلاث.

شغّل `cargo notebooks classification` لعرض أخطاء التصنيف لكل نوع من الزهور.
تتيح لك [دفاتر Rust](notebooks.md) أيضًا [مقارنة الإعدادات](tuning.md) باستخدام البذور العشوائية نفسها من دون استخدام بيانات الاختبار.

## ٦. تتبّع التنبؤات في <span dir="ltr">Rust</span> واقرأ نتائج المقارنة

<div dir="ltr">

```sh
{{#include ../design/start.txt:signals}}
```

</div>

[تتبّع قراءة استهلاك الطاقة في الدرس ٢٣](energy.md#follow-a-reading). قارن بين <span dir="ltr">`t=1011`</span> و<span dir="ltr">`t=1017`</span> في بيانات التحقّق. انخفض الاستهلاك الفعلي من <span dir="ltr">٨٧٠ Wh</span> إلى <span dir="ltr">١١٠ Wh</span>. يبدأ كلّ تنبؤ عند <span dir="ltr">`t-6`</span>. كلما قلّ خطأ التنبؤ ↓ كان ذلك أفضل.

[قارن بين فترتين في الدرس ٢٤](motion.md#follow-a-window). غيّر <span dir="ltr">`row = 173`</span> إلى <span dir="ltr">`row = 0`</span>. كان الشخص نفسه واقفًا في الفترتين، لكنّ النموذج أخطأ في الصف ١٧٣ فصنّفه جالسًا. كلما ارتفعت دقّة التصنيف ↑ كان ذلك أفضل.

هل تظهر بيانات أيّ شخص في المجموعتين؟ راجع نتيجة الأمر <span dir="ltr">`group-folds`</span>. في الطيّة ٠، نخصّص ١٬٠٧٨ فترة لثلاثة أشخاص للتحقّق. أمّا فترات التدريب البالغ عددها ٤٬٨٨٤ فكلّها تخصّ الأشخاص الـ١٤ الآخرين. [قارن بين التقسيم حسب الشخص وتوزيع الصفوف عشوائيًا](folds.md).

في [<span dir="ltr">`audit-labels`</span>](time-folds.md#which-labels-are-missing)، غيّر <span dir="ltr">`--test-start 20`</span> إلى <span dir="ltr">`--test-start 21`</span>. أيّ طلب رفع نسبة التسليم المتأخّر التي رصدناها عند التحقّق من ٠٪ إلى ٥٠٪؟

في مثال <span dir="ltr">`time-folds`</span>، نتنبّأ عند الساعة <span dir="ltr">١٥:٣٠</span> بقراءة الساعة <span dir="ltr">١٦:٣٠</span>. [قلّص كلّ فجوة إلى أربعة صفوف](time-folds.md#move-the-clock). عندئذٍ لا تصل آخر قراءة نستخدمها لاختيار النموذج إلّا عند الساعة <span dir="ltr">١٥:٤٠</span>، أي بعد موعد التنبّؤ بعشر دقائق.

أعِد كلّ فجوة إلى خمسة صفوف وشغّل <span dir="ltr">`backtest`</span>. في [تقرير الأسابيع الخمسة](time-folds.md#fit-and-score-all-five-weeks)، قارن بين <span dir="ltr">`pooled`</span> و<span dir="ltr">`equal_fold`</span>. لماذا تتغيّر قيمة <span dir="ltr">RMSE ↓</span> من ٩٠٫٠٣ إلى ٨٩٫٦٠ واط ساعة، بينما تبقى قيمة <span dir="ltr">MAE ↓</span> عند ٤٨٫٥٨ واط ساعة؟

شغّل [<span dir="ltr">`score-folds`</span>](time-folds.md#rescore-the-saved-forecasts) على ملفّ <span dir="ltr">CSV</span> الأصلي.
لماذا يبدأ التقييم من صفّ البيانات رقم ٧٬٦٣٠؟ تمثّل القراءات الـ٧٬٦٢٩ السابقة سجلّ القياسات الماضية.
تأكّد من أنّ <span dir="ltr">`rows`</span> يحصي التوقّعات الـ٥٬٠٤٠ فقط.

[اختر السجلّ رقم ٢٬٠١٧ في الملفّ المُصدَّر](score-folds.md#match-a-prediction-to-a-reading).
انتقل من <span dir="ltr">**Expanding**</span> إلى <span dir="ltr">**Rolling**</span>.
لماذا يتغيّر التوقّع بينما تظلّ القراءة الفعلية ٦٤٠ واط ساعة؟

[راجع نتائج اختبار <span dir="ltr">Online Retail</span> في أطلس المقارنات](atlas-ranking.md#online-retail). يضمّ الاختبار ٤٢٨٬٩٢٨ مرشّحًا موزّعين على ٣٬٣٥١ مجموعة، واحدة لكلّ متسوّق. لم تدخل في حساب <span dir="ltr">NDCG@10 ↑</span> سوى المجموعات التي تضمّ منتجًا اشتراه المتسوّق، وعددها ١٬٥٢١. القيمة الأعلى أفضل.

## ٧. كم رسالة يمكنك مراجعتها؟

<div dir="ltr">

```sh
{{#include ../design/start.txt:review}}
```

</div>

استخدم في الدرسين بيانات التحقّق فقط مع البذرة ٤٢. في [الدرس ٢٥](spam.md#choose-a-review-budget)، راجع ١٠٪ من رسائل <span dir="ltr">Spambase</span> البالغ عددها ٨٧٥. من بين ٨٧ رسالة مختارة، هناك ٨٦ رسالة مزعجة (الإحكام ↑). لكنّها لا تمثّل سوى ٢٥٫٨٣٪ من مجموع الرسائل المزعجة البالغ ٣٣٣ (الاسترجاع ↑). اضبط <span dir="ltr">`review_percent = 20`</span> لتجد ١٧٣ من أصل ٣٣٣.

في [الدرس ٢٦](bank.md#follow-the-calls)، بلغت دقّة التصنيف ↑ في بيانات <span dir="ltr">Bank</span> ٨٨٫٩٣٪ من دون أن يتنبّأ النموذج بـ<span dir="ltr">`yes`</span> ولو مرّة واحدة، رغم تسجيل ٩١٢ اشتراكًا في ٨٬٢٣٨ مكالمة لاحقة. غيّر <span dir="ltr">`parts = 3`</span> إلى <span dir="ltr">`parts = 2`</span> وقارن عدد الاشتراكات المتوقّعة بعدد الاشتراكات الفعلية.

[قارن قائمة واحدة بخمس قوائم](groups.md#one-queue-or-five).
عند مراجعة أعلى ١٠٪، تجد ١٠٩ مشتركين في قوائم أيام الأسبوع مقابل ١٠٧ في القائمة الموحّدة.
أيّ الطريقتين تكشف عددًا أكبر عند مراجعة ٥٠٪؟

في [مقارنة أوقات قراءة ملفات CSV](analysis.md#compare-the-same-csv-twice)،
اختر <strong dir="ltr">Bank · Grouped</strong>. هل تنتهي نسخة
<strong dir="ltr">Reuse</strong> أولًا في الجولتين الأولى والرابعة؟
شغّل <span dir="ltr">`cargo xtask csv-speed --archive`</span> لعرض أزواج القياسات الستة.

احسب الآن متوسّط الاحتمالات التي تتنبّأ بها ثلاثة نماذج دُرِّب كلّ منها على حدة على بيانات <span dir="ltr">Spambase</span>.

<div dir="ltr">

```sh
{{#include ../design/start.txt:inbox}}
```

</div>

افتح <span dir="ltr">`runs/inbox/budgets.svg`</span>. عند مراجعة أعلى ١٠٪ في [قائمة واحدة](ensemble-review.md#where-did-20-places-go)، تجد ٨٦ رسالة مزعجة من أصل ٨٧. لماذا تراجع ٦٧ رسالة فقط في المجموع إذا اخترت أعلى ١٠٪ من كلّ مجموعة من المجموعات الـ٨١؟

## ٨. ما المطاعم التي يقارن بينها <span dir="ltr">RankNet</span>؟

<div dir="ltr">

```sh
{{#include ../design/start.txt:preferences}}
```

</div>

مع البذرة ٤٢، يعتمد التحديث الأول على تقييمات الزبون <span dir="ltr">`U1010`</span>. من المطاعم الثمانية يمكن تكوين ٢٨ زوجًا. يتخطّى <span dir="ltr">RankNet</span> الأزواج الـ١١ التي تساوى فيها التقييمان، ويستخدم المقارنات الـ١٧ المتبقية في تحديث واحد.

يبدأ ترقيم صفوف البيانات من الصفر. في الزوج الأول <span dir="ltr">`[71, 74]`</span>، يتفوّق الصف ٧١ (تقييمه ١) على الصف ٧٤ (تقييمه ٠). في [الدرس ٠٥](rank-pairs.md#follow-one-update)، جرّب ضبط <span dir="ltr">`update = 72`</span> لترى مجموعة صغيرة تضمّ ثمانية زبائن فقط.

شغّل <span dir="ltr">`cargo xtask rank-weighting --archive`</span> و[جرّب الطريقتين على الأزواج نفسها](rank-weighting.md#try-the-same-pairs). إعطاء وزن أكبر لتبديل المراكز في أعلى القائمة لا يحسّن الترتيب دائمًا. في بيانات <span dir="ltr">Online Retail</span>، رجّحت نتائج التحقّق طريقة <span dir="ltr">Swap</span>، لكنّ متوسط <span dir="ltr">NDCG@10 ↑</span> على بيانات الاختبار لثلاث بذور مختلفة انخفض قليلًا من ٠٫٤٥٧٢٤ (<span dir="ltr">Uniform</span>) إلى ٠٫٤٥٦٦٦ (<span dir="ltr">Swap</span>). القيمة الأعلى أفضل.

### متى نوقف التدريب؟

<div dir="ltr">

```sh
{{#include ../design/start.txt:stopping}}
```

</div>

في ملف <span dir="ltr">`runs/diner-stopping/report.json`</span>، قارن نتيجتَي البذرة ١٢٣ في التجربتين.
يحدّد <span dir="ltr">`best_epoch`</span> الجولة التي اخترنا نموذجها، بينما يشمل <span dir="ltr">`completed_epochs`</span> جولات انتظار التحسّن أيضًا.
عند ضبط <span dir="ltr">`min_delta: 0.01`</span>، انتهى التدريب بعد ٦ جولات بدلًا من ١٦.
على بيانات التحقّق، انخفضت قيمة <span dir="ltr">**NDCG@10 ↑**</span> من ٠٫٨٨٢١ إلى ٠٫٨٥٧٣. كلما ارتفعت القيمة كان الترتيب أفضل.
[كيف كانت التوصيات للزبائن الجدد؟](stopping.md#did-shorter-training-help)

يقرأ الأمر الثاني [السجلّ المرفق](stopping.md#replay-a-saved-run) من دون إعادة التدريب.
عند ضبط <span dir="ltr">`patience: 0`</span> نحتاج إلى نتيجة الجولة ١٧.
ينتهي السجلّ عند الجولة ١٦، لذا تظهر الحالة <span dir="ltr">`insufficient_history`</span>.

### كم مرة سندرّب النموذج؟

<div dir="ltr">

```sh
{{#include ../design/start.txt:search}}
```

</div>

تعرض المعاينة الخطة من دون تدريب. تختار بذرة البحث <span dir="ltr">`2026`</span> الإعدادات **١ و٣ و٦ و٨** من بين ١٢ إعدادًا.
نستخدم بذور التدريب الثلاث نفسها لكل إعداد، لذا يعرض الحقل <span dir="ltr">`fits`</span> **١٢** عملية تدريب بدلًا من ٣٦.
[ماذا يفوتنا إذا جرّبنا أربعة إعدادات فقط؟](tuning.md#what-did-four-trials-miss)

جرّب [إكمال البحث على مرحلتين](tuning.md#finish-a-search-in-stages):

<div dir="ltr">

```sh
{{#include ../design/start.txt:recovery}}
```

</div>

يتوقف الأمر الأول مؤقتًا بعد تدريب ستة نماذج. تحقّق من ظهور
<span dir="ltr">`next_trial: 6`</span> و<span dir="ltr">`next_seed: 42`</span>.
يتحقّق الأمر الثاني من النماذج الستة، ثم يدرّب الستة المتبقية ويختار الإعداد **٦**.
ابحث عن <span dir="ltr">`recovery: "reused"`</span> في نتائج الإعدادين ١ و٣.

[قارن الوقت واستهلاك الذاكرة](tuning.md#how-much-work-does-recovery-save).
بلغ وسيط الوقت الذي وفّرناه باستئناف البحث بدلًا من البدء من جديد **٢٫٩٣ ثانية**.
لماذا استغرق تدريب النماذج الستة المحفوظة ٣٠ دورة فقط من أصل ٨٨؟

[وسّع البحث ليشمل ستة إعدادات](tuning.md#grow-a-completed-search).
تُنسخ النماذج الاثنا عشر إلى مجلد جديد. لا يلزم التدريب إلا للإعدادين ٤ و١٠.
أيّهما يتفوّق على الفائز السابق؟

<div dir="ltr">

```sh
{{#include ../design/start.txt:extend}}
```

</div>

[قارن بين الإعدادين الفائزين](tuning.md#is-it-faster-to-extend-the-search).
استغرق توسيع البحث **١٫٧٢ ثانية** مقابل **٤٫١٩ ثانية** لإعادة تدريب جميع النماذج.
فاز الإعداد ١٠ في المتوسط. أيّهما يرتّب المطاعم بدقة أكبر عند استخدام البذرة ٤٢؟

استخدم نماذج الإعداد ١٠ الثلاثة لتقييم كل مطعم، ثم [رتّب المطاعم حسب متوسط الدرجات](ensemble.md#rank-the-mean-score).

<div dir="ltr">

```sh
{{#include ../design/start.txt:rankmean}}
```

</div>

على بيانات التحقّق، بلغت قيمة <span dir="ltr">NDCG@10 ↑</span> للقائمة الموحّدة **٠٫٨٦٨٧** مقابل **٠٫٨٦٥٨** لمتوسط قيم النماذج الثلاثة. القيمة الأعلى أفضل.
أيّ مطعم يتصدّر قائمة الزبون <bdi dir="ltr">`U1004`</bdi> في <bdi dir="ltr">`runs/diner-six/top3.csv`</bdi>؟

[استخدم جلسة Rust واحدة](ensemble.md#serve-one-diner-at-a-time) للزبائن الـ٢٨ جميعًا.
قارن التوصيات الـ٨٤ بمحتوى ملف CSV. أيّ مطعمين حصلا على الدرجة نفسها للزبون <bdi dir="ltr">`U1004`</bdi>؟

<div dir="ltr">

```sh
{{#include ../design/start.txt:rankserve}}
```

</div>

[قارن أداء النماذج الثلاثة نفسها عند عرض عشر نتائج](ensemble-session.md#compare-one-request).
اختر <bdi dir="ltr">**Restaurants · Rows**</bdi>. بعد تحميل النماذج، انخفض زمن
الاستعلام من ٦٫٦٣ إلى ٥٫٧٦ ميكروثانية. اختر <bdi dir="ltr">**Peak RAM**</bdi>.
أيّ الطريقتين سجّلت ذروة أقل لاستهلاك الذاكرة في الجولات الست كلها؟
في كلا المقياسين، القيمة الأقل أفضل.

### اقترح ثلاثة مطاعم لكل زبون

درّب النموذج، ثم [رتّب قائمة كل زبون على حدة](ranking.md#serve-one-list-at-a-time).

<div dir="ltr">

```sh
cargo tabrivet train examples/restaurants/ranking.yaml --run runs/dining
cargo run --no-default-features --example rank_session -- runs/dining/best.safetensors
```

</div>

راجع أول نتيجة للزبون <bdi dir="ltr">`U1004`</bdi>. تصدّر المطعم <bdi dir="ltr">`135106`</bdi> الترتيب رغم أنه كان الثامن في قائمة الإدخال (<bdi dir="ltr">`index = 7`</bdi>). عند تساوي الدرجات، تكون الأولوية للصفّ الذي ورد أولًا في الإدخال.

استخدم <bdi dir="ltr">`venue.yaml`</bdi> [لإضافة معرّف المطعم](rank-inputs.md#try-two-restaurant-models)، ثم قارن السطر الأول والسطر الأخير في كل تشغيل. يزداد عدد قنوات الإدخال من ٣٨ إلى ١٦٩، لكن كل جلسة تحجز ٢٢٤ بايت للذاكرة المؤقتة على جهاز ماك بمعمارية ٦٤ بت.

## ٩. أيّ منتج يدخل ضمن العشرة الأوائل؟

<div dir="ltr">

```sh
{{#include ../design/start.txt:shoppers}}
```

</div>

[الدرس ٢٧](shoppers.md#follow-the-purchase): <span dir="ltr">Online Retail</span> (التحقّق، البذرة ٤٢). قارن الترتيب بعد إضافة أصوات ٢٠٠ متسوّق متشابه على الأكثر: للمتسوّق ١٧٥٤، صعد المنتج ١١٥ (كوب شاي زجاجي) من المرتبة ١٧ إلى ٩. وللمتسوّق ١٥١٢، تراجع المنتج ٥٣ (حقيبة غداء) من ١٠ إلى ١٢.

تُحتسب المراتب العشر الأولى فقط. كلّما ارتفعت قيمة <span dir="ltr">NDCG@10 ↑</span> كان ذلك أفضل. بدّل بين <span dir="ltr">`Gain`</span> و<span dir="ltr">`Loss`</span> في العارض أو عدّل <span dir="ltr">`shopper`</span> و<span dir="ltr">`product`</span> و<span dir="ltr">`k`</span> في الخطوة ٢. يتغيّر عرض الأصوات فقط.

## ١٠. عند أيّ تردّد يبلغ الصوت ذروته؟

شغّل <span dir="ltr">`cargo notebooks airfoil`</span>.
في [مسح التردّدات رقم ١٥](airfoil.md#follow-a-sweep) من بيانات التحقّق، أيّ المنحنيين يبلغ ذروته عند التردّد المقاس ٤٠٠٠ هرتز، <span dir="ltr">`Raw`</span> أم <span dir="ltr">`Logged`</span>؟
في الخطوة ٥ من [الدرس ٢٨](notebooks.md)، اضبط <span dir="ltr">`sweep = 12`</span> وأعد تشغيل هذه الخليّة فقط. أيّ التنبؤين أقرب إلى القياس عند ٢٠٠ هرتز؟

شغّل <span dir="ltr">`cargo notebooks ramps`</span> و[تتبّع قراءة ٥٠٠ هرتز](piecewise.md) في بيانات <span dir="ltr">Airfoil</span> في الدرس ٣٢.
في الملف <span dir="ltr">`examples/airfoil/ramp5.yaml`</span>، يمثّل الإعداد <span dir="ltr">`piecewise_bins`</span> التردّد بخمس قيم ترتفع كلّ منها تدريجيًا من ٠ إلى ١.
جرّب <span dir="ltr">`i = 3`</span> (٤٠٠ هرتز) في الخطوة ٤. أيّ القيم تتغيّر؟

في الخطوة ٥، جرّب تردّدًا أقلّ من أدنى تردّد في بيانات التدريب فتبقى القيم الخمس عند ٠، ثم تجاوز أعلى تردّد فتبقى كلّها عند ١.
عند غياب التردّد (<span dir="ltr">`None`</span> في <span dir="ltr">`examples/piecewise.rs`</span>) تكون القيم الخمس صفرًا أيضًا، لكنّ مؤشّر الغياب يتغيّر من ٠ إلى ١.
قارن قيم <span dir="ltr">RMSE ↓</span> بالديسيبل على بيانات التحقّق. كلّما انخفضت القيمة كان ذلك أفضل.

شغّل <span dir="ltr">`cargo notebooks ensemble`</span> و[قارن بين ثلاثة تنبؤات](ensemble.md) في الخطوة ٣ من الدرس ٣٣.
غيّر قيمة <span dir="ltr">`row`</span> من <span dir="ltr">`1`</span> إلى <span dir="ltr">`17`</span> وأعد تشغيل هذه الخليّة.
أيّهما أقرب إلى قراءة الميكروفون في الصفّ ١٧ (١١٠٫٥١٥ ديسيبل): التنبؤ باستخدام البذرة ٤٢ أم متوسّط التنبؤات الثلاثة؟
كلّما صغر الخطأ المطلق كان ذلك أفضل.

## ١١. روبوت ينضمّ إلى فرقة موسيقية. في أيّ قسم ننشر الخبر؟

شغّل <span dir="ltr">`cargo notebooks headlines`</span>. عناوين الأخبار في [الدرس ٢٩](notebooks.md) وعددها ١٦ كلّها من وحي الخيال.
[أعد صياغة العنوان](headlines.md#rewrite-the-headline): احذف عبارة <span dir="ltr">`on stage`</span> من <span dir="ltr">`Robot joins band on stage`</span>.
أيّ كلمة تختفي من قائمة الكلمات التي يعرفها النموذج؟ وأيّ موضوع يتقدّم على <span dir="ltr">`entertainment`</span>؟

تحقّق من إجابتك: تختفي كلمة <span dir="ltr">`stage`</span> ويتصدّر موضوع <span dir="ltr">`technology`</span> القائمة.

## ١٢. رأيان في الحساء نفسه. هل يميّز النموذج بينهما؟

شغّل <span dir="ltr">`cargo notebooks reviews`</span>. في [الدرس ٣٠](notebooks.md)،
[جرّب تقييمين خياليين لمطعم](reviews.md#try-a-review): <span dir="ltr">`Delightful soup`</span> و<span dir="ltr">`Disappointing soup`</span>.
عند الاعتماد على الكلمات وحدها، يعطي النموذج التقييمين الاحتمال نفسه لأن يكون كلّ منهما إيجابيًا (**٥٠٫٣٧٪**)، إذ لا يعرف أيّ كلمة فيهما.
أيّهما يحصل على احتمال أعلى عند إضافة مجموعات من ثلاثة أحرف متتالية؟ ولماذا؟

تحقّق من إجابتك: يتقدّم <span dir="ltr">`Delightful soup`</span> بنسبة **٩٤٫٠١٪** مقابل **٣٫١٤٪**.
تشترك كلمة <span dir="ltr">`Delightful`</span> مع كلمة <span dir="ltr">`delights`</span> التي ظهرت في التدريب في المقاطع <span dir="ltr">`del`</span> و<span dir="ltr">`eli`</span> و<span dir="ltr">`lig`</span>.

<div dir="ltr">

```sh
{{#include ../design/start.txt:bundle}}
```

</div>

[افحص النموذج المحفوظ](bundles.md). يستخدم **٨٤ كلمة** و**٣٤٩ مقطعًا من ثلاثة أحرف**.
تأتي <span dir="ltr">`positive`</span> في المرتبة الثانية في قائمة <span dir="ltr">`labels`</span>.
افتح <span dir="ltr">`runs/soup.csv`</span> وتحقّق من أول قيمتين في عمود <span dir="ltr">`p_positive`</span>.

[جرّب ثلاث رسائل](messages.md#try-three-messages) في جلسة <span dir="ltr">Rust</span> واحدة.
تتكرّر الرسالة الأولى في النهاية. هل تتطابق قيمتا <span dir="ltr">`p_positive`</span> للرسالتين الأولى والثالثة؟

<div dir="ltr">

```sh
{{#include ../design/start.txt:messages}}
```

</div>

نعم، النتيجة **٩٤٫٠١٪** لكلّ منهما، مقابل **٣٫١٤٪** للرسالة الثانية.

[احصل على الاحتمالات والمتجهات في خطوة واحدة](text-pair.md#read-the-two-scores).
قارن <bdi dir="ltr">`embedding_0`</bdi> و<bdi dir="ltr">`embedding_1`</bdi>
في ملف <bdi dir="ltr">`runs/soup-vectors.csv`</bdi>.
أيّ الدرجتين أعلى في المراجعة الثانية؟

<div dir="ltr">

```sh
{{#include ../design/start.txt:withvector}}
```

</div>

الدرجة الأعلى هي <bdi dir="ltr">`embedding_0`</bdi>:
<bdi dir="ltr">**١٫٧١**</bdi> للفئة السلبية مقابل <bdi dir="ltr">**−١٫٧١**</bdi> للفئة الإيجابية.
[قارن استدعاءً واحدًا باستدعاءين](text-pair.md#compare-one-message).
عند معالجة عناوين أخبار يونيو باستخدام <bdi dir="ltr">ReLU 32</bdi>،
خفّض الاستدعاء الواحد زمن معالجة كل رسالة بعد الإحماء بنسبة **٣٧٫٢٥٪**.

<div dir="ltr">

```sh
{{#include ../design/start.txt:groups}}
```

</div>

افتح <span dir="ltr">`runs/focus.svg`</span> ثم [قارن المراجعات الست حسب الموضوع](groups.md#six-reviews).
صنّف النموذج المراجعات الأربع في مجموعة <span dir="ltr">`dish`</span> تصنيفًا صحيحًا،
لكنه أصاب في مراجعة واحدة فقط من أصل اثنتين في مجموعة <span dir="ltr">`mixed`</span>.
في أيّ المجموعتين كانت **الخسارة اللوغاريتمية ↓** أعلى؟

**أيّ عنوان يظهر أولًا؟**

[ابحث في ستة عناوين خيالية باستخدام <span dir="ltr">BM25</span>](story-search.md#try-three-queries).
افتح <span dir="ltr">`runs/harbor.csv`</span>. لماذا تظهر القيمة ٢ قبل القيمة ٤ في عمود <span dir="ltr">`index`</span>
عند البحث عن <span dir="ltr">`Ferry`</span>؟ ولماذا لا يظهر أيّ صف عند البحث عن <span dir="ltr">`Orchard`</span>؟

<div dir="ltr">

```sh
{{#include ../design/start.txt:story}}
```

</div>

حصل كلا العنوانين عن العبّارة على **١٫١١٢٣٥٧** نقطة. عند التعادل، يتقدّم الصف
الذي يرد أولًا في الفهرس. لا يحتوي أيّ عنوان على <span dir="ltr">`Orchard`</span>،
لذا فقيمة <span dir="ltr">`empty_lists`</span> هي **١**.

[قارن بين قائمتين من الأخبار الحقيقية](story-search.md#follow-one-query).
في الاستعلام رقم ٠ لشهر يونيو، تعثر كلتا الطريقتين على عنوانين عن الحدث نفسه
ضمن أول خمس نتائج. أيّهما تعثر على عنوانين إضافيين عند عرض عشر نتائج؟

[تتبّع العنوان ١٤٩٣٦ في ثلاثة محرّكات بحث تستخدم <bdi dir="ltr">BM25</bdi>](story-engines.md#follow-one-title).
لماذا تقدّم من المرتبة العاشرة إلى التاسعة؟ وحدها مكتبة <bdi dir="ltr">`bm25`</bdi>
أعطته درجة أعلى من العنوان ٣٨٥٩. في المحرّكين الآخرين تساوت الدرجتان،
فجاء العنوان ذو الرقم الأصغر أولًا.

[جرّب حدًّا قدره <bdi dir="ltr">3 MiB</bdi> مع مجموعة <bdi dir="ltr">Unique</bdi>](story-build.md#choose-a-limit).
يتّسع الحدّ لفهرس <bdi dir="ltr">BM25</bdi>. لماذا يحتاج <bdi dir="ltr">TF-IDF</bdi> إلى ٣٩٥٬٢٧٢ بايت إضافيّة للعناوين نفسها؟

[احفظ الفهرس ثم ابحث فيه من جديد](story-search.md#save-the-index-for-later).
يقرأ الأمر <span dir="ltr">`text query`</span> الفهرس بدلًا من ملف العناوين.
قارن <span dir="ltr">`runs/reopened.csv`</span> مع <span dir="ltr">`runs/harbor.csv`</span>.
يُفترض أن تتطابق النتائج الأربع، بما فيها الدرجات وترتيب العناوين عند التعادل.

<div dir="ltr">

```sh
{{#include ../design/start.txt:savedstory}}
{{#include ../design/start.txt:harbor}}
```

</div>

في الخطوة ٥ من [الدرس ٣٧](story-search.md#try-three-queries)، جرّب البحث عن
<span dir="ltr">`Harbor lighthouse`</span> بدلًا من <span dir="ltr">`Ferry`</span>.
استبعد الصفّين ٠ و٢ لأنك قرأت الخبرين من قبل. قبل أن تنظر إلى النتائج، أيّ عنوانين تتوقّع أن يحتلّا المرتبتين الأولى والثانية؟

الآن [احصر البحث في الصفوف ١ و٣ و٤](story-search.md#search-only-available-titles).
أيّ عنوان يحتلّ المرتبة الثانية في <span dir="ltr">`runs/available.csv`</span>؟

<div dir="ltr">

```sh
{{#include ../design/start.txt:within}}
```

</div>

## ١٣. كم ثانية يستمرّ رنين الجرس؟

تخيّل جرسًا يرنّ أربع مرات، لمدة ٦ و٦ و٢ و١٠ ثوانٍ على الترتيب. المُدخل واحد في كل مرة. لو اخترت مدة واحدة للمرات الأربع، فكم ثانية تختار؟

<div dir="ltr">

```sh
{{#include ../design/start.txt:bells}}
```

</div>

قارن بين ملفَّي `seconds.csv`. حصلنا على **٦ ثوانٍ** من دون أوزان.
في مثال <span dir="ltr">`training.weight_column: share`</span> تضمّ دفعة واحدة الصفوف الأربعة.
وزن كلّ من الصفّين الأولين صفر، ووزن الرنّة التي استمرّت ١٠ ثوانٍ ثلاثة أضعاف وزن الرنّة التي استمرّت ثانيتين.
إذًا المدة المثلى هي <span dir="ltr">**(٢ + ٣ × ١٠) / ٤ = ٨**</span> ثوانٍ.

لماذا ارتفع <span dir="ltr">**RMSE ↓**</span> من ٣ إلى نحو ٣٫٦١ ثانية؟ لأن التحقّق يعطي المدّتين ٣ و٩ ثوانٍ الوزن نفسه.
[جرّب تغيير الأوزان](row-weights.md#change-one-weight).
في `skip.yaml` يشكّل الصفّان الأولان دفعة مستقلة. تأكّد من تخطّي الدفعة الأولى وإجراء تحديث واحد فقط.

في [الدرس ٣٥](weighted-evaluation.md#count-the-listeners) يبقى التنبؤان ثابتين.
إذا أعطينا كل تسجيل صوتًا واحدًا، كانت قيمة <span dir="ltr">**RMSE ↓**</span> للتنبؤ بـ٨ ثوانٍ هي ٣٫٦٠٦ ثانية.
سمع شخص واحد التسجيل الذي استمرّ ٣ ثوانٍ، وسمع ثلاثة أشخاص التسجيل الذي استمرّ ٩ ثوانٍ.
إذا أعطينا كل مستمع صوتًا واحدًا، انخفضت القيمة إلى ٢٫٦٤٦ ثانية.
جرّب <span dir="ltr">`--prediction short`</span>. لماذا يبلغ الخطأ ٣ ثوانٍ في الحالتين عندما نتنبأ بـ٦ ثوانٍ؟

<div dir="ltr">

```sh
{{#include ../design/start.txt:listeners}}
```

</div>

في [الدرس ٣٦](cross-validation.md#nine-trips-two-stops) نتوقّع دائمًا أن ننتظر الحافلة ٤ دقائق، ثم ندرّب نموذجين.
في محطة <span dir="ltr">Market</span> بلغ الخطأ دقيقة واحدة في كل مرة من المرات الثماني، وفي محطة <span dir="ltr">Hill</span> بلغ ٧ دقائق في المرة الوحيدة.
للرحلات التسع معًا، تبلغ قيمة <span dir="ltr">**RMSE ↓**</span> نحو ٢٫٥١٧ دقيقة، ومتوسط قيمتَي المحطتين ٤ دقائق.
إذا أعطينا المحطتين الوزن نفسه قبل حساب الجذر التربيعي، نحصل على ٥ دقائق.
يحسب الخيار <span dir="ltr">`--equal-groups stop`</span> عدد الرحلات في كل محطة تلقائيًا.
جرّب تغيير خطأ <span dir="ltr">Hill</span> إلى دقيقة واحدة في التمرين التفاعلي لترى كيف تتساوى النتائج الثلاث.

<div dir="ltr">

```sh
{{#include ../design/start.txt:stops}}
```

</div>

شغّل <span dir="ltr">`cargo xtask sections --archive --by-section`</span> ثم [قارن بين قسمين للأخبار](sections.md#follow-one-section).
في بيانات التدريب، وصل **٢٩٬٨٢٦** زائرًا إلى `frontpage` و**٤٠١** إلى `bbs` عند النقرة الخامسة.
إذا أعطينا كل قسم الوزن الإجمالي نفسه، فهل تنخفض **الخسارة اللوغاريتمية ↓** عند توقّع النقرة السادسة لدى المجموعتين؟

[نطاقات التنبؤ ومجموعات الفئات](calibration.md) · [أمثلة أخرى](recipes.md) · [الإعدادات](config.md) · [اللغات](languages.md)

</div>
