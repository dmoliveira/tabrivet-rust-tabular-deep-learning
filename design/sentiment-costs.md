| Model | Inputs | Fit ms ↓ | Fit MiB ↓ | Yelp ms ↓ | Yelp MiB ↓ | Model bytes ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Logistic | Words | 14.01 | 3.06 | 2.10 | 2.92 | 22,312 |
| ReLU 32 | Words | 22.15 | 3.44 | 2.24 | 3.20 | 162,856 |
| XGBoost | Words | 47.61 | 10.78 | 5.44 | 6.84 | 143,729 |
| Logistic | Words + triples | 12.53 | 3.84 | 2.76 | 3.52 | 61,568 |
| ReLU 32 | Words + triples | 41.20 | 6.17 | 3.02 | 4.33 | 479,192 |
| XGBoost | Words + triples | 150.23 | 18.64 | 5.93 | 7.59 | 149,748 |
