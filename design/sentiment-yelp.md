| Model | Inputs | Log loss ↓ | Equal-bag loss ↓ | Accuracy ↑ | Macro F1 ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| Training prior | — | 0.69315 | 0.69314 | 50.05% | 0.33356 |
| Logistic | Words | 0.51425 | 0.51577 | 74.34% | 0.74291 |
| Logistic | Words + triples | 0.62148 | 0.62406 | 75.91% | 0.75898 |
| ReLU 32 | Words | 0.62982 | 0.63178 | 67.83% | 0.67748 |
| ReLU 32 | Words + triples | 0.57817 | 0.57975 | 71.40% | 0.71304 |
| XGBoost | Words | 0.50714 | 0.50819 | 72.87% | 0.72731 |
| **XGBoost** | **Words + triples** | 0.49100 | 0.49199 | 74.97% | 0.74975 |
