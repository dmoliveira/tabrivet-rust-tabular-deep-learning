| Model | Inputs | Log loss ↓ | Equal-bag loss ↓ | Accuracy ↑ | Macro F1 ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| Training prior | — | 0.69315 | 0.69315 | 49.58% | 0.33148 |
| Logistic | Words | 0.47823 | 0.48008 | 76.08% | 0.76040 |
| Logistic | Words + triples | 0.59992 | 0.60452 | 76.18% | 0.76147 |
| ReLU 32 | Words | 0.60867 | 0.60960 | 69.25% | 0.69200 |
| ReLU 32 | Words + triples | 0.57168 | 0.57390 | 71.38% | 0.71287 |
| XGBoost | Words | 0.50809 | 0.50944 | 75.62% | 0.75623 |
| **XGBoost** | **Words + triples** | 0.48715 | 0.49119 | 76.73% | 0.76730 |
