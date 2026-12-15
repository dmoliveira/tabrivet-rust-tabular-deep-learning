| Model | Inputs | Log loss ↓ | Equal-bag loss ↓ | Accuracy ↑ | Macro F1 ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| Training prior | — | 0.69314 | 0.69314 | 50.24% | 0.33441 |
| Logistic | Words | 0.48250 | 0.48469 | 81.07% | 0.81067 |
| Logistic | Words + triples | 0.57611 | 0.58093 | 79.94% | 0.79935 |
| ReLU 32 | Words | 0.58600 | 0.58911 | 73.38% | 0.73376 |
| ReLU 32 | Words + triples | 0.56024 | 0.56349 | 73.14% | 0.73125 |
| XGBoost | Words | 0.49579 | 0.49767 | 75.00% | 0.74922 |
| **XGBoost** | **Words + triples** | 0.48099 | 0.48393 | 76.70% | 0.76664 |
