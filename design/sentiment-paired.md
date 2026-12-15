| Split | Model | Sentence Δ ↓ [95%] | Favors | Equal-bag Δ ↓ [95%] | Bags better / tied / worse |
| --- | --- | ---: | --- | ---: | ---: |
| Validation | Logistic | +0.0936 [+0.0324, +0.1576] | Words | +0.0962 [+0.0345, +0.1608] | 285 / 0 / 123 |
| Validation | ReLU 32 | -0.0258 [-0.0643, +0.0119] | Includes zero | -0.0256 [-0.0647, +0.0124] | 198 / 0 / 210 |
| Validation | XGBoost | -0.0148 [-0.0569, +0.0278] | Includes zero | -0.0137 [-0.0560, +0.0291] | 236 / 0 / 172 |
| Familiar test | Logistic | +0.1217 [+0.0475, +0.2037] | Words | +0.1244 [+0.0496, +0.2076] | 243 / 0 / 114 |
| Familiar test | ReLU 32 | -0.0370 [-0.0825, +0.0101] | Includes zero | -0.0357 [-0.0813, +0.0109] | 182 / 0 / 175 |
| Familiar test | XGBoost | -0.0209 [-0.0675, +0.0286] | Includes zero | -0.0182 [-0.0649, +0.0314] | 211 / 0 / 146 |
| Yelp test | Logistic | +0.1072 [+0.0627, +0.1556] | Words | +0.1083 [+0.0637, +0.1570] | 665 / 0 / 329 |
| Yelp test | ReLU 32 | -0.0517 [-0.0798, -0.0238] | Words + triples | -0.0520 [-0.0803, -0.0240] | 526 / 0 / 468 |
| Yelp test | XGBoost | -0.0161 [-0.0431, +0.0117] | Includes zero | -0.0162 [-0.0432, +0.0119] | 572 / 0 / 422 |
