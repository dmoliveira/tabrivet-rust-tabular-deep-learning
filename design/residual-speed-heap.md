**Airfoil · same costs on both builds**

| Output | Input · batch | Calls | Allocated bytes ↓ | Requests ↓ | Largest answer bytes ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| Value | Direct · 1 | 307 | 0 | 0 | 0 |
| Value | Rows · 1 | 307 | 9,824 | 307 | 32 |
| Value | Dense · 1 | 307 | 9,824 | 307 | 32 |
| Value | CSR · 1 | 307 | 9,824 | 307 | 32 |
| Value | Rows · 32 | 10 | 9,824 | 10 | 1,024 |
| Value | Dense · 32 | 10 | 9,824 | 10 | 1,024 |
| Value | CSR · 32 | 10 | 9,824 | 10 | 1,024 |

**Spambase · same costs on both builds**

| Output | Input · batch | Calls | Allocated bytes ↓ | Requests ↓ | Largest answer bytes ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| Raw · full | Direct · 1 | 425 | 6,800 | 425 | 16 |
| Raw · full | Rows · 1 | 425 | 20,400 | 850 | 48 |
| Raw · full | Dense · 1 | 425 | 20,400 | 850 | 48 |
| Raw · full | CSR · 1 | 425 | 20,400 | 850 | 48 |
| Raw · full | Rows · 32 | 14 | 20,400 | 439 | 1,536 |
| Raw · full | Dense · 32 | 14 | 20,400 | 439 | 1,536 |
| Raw · full | CSR · 32 | 14 | 20,400 | 439 | 1,536 |
| Raw · top 1 | Direct · 1 | 425 | 6,800 | 425 | 16 |
| Raw · top 1 | Rows · 1 | 425 | 17,000 | 850 | 40 |
| Raw · top 1 | CSR · 1 | 425 | 17,000 | 850 | 40 |
| Raw · top 1 | Rows · 32 | 14 | 17,000 | 439 | 1,280 |
| Raw · top 1 | CSR · 32 | 14 | 17,000 | 439 | 1,280 |
| Scaled · full | Direct · 1 | 425 | 6,800 | 425 | 16 |
| Scaled · full | Rows · 1 | 425 | 20,400 | 850 | 48 |
| Scaled · full | Dense · 1 | 425 | 20,400 | 850 | 48 |
| Scaled · full | CSR · 1 | 425 | 20,400 | 850 | 48 |
| Scaled · full | Rows · 32 | 14 | 20,400 | 439 | 1,536 |
| Scaled · full | Dense · 32 | 14 | 20,400 | 439 | 1,536 |
| Scaled · full | CSR · 32 | 14 | 20,400 | 439 | 1,536 |
| Scaled · top 1 | Direct · 1 | 425 | 6,800 | 425 | 16 |
| Scaled · top 1 | Rows · 1 | 425 | 17,000 | 850 | 40 |
| Scaled · top 1 | CSR · 1 | 425 | 17,000 | 850 | 40 |
| Scaled · top 1 | Rows · 32 | 14 | 17,000 | 439 | 1,280 |
| Scaled · top 1 | CSR · 32 | 14 | 17,000 | 439 | 1,280 |

**Digits · same costs on both builds**

| Output | Input · batch | Calls | Allocated bytes ↓ | Requests ↓ | Largest answer bytes ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| Raw · full | Direct · 1 | 364 | 29,120 | 364 | 80 |
| Raw · full | Rows · 1 | 364 | 40,768 | 728 | 112 |
| Raw · full | Dense · 1 | 364 | 40,768 | 728 | 112 |
| Raw · full | CSR · 1 | 364 | 40,768 | 728 | 112 |
| Raw · full | Rows · 32 | 12 | 40,768 | 376 | 3,584 |
| Raw · full | Dense · 32 | 12 | 40,768 | 376 | 3,584 |
| Raw · full | CSR · 32 | 12 | 40,768 | 376 | 3,584 |
| Raw · top 3 | Direct · 1 | 364 | 17,472 | 364 | 48 |
| Raw · top 3 | Rows · 1 | 364 | 26,208 | 728 | 72 |
| Raw · top 3 | CSR · 1 | 364 | 26,208 | 728 | 72 |
| Raw · top 3 | Rows · 32 | 12 | 26,208 | 376 | 2,304 |
| Raw · top 3 | CSR · 32 | 12 | 26,208 | 376 | 2,304 |
| Scaled · full | Direct · 1 | 364 | 29,120 | 364 | 80 |
| Scaled · full | Rows · 1 | 364 | 40,768 | 728 | 112 |
| Scaled · full | Dense · 1 | 364 | 40,768 | 728 | 112 |
| Scaled · full | CSR · 1 | 364 | 40,768 | 728 | 112 |
| Scaled · full | Rows · 32 | 12 | 40,768 | 376 | 3,584 |
| Scaled · full | Dense · 32 | 12 | 40,768 | 376 | 3,584 |
| Scaled · full | CSR · 32 | 12 | 40,768 | 376 | 3,584 |
| Scaled · top 3 | Direct · 1 | 364 | 17,472 | 364 | 48 |
| Scaled · top 3 | Rows · 1 | 364 | 26,208 | 728 | 72 |
| Scaled · top 3 | CSR · 1 | 364 | 26,208 | 728 | 72 |
| Scaled · top 3 | Rows · 32 | 12 | 26,208 | 376 | 2,304 |
| Scaled · top 3 | CSR · 32 | 12 | 26,208 | 376 | 2,304 |
