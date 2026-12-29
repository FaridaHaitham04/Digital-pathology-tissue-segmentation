# Split Summary - EBHI-SEG

- Seed: `42` | 2226 images | 353 patients
- Method: StratifiedGroupKFold (split by patient, balanced by class)

## Images per split

| category         |   train |   validation |   test |
|:-----------------|--------:|-------------:|-------:|
| Adenocarcinoma   |     509 |          127 |    159 |
| High-grade IN    |     119 |           30 |     37 |
| Low-grade IN     |     407 |          102 |    128 |
| Normal           |      50 |           12 |     14 |
| Polyp            |     303 |           76 |     95 |
| Serrated adenoma |      36 |            9 |     13 |
| TOTAL            |    1424 |          356 |    446 |

## Class proportion inside each split

| category         |   train |   validation |   test |
|:-----------------|--------:|-------------:|-------:|
| Adenocarcinoma   |   0.357 |        0.357 |  0.357 |
| High-grade IN    |   0.084 |        0.084 |  0.083 |
| Low-grade IN     |   0.286 |        0.287 |  0.287 |
| Normal           |   0.035 |        0.034 |  0.031 |
| Polyp            |   0.213 |        0.213 |  0.213 |
| Serrated adenoma |   0.025 |        0.025 |  0.029 |

## Full masks (fg > 0.99) - they inflate Dice if not excluded from evaluation

| category         |   train |   validation |   test |
|:-----------------|--------:|-------------:|-------:|
| Adenocarcinoma   |      15 |           12 |     10 |
| High-grade IN    |       0 |            0 |      0 |
| Low-grade IN     |       0 |            0 |      0 |
| Normal           |       0 |            0 |      0 |
| Polyp            |       0 |            0 |      0 |
| Serrated adenoma |       0 |            0 |      0 |