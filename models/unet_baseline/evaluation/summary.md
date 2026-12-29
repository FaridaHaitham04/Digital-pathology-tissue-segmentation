# U-Net Baseline - Test Evaluation

Best checkpoint epoch: 20 | best val Dice: 0.9323
Threshold: 0.5 | test samples: 446 | full masks in test: 10

## Overall

| subset               |   n |   dice |    iou |   precision |   recall |
|:---------------------|----:|-------:|-------:|------------:|---------:|
| all                  | 446 | 0.9392 | 0.89   |      0.9257 |   0.9594 |
| excluding_full_masks | 436 | 0.9401 | 0.8913 |      0.924  |   0.9623 |

## Per class (all samples)

| class            |   n |   dice |    iou |   precision |   recall |
|:-----------------|----:|-------:|-------:|------------:|---------:|
| Adenocarcinoma   | 159 | 0.9078 | 0.8392 |      0.8889 |   0.9417 |
| High-grade IN    |  37 | 0.9494 | 0.9049 |      0.9332 |   0.9679 |
| Low-grade IN     | 128 | 0.954  | 0.9142 |      0.9511 |   0.9597 |
| Normal           |  14 | 0.9721 | 0.9462 |      0.9664 |   0.9786 |
| Polyp            |  95 | 0.9611 | 0.9257 |      0.9409 |   0.9831 |
| Serrated adenoma |  13 | 0.9514 | 0.9079 |      0.9492 |   0.9544 |

## Per class (excluding full masks)

| class            |   n |   dice |    iou |   precision |   recall |
|:-----------------|----:|-------:|-------:|------------:|---------:|
| Adenocarcinoma   | 149 | 0.9085 | 0.8397 |      0.8815 |   0.9491 |
| High-grade IN    |  37 | 0.9494 | 0.9049 |      0.9332 |   0.9679 |
| Low-grade IN     | 128 | 0.954  | 0.9142 |      0.9511 |   0.9597 |
| Normal           |  14 | 0.9721 | 0.9462 |      0.9664 |   0.9786 |
| Polyp            |  95 | 0.9611 | 0.9257 |      0.9409 |   0.9831 |
| Serrated adenoma |  13 | 0.9514 | 0.9079 |      0.9492 |   0.9544 |

Note: full masks have ground truth covering > 99% of pixels (all in Adenocarcinoma).