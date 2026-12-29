# Data Audit - EBHI-SEG

## 1) Counts

- Total images: **2228**
- Images without a mask: **2**
- Distinct slides/patients: **515**

| class            |   images |   slides |   img_per_slide |
|:-----------------|---------:|---------:|----------------:|
| Adenocarcinoma   |      795 |      132 |            6.02 |
| High-grade IN    |      186 |       48 |            3.88 |
| Low-grade IN     |      639 |      182 |            3.51 |
| Normal           |       76 |       22 |            3.45 |
| Polyp            |      474 |      134 |            3.54 |
| Serrated adenoma |       58 |       17 |            3.41 |

- [WARN] image without mask: `Low-grade IN/GT2012149-2-400-001`
- [WARN] image without mask: `Low-grade IN/GTGT2012149-2-400-001`

## 2) Duplicates

- Byte-identical images: **0** (0 groups)
- Pixel-identical images: **2** (1 groups)

Examples of pixel-identical images:

| class | filename |
|---|---|
| Low-grade IN | `GT2012149-2-400-001.png` |
| Low-grade IN | `GTGT2012149-2-400-001.png` |

## 3) Masks

- Observed mask sizes: {(224, 224): 2226}  (i.e. all 224x224?)
- Near-empty (<1% fg) or near-full (>99%) masks: **37**
  - examples: [('Adenocarcinoma', 'GT2001838-1-400-001.png', 1.0), ('Adenocarcinoma', 'GT2001838-1-400-002.png', 1.0), ('Adenocarcinoma', 'GT2012336-1-400-001.png', 1.0), ('Adenocarcinoma', 'GT2012336-1-400-002.png', 1.0), ('Adenocarcinoma', 'GT2012336-1-400-003.png', 1.0), ('Adenocarcinoma', 'GT2012336-1-400-006.png', 1.0), ('Adenocarcinoma', 'GT2014209-1-400-001.png', 1.0), ('Adenocarcinoma', 'GT2014744-1-400-002.png', 1.0), ('Adenocarcinoma', 'GT2015105-1-400-001.png', 1.0), ('Adenocarcinoma', 'GT2016788-1-400-001.png', 1.0)]

Outlier masks per class (fg=0 means empty, fg=1 means the whole image is labelled):

| class            |   fg=0 |   fg=1 |   total |
|:-----------------|-------:|-------:|--------:|
| Adenocarcinoma   |      0 |     37 |     795 |
| High-grade IN    |      0 |      0 |     186 |
| Low-grade IN     |      0 |      0 |     637 |
| Normal           |      0 |      0 |      76 |
| Polyp            |      0 |      0 |     474 |
| Serrated adenoma |      0 |      0 |      58 |

Foreground (target region) ratio per class:

| class            |   mean |   std |   min |   max |
|:-----------------|-------:|------:|------:|------:|
| Adenocarcinoma   |  0.67  | 0.179 | 0.138 | 1     |
| High-grade IN    |  0.684 | 0.106 | 0.367 | 0.911 |
| Low-grade IN     |  0.656 | 0.11  | 0.301 | 0.92  |
| Normal           |  0.609 | 0.093 | 0.429 | 0.861 |
| Polyp            |  0.537 | 0.101 | 0.213 | 0.804 |
| Serrated adenoma |  0.638 | 0.109 | 0.346 | 0.914 |

## 4) Image colour / brightness (H&E staining)

| class            |     R |     G |     B |   brightness |
|:-----------------|------:|------:|------:|-------------:|
| Adenocarcinoma   | 135.2 |  90.5 | 181.5 |        135.7 |
| High-grade IN    | 132.9 |  87.9 | 180.7 |        133.9 |
| Low-grade IN     | 134.6 |  85.9 | 172.9 |        131.1 |
| Normal           | 142.1 | 104.7 | 182.3 |        143   |
| Polyp            | 124.1 |  87.1 | 160.1 |        123.8 |
| Serrated adenoma | 126.6 |  89.6 | 156.7 |        124.3 |
