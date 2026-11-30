<p align="center">
  <img src="banner.svg" alt="From F1 to KPI: receipt total extraction in a low-resource setting" width="100%">
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.13-0b1f4b?style=flat-square&logo=python&logoColor=white">
  <img alt="Transformers" src="https://img.shields.io/badge/Transformers-5.24-1e3a8a?style=flat-square">
  <img alt="Dataset" src="https://img.shields.io/badge/Dataset-CORD%20v2-1d4ed8?style=flat-square">
  <img alt="Encoder" src="https://img.shields.io/badge/Encoder-LayoutLMv3--base%20(frozen)-2563eb?style=flat-square">
  <img alt="Hardware" src="https://img.shields.io/badge/Hardware-CPU%20only-3b82f6?style=flat-square">
</p>

<p align="center">
  <b>Sara Mohseni</b><br>
  Bachelor's student, Computer Engineering<br>
  Islamic Azad University of Qods<br>
  November 28, 2026
</p>

---

## Overview

Information extraction models are usually judged by field-level F1. A business user cares about a different number: the **total of a batch of receipts**. This repository measures both. It asks how word-level F1 and the error of the *summed receipt total* change when a classifier is trained on only **50 to 800 labelled receipts**, using nothing but a laptop CPU.

**Research questions**

1. How do word-level F1 scores change as the training set shrinks from 800 to 50 receipts?
2. How does this translate into error in a business KPI, the summed receipt total?
3. Can a simple rule-based post-processing step reduce that error?

> [!NOTE]
> **Status:** research code and results, not peer reviewed. All numbers below are produced by the notebook in this repository.

> [!NOTE]
> **Key findings** (test split, 95 receipts with a valid total)
> - With the main rule, the summed receipt total is **underestimated by 13 to 15%** at every training size from 50 to 800 receipts.
> - Falling back to sibling labels when no total is predicted raises the exact-total rate by **7 to 8 points** (0.842 to 0.926 with 800 receipts) and brings the summed-total error within **2.5%**.
> - Word-level macro F1 stays far below micro F1 (0.738 vs 0.909 with 800 training receipts, validation), but it also gains the most from additional data (+0.26 vs +0.12 from 50 to 800 receipts): rare labels are the weakest and the most data-hungry.

## Contents

- [Pipeline](#pipeline)
- [Method](#method)
- [Results](#results)
- [Limitations](#limitations)
- [Reproduce](#reproduce)
- [Repository contents](#repository-contents)
- [Citation and references](#citation-and-references)

---

## Pipeline

<p align="center">
  <img src="fig0_pipeline.png" alt="Pipeline: frozen LayoutLMv3 embeddings, logistic regression word classifier, rule-based receipt total, summed total KPI" width="90%">
</p>

Each receipt is encoded once by a frozen LayoutLMv3 encoder. A logistic regression classifier, trained on a small subset of receipts, labels every word. Words predicted as the receipt total are parsed into amounts, and the per-receipt totals are summed to form the KPI that is compared with the ground truth.

## Method

**Data.** [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (Indonesian receipts): 800 train, 100 validation, 100 test receipts. Words, boxes and word labels come from the `valid_line` annotation, so OCR is the gold one. Boxes are normalised to a 0 to 1000 scale. There are 29 word-level labels (no B-/I- prefixes). The `dontcare` field is empty in CORD v2, so only labelled words are present.

**Encoder.** `microsoft/layoutlmv3-base`, frozen, with `apply_ocr=False`. For every word, the 768-dimensional embedding of its first sub-token is kept. Embeddings are computed once per receipt and cached.

**Classifier.** `StandardScaler` followed by scikit-learn `LogisticRegression` (`max_iter=300`), trained on random subsets of the training receipts.

**Experiments.** Training sizes 50, 100, 200, 400 and 800. For sizes below 800, five random subsets (seeds 0 to 4); for 800, all training receipts (one run). Hyperparameters were not tuned.

**Metrics.**

| Metric | Definition |
|---|---|
| micro / macro F1 | Word-level F1 over the 29 labels. Macro averages over the labels present in the evaluation split. |
| total price F1 | F1 of the single class `total.total_price` (word level). |
| found rate | Share of receipts for which a total was extracted. |
| exact rate | Share of receipts whose extracted total equals the ground truth. |
| summed-total error | (sum of extracted totals - sum of true totals) / sum of true totals. Receipts without an extracted total add 0 to the sum. |

Receipts without a positive ground-truth total are excluded from the KPI metrics (98 validation receipts, 95 test receipts remain).

**Two ways to read a receipt total.**

- *Main rule:* among the words predicted as `total.total_price`, parse every amount and take the largest.
- *With fallback:* if no word is predicted as `total.total_price`, use the largest amount among words predicted as one of these sibling labels, in this order: `total.creditcardprice`, `total.emoneyprice`, `total.cashprice`, `sub_total.subtotal_price`.

**Amount parser.** Removes a `Rp` or `IDR` prefix, parentheses and trailing punctuation, treats one or two digits after a final separator as decimals, and removes thousands separators. Examples: `Rp 224,908` gives 224908, `58000.00` gives 58000, `9.500,00` gives 9500.

## Results

### Word-level F1 (validation)

Mean ± standard deviation over 5 seeds; the 800-receipt row is a single run.

| Training receipts | micro F1 | macro F1 | total price F1 |
|---:|:---:|:---:|:---:|
| 50 | 0.786 ± 0.015 | 0.479 ± 0.025 | 0.826 ± 0.015 |
| 100 | 0.826 ± 0.011 | 0.560 ± 0.017 | 0.860 ± 0.010 |
| 200 | 0.861 ± 0.015 | 0.643 ± 0.034 | 0.882 ± 0.011 |
| 400 | 0.890 ± 0.007 | 0.697 ± 0.007 | 0.910 ± 0.010 |
| 800 | 0.909 | 0.738 | 0.921 |

<p align="center">
  <img src="fig1_f1_vs_size.png" alt="Validation F1 versus number of training receipts" width="70%">
</p>

### From F1 to the KPI (test)

Mean ± standard deviation over 5 seeds; the 800-receipt rows are single runs. The summed-total error is the mean over seeds.

| Rule | Training receipts | micro F1 | found rate | exact rate | summed-total error |
|:---|---:|:---:|:---:|:---:|:---:|
| main rule | 50 | 0.763 ± 0.011 | 0.802 ± 0.040 | 0.756 ± 0.027 | -15.4% |
| main rule | 100 | 0.805 ± 0.010 | 0.827 ± 0.041 | 0.783 ± 0.033 | -14.5% |
| main rule | 200 | 0.844 ± 0.005 | 0.863 ± 0.035 | 0.834 ± 0.036 | -13.5% |
| main rule | 400 | 0.869 ± 0.005 | 0.861 ± 0.012 | 0.840 ± 0.005 | -13.8% |
| main rule | 800 | 0.879 | 0.853 | 0.842 | -13.2% |
| with fallback | 50 | 0.763 ± 0.011 | 0.994 ± 0.009 | 0.832 ± 0.025 | +0.2% |
| with fallback | 100 | 0.805 ± 0.010 | 0.989 ± 0.015 | 0.867 ± 0.016 | -0.9% |
| with fallback | 200 | 0.844 ± 0.005 | 0.996 ± 0.006 | 0.905 ± 0.026 | -2.5% |
| with fallback | 400 | 0.869 ± 0.005 | 0.989 ± 0.007 | 0.920 ± 0.009 | -1.7% |
| with fallback | 800 | 0.879 | 0.989 | 0.926 | -1.0% |

<p align="center">
  <img src="fig2_test_kpi.png" alt="Test exact total rate and summed-total error versus number of training receipts" width="95%">
</p>

> [!NOTE]
> Error bars show the variation caused by drawing different random training subsets. They do not capture the uncertainty that comes from the small evaluation sets (98 and 95 receipts; one receipt is about one percentage point).

### Reading the results

- **F1 improves with data, with diminishing returns.** Validation micro F1 rises from 0.786 to 0.909 and macro F1 from 0.479 to 0.738. The gap between micro and macro F1 shrinks from 0.31 to 0.17 but stays large: rare labels are the weakest, yet they gain the most from additional data.
- **A good F1 does not guarantee a good KPI.** With the main rule, the summed total is underestimated by 13 to 15% on the test split at every training size, and the found rate stays between 0.80 and 0.86. More training data does not fix this. On validation, the corresponding underestimate was 8 to 11%.
- **The loss comes from label ambiguity, not from unreadable amounts.** A small manual inspection of the five validation receipts without a predicted total (800 training receipts) showed that the correct amount was present but carried a neighbouring label (subtotal, cash, credit card, e-money or unit price) instead of `total.total_price`.
- **A simple fallback recovers most of the loss.** Across all training sizes, the exact-total rate rises by 7 to 8 points, the found rate reaches about 0.99, and the summed-total error falls between +0.2% and -2.5%.

## Limitations

- **Gold OCR and gold word set.** Words and boxes come from the annotations, and unlabelled background words are absent (`dontcare` is empty). Real OCR errors are not modelled, so absolute numbers are optimistic.
- **Frozen encoder, linear classifier.** There is no fine-tuning. The numbers are not comparable with published fine-tuned, entity-level results on CORD.
- **One dataset.** CORD v2 contains Indonesian receipts. The amount parser (including its decimal rule) is tied to the formats seen there and may not transfer to other locales or currencies.
- **Small evaluation sets.** 98 validation and 95 test receipts. The 800-receipt point is a single run.
- **Design of the fallback and the parser.** The fallback rule was designed after inspecting validation errors, so KPI figures with the fallback on the validation split are not reported. The amount parser was revised once after a first test run; therefore the test split is not a fully untouched hold-out for parsing choices. The class order of the fallback was fixed before the test run. The results of the first test run, which used a simpler parser, are kept in `test_results_v1_loose_parser.csv` for transparency.
- **Word-level F1.** `total price F1` counts every word labelled as total, including words such as "Total", not only the amount.

## Reproduce

```bash
git clone https://github.com/Sara-Mohseni1/cord-receipt-extraction-low-resource.git
cd cord-receipt-extraction-low-resource
pip install -r requirements.txt
jupyter lab
```

Open `cord_pipeline.ipynb` and run all cells from top to bottom.

- The first run downloads CORD v2 (about 2.3 GB) and `microsoft/layoutlmv3-base` (about 0.5 GB) from Hugging Face.
- Intermediate files (`cord_converted.pkl`, `emb_*.pkl`, `preds_val.pkl`) are created locally and are not included in the repository because of their size.
- On the laptop CPU used here, embedding extraction took about 4 to 5 minutes per 100 receipts (roughly 45 minutes for all 1,000 receipts). Training the classifier on 800 receipts took about 30 seconds.
- On Windows, a Hugging Face warning about symlinks is harmless.

Environment used: Python 3.13, transformers 5.24.0, datasets 5.2.0, scikit-learn 1.9.1, CPU only.

## Repository contents

| File | Description |
|---|---|
| `cord_pipeline.ipynb` | Full pipeline: data conversion, embeddings, experiments, KPI evaluation, figures |
| `f1_by_size.csv` | Validation F1 for every training size and seed |
| `test_results.csv` | Test results (found, exact, summed-total error) for both rules, final parser |
| `test_results_v1_loose_parser.csv` | First test run with a simpler amount parser, kept for transparency |
| `fig0_pipeline.png` | Pipeline diagram |
| `fig1_f1_vs_size.png` | Validation F1 versus training size |
| `fig2_test_kpi.png` | Test exact rate and summed-total error versus training size |
| `table1_validation_f1.png`, `table2_test_kpi.png` | Result tables as images |
| `requirements.txt` | Python dependencies |
| `banner.svg` | README banner |

## Citation and references

If you use this code or these results, please cite the repository:

```bibtex
@misc{mohseni2026f1tokpi,
  author       = {Mohseni, Sara},
  title        = {From F1 to KPI: Receipt Total Extraction in a Low-Resource Setting},
  year         = {2026},
  howpublished = {\url{https://github.com/Sara-Mohseni1/cord-receipt-extraction-low-resource}}
}
```

**References**

- S. Park, S. Shin, B. Lee, J. Lee, J. Surh, M. Seo, H. Lee. *CORD: A Consolidated Receipt Dataset for Post-OCR Parsing.* Document Intelligence Workshop at NeurIPS, 2019. Dataset: [naver-clova-ix/cord-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2), code: [clovaai/cord](https://github.com/clovaai/cord) (CC BY 4.0).
- Y. Huang, T. Lv, L. Cui, Y. Lu, F. Wei. *LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking.* ACM Multimedia, 2022. Model: [microsoft/layoutlmv3-base](https://huggingface.co/microsoft/layoutlmv3-base).

## Author

**Sara Mohseni**, Bachelor's student in Computer Engineering, Islamic Azad University of Qods.
GitHub: [@Sara-Mohseni1](https://github.com/Sara-Mohseni1)

## License

Code: MIT License (add a `LICENSE` file to the repository). The CORD dataset is distributed under CC BY 4.0 by its authors.
