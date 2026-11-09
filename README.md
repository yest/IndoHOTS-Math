# IndoHOTS-Math

IndoHOTS-Math is a benchmark for classifying Indonesian elementary mathematics questions by the thinking skills they require. It contains **1,778 unique questions** for Grades 1–6. The researcher labeled all questions. Six teachers independently labeled the questions for their respective grades, then worked with the researcher to resolve disagreements.

## Dataset

The [final dataset](IndoHOTS_Math.csv) is a UTF-8 CSV with one question per record.

| Column | Description |
| --- | --- |
| `Soal` | Question text in Indonesian |
| `HOTS` | Final cognitive label. C4 = Analyzing (593), C5 = Evaluating (595), C6 = Creating (590). |
| `Kelas` | Elementary school grade, from 1 to 6 |

## Experiment files

| File | Contents |
| --- | --- |
| [IndoHOTS.ipynb](IndoHOTS.ipynb) | Colab notebook for training and evaluating Naive Bayes, SVM, logistic regression, IndoBERT, and IndoLEM. |
| [IndoHOTS_Experiment.zip](IndoHOTS_Experiment.zip) | Notebook input with the final dataset, question-family assignments, fixed splits, and preparation records. |
| [analyze_grouped_results.py](analyze_grouped_results.py) | Script that verifies saved predictions and recomputes the statistics reported in the paper. |
| [IndoHOTS_Grouped_Results_20261029T031313Z_260960.zip](IndoHOTS_Grouped_Results_20261029T031313Z_260960.zip) | Archived run used in the paper, including per-question predictions, metrics, validation logs, and environment details. |

The benchmark uses the following fixed splits. Related questions identified as belonging to the same family stay in the same partition within each scenario.

| Scenario | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Global (Grades 1–6 in each partition) | 1,243 | 178 | 357 |
| Transfer from Grades 1–5 to Grade 6 | 1,183 | 296 | 298 |

In the transfer scenario, a Grade 5 question that shares a family with a Grade 6 test question is excluded from train and validation. It remains in the final dataset and the global scenario.

## Run the benchmark in Google Colab

1. Open `IndoHOTS.ipynb` in [Google Colab](https://colab.research.google.com/) and select a GPU runtime. The reported runs used an NVIDIA Tesla T4.
2. Run the cells in order. When the notebook requests input, upload `IndoHOTS_Experiment.zip` as a ZIP file. The notebook checks the input files against their recorded checksums and loads the fixed splits.
3. The notebook evaluates all five models in both scenarios using seeds **42, 43, and 44**. It downloads a timestamped results ZIP after the runs finish.
4. To analyze a new run, pass its results ZIP to the script in the next section in place of the archived filename.

The reported runs used Python 3.13.16, PyTorch 2.11.0+cu130, Transformers 4.46.3, Datasets 4.8.5, Accelerate 1.15.0, and scikit-learn 1.6.1. The archive records the environment in `environment.json`.

## Recompute the reported results from saved predictions

This step can run on a CPU. From the repository root, with the analysis script and the archived results ZIP in the same directory, run the following commands.

```bash
python -m pip install numpy==2.1.3 pandas==2.2.3 scikit-learn==1.6.1
python analyze_grouped_results.py IndoHOTS_Grouped_Results_20261029T031313Z_260960.zip analysis
```

The script writes these files to `analysis/`.

| Output | Description |
| --- | --- |
| `recomputed_summary.csv` | Mean and sample standard deviation of accuracy, macro-precision, macro-recall, and macro-F1 across the three seeds. |
| `per_label_summary.csv` and `per_grade_summary.csv` | F1 by cognitive label and accuracy by grade, averaged across seeds. |
| `seed42_global_errors.csv` | Error counts on the global test set for seed 42. |
| `paired_family_sign_flip_42.csv` | Results of 42 paired accuracy comparisons at the question-family level, with Holm correction. |
| `verification_report.json` | Verification results for the dataset, splits, saved predictions, and checkpoint logs. |

As a check, the archived run gives global mean macro-F1 scores of **0.96419** for IndoBERT and **0.96414** for IndoLEM. IndoLEM gives a mean macro-F1 of **0.95107** in the Grade 6 transfer scenario.
