# Assignment 3: Machine Learning Pipeline using Spark MLlib

**Title:** Healthcare Disease Prediction Using Apache Spark MLlib

| File | Purpose |
|---|---|
| `data/diabetes.csv` | Pima Indians Diabetes Dataset: 768 patients, 8 features, `Outcome` (1 = diabetic) |
| `diabetes_mllib.py` | Complete Spark MLlib implementation |
| `output/assignment3_output.txt` | Full output of the run |
| `output/performance_comparison.csv` | Performance comparison table |
| `output/new_patient_predictions.csv` | Predictions for new patient records |
| `output/best_model/` | Saved best `PipelineModel`. Reload with `PipelineModel.load(...)` |
| `output/screenshots/` | Spark UI: jobs, ML training DAG, evaluation DAG, stages, SQL |

```bash
pip install pyspark      # Spark 4.x, needs Java 17+
spark-submit diabetes_mllib.py
```
**Dataset source:** originally from the National Institute of Diabetes and Digestive and Kidney Diseases; distributed via the UCI ML Repository and Kaggle (https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database). The copy used here was downloaded from https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv.

## Task 3: Pre-processing

**Missing / invalid values.** The CSV has **no nulls**. But a value of 0 is physiologically impossible for five of the measurements, and in this dataset 0 means "not recorded":

| Glucose | BloodPressure | SkinThickness | Insulin | BMI |
|---|---|---|---|---|
| 5 | 35 | 227 | 374 | 11 |

**Handling.** These zeros are turned into `null` and filled with the **column median** by an MLlib `Imputer`. The median is robust to the heavy skew in Insulin and SkinThickness. The imputer is a pipeline stage, so the medians are learned **from the training set only** and no information leaks from the test set. `Pregnancies = 0` is a valid value and is left alone.

**Features / target.**
* Features: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age
* Target: `Outcome`. 500 non-diabetic, 268 diabetic (35% positive, so the classes are imbalanced)

**MLlib format.** MLlib estimators expect a numeric `label` column (double) and a single `features` column of type `Vector`. `VectorAssembler` builds that vector.

## Task 4: Pipeline
```
Imputer(median) → VectorAssembler → StandardScaler(mean 0, std 1) → Classifier → Evaluator
```
```python
Pipeline(stages=[imputer, assembler, scaler, clf]).fit(train)
```
The same three preprocessing stages are reused in front of each classifier, so all models see identical inputs. `StandardScaler` matters for Logistic Regression, which is sensitive to scale. The tree models don't need it, but it doesn't affect them either.

## Tasks 5–8: Models and results
Split: `randomSplit([0.8, 0.2], seed=42)`, giving **645 training / 123 test** rows.
Models: `LogisticRegression(regParam=0.01)`, `DecisionTreeClassifier(maxDepth=5)`, `RandomForestClassifier(numTrees=100, maxDepth=6)`.

### Performance comparison (test set; Precision / Recall / F1 for the diabetic class)

| Model | Accuracy | Precision | Recall | F1 | AUC | **5-fold CV F1** |
|---|---|---|---|---|---|---|
| **Logistic Regression** | 0.7967 | **0.7812** | 0.5814 | 0.6667 | **0.8640** | **0.6269** |
| Decision Tree | **0.8049** | 0.6939 | **0.7907** | **0.7391** | 0.8265 | 0.6041 |
| Random Forest | 0.7805 | 0.7500 | 0.5581 | 0.6400 | 0.8506 | 0.6226 |

Confusion matrices (rows = actual 0/1, columns = predicted 0/1):

| Logistic Regression | Decision Tree | Random Forest |
|---|---|---|
| 73 / 7 <br> 18 / 25 | 65 / 15 <br> 9 / 34 | 72 / 8 <br> 19 / 24 |

## Task 9: Best model: **Logistic Regression**

* **Metric choice.** With only 35% diabetics, accuracy alone is misleading: a model that always says "non-diabetic" would still score 65%. F1 for the diabetic class balances *recall* (catching diabetics) against *precision* (avoiding false alarms).
* **Why not the Decision Tree?** On this one 80/20 split it had the best accuracy, recall and F1. But that test set has only 123 rows, so one split is noisy. A **5-fold cross-validation** check on all 768 rows put the Decision Tree **last** (F1 0.604). Its good test score was largely luck of the split, which is typical of a single, high-variance tree.
* **Logistic Regression** has the best cross-validated F1 (0.627), the best AUC (0.864, so it ranks patients by risk best) and the best precision. Random Forest is a very close second (CV F1 0.623). Logistic Regression is also the easiest to explain to clinicians, through its coefficients.

**What drives the predictions.** Both models agree:

| Rank | Random Forest importance | Logistic Regression coefficient (standardised) |
|---|---|---|
| 1 | Glucose 0.347 | Glucose +0.99 |
| 2 | BMI 0.155 | BMI +0.60 |
| 3 | Age 0.148 | Pregnancies +0.36 |
| 4 | DiabetesPedigreeFunction 0.103 | DiabetesPedigreeFunction +0.31 |

Plasma glucose is by far the strongest predictor, followed by BMI and age/family history. This matches the clinical understanding of type 2 diabetes risk.

## Task 10: Predictions for new patients (best model)

| Patient | Glucose | BMI | Age | P(diabetes) | Prediction |
|---|---|---|---|---|---|
| P-001 | 89 | 28.1 | 21 | 0.048 | Non-diabetic |
| P-002 | 183 | 23.3 | 32 | 0.733 | **Diabetic** |
| P-003 | 137 | 43.1 | 33 | 0.876 | **Diabetic** |
| P-004 | 110 | 25.5 | 25 | 0.102 | Non-diabetic |
| P-005 | 168 | 38.0 | 34 | 0.868 | **Diabetic** |
| P-006 | 120 | 34.5 | 45 | 0.329 | Non-diabetic |

P-002 and P-005 had missing SkinThickness/Insulin (entered as 0). The saved pipeline imputed them automatically, which is the benefit of putting preprocessing inside the pipeline. P-006 is the borderline case: the Decision Tree says 0.60 and Logistic Regression says 0.33, so in practice this patient should get a follow-up test rather than a firm label.

### Brief interpretation
All three models reach about 78–80% accuracy and an AUC of 0.83–0.86, in line with published results on this dataset. The main weakness is **recall**: Logistic Regression and Random Forest miss about 42% of diabetics at the default 0.5 threshold. For screening, a missed diabetic costs more than a false alarm. So in deployment the decision threshold should be lowered (e.g. to 0.3–0.35, as P-006 shows), trading some precision for higher recall.

## Task 11: How Spark MLlib supports distributed ML

* **DataFrames as the data layer.** Training data is a partitioned DataFrame, so a dataset of 768 rows or 768 million rows uses the same code. Each executor holds and processes its own partitions in memory (`train.cache()`).
* **Distributed transformers.** `Imputer`, `VectorAssembler` and `StandardScaler` are row-wise or aggregate operations. They run in parallel on every partition. Fitting the Imputer or Scaler is a single distributed aggregation (medians, mean/std).
* **Distributed training algorithms.**
  * *Logistic Regression* uses L-BFGS. Each iteration, every executor computes the loss and gradient on its partitions, and these are combined with `treeAggregate` and sent to the driver to update the weights. In the Spark UI this shows up as a long series of `treeAggregate at RDDLossFunction.scala` jobs, one per iteration.
  * *Decision Tree / Random Forest* bin each feature, then for every tree level each executor computes split statistics (histograms) for its rows. These are merged with `collectAsMap at RandomForest.scala` to choose the best splits. All 100 Random Forest trees grow level by level in parallel. The screenshot `02_dag_random_forest_training_job89.png` shows one such job: a map stage computing split statistics (`mapPartitions at RandomForest.scala:730`, 84.9 KiB shuffle write), a shuffle, then a `reduceByKey → collectAsMap` stage that merges them. Each stage shows 1 task here only because the 23 KB CSV fits in a single partition. On a large dataset there would be one task per partition across the cluster.
* **Distributed evaluation.** `MulticlassClassificationEvaluator` and `BinaryClassificationEvaluator` compute confusion counts and ROC curves as distributed aggregations (`05_dag_auc_evaluation_job50.png`).
* **Pipelines and tuning.** `Pipeline` bundles every step into one reproducible `PipelineModel` that can be saved and reloaded. `CrossValidator` (used here for 5-fold CV) can train folds in parallel (`parallelism=2`).
* **Fault tolerance and scale-out.** As with any Spark job, lost partitions are recomputed from lineage, and the same script runs on a YARN or Kubernetes cluster by changing only `--master`.

In this run Spark launched **435 jobs** for the training, evaluation and cross-validation (`01_spark_ui_jobs.png`). That is a sign of how much iterative, distributed computation MLlib does behind a few lines of `fit()` and `evaluate()`.
