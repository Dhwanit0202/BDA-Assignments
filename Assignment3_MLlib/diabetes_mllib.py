"""
ASSIGNMENT 3: Machine Learning Pipeline using Spark MLlib
Title : Healthcare Disease Prediction Using Apache Spark MLlib
Data  : Pima Indians Diabetes Dataset (768 patients, 8 features, binary Outcome)

Run   : spark-submit diabetes_mllib.py        (or: python diabetes_mllib.py)
Hold the Spark UI open for screenshots:  python diabetes_mllib.py --hold 300
"""
import sys
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml.feature import Imputer, VectorAssembler, StandardScaler
from pyspark.ml.classification import (LogisticRegression, DecisionTreeClassifier,
                                       RandomForestClassifier)
from pyspark.ml.evaluation import (MulticlassClassificationEvaluator,
                                   BinaryClassificationEvaluator)

DATA = "data/diabetes.csv"
SEED = 42


def section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


spark = (SparkSession.builder
         .appName("Assignment3-Diabetes-MLlib")
         .master("local[4]")
         .config("spark.sql.shuffle.partitions", "8")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

# ---------------------------------------------------------------------------
# Task 2: Load dataset into a Spark DataFrame
# ---------------------------------------------------------------------------
section("TASK 2: LOAD DATASET")
df = spark.read.csv(DATA, header=True, inferSchema=True)
df.printSchema()
print(f"Rows: {df.count()}  Columns: {len(df.columns)}")
df.show(5)
df.describe().show(truncate=False)

# ---------------------------------------------------------------------------
# Task 3: Pre-processing
# ---------------------------------------------------------------------------
section("TASK 3a: MISSING / INVALID VALUES")
print("Null values per column:")
df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).show()

# A value of 0 is physiologically impossible for these five measurements,
# so in this dataset 0 is a placeholder for "not recorded".
ZERO_INVALID = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
print("Zero (= missing) values in medical columns:")
df.select([F.sum((F.col(c) == 0).cast("int")).alias(c) for c in ZERO_INVALID]).show()

section("TASK 3b: HANDLE MISSING VALUES")
# Replace impossible zeros by null; the Imputer stage in the pipeline then fills
# them with the column MEDIAN (robust to the heavy skew of Insulin/SkinThickness).
for c in ZERO_INVALID:
    df = df.withColumn(c, F.when(F.col(c) == 0, None).otherwise(F.col(c)).cast("double"))
print("After converting 0 -> null:")
df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in ZERO_INVALID]).show()
print("Strategy: median imputation inside the ML pipeline (fit on TRAINING data only,")
print("so no information from the test set leaks into preprocessing).")

section("TASK 3c: FEATURES AND TARGET")
LABEL = "Outcome"
FEATURES = [c for c in df.columns if c != LABEL]
print("Input features :", FEATURES)
print("Target class   :", LABEL, "(1 = diabetic, 0 = non-diabetic)")
df.groupBy(LABEL).count().orderBy(LABEL).show()
df = df.withColumn("label", F.col(LABEL).cast("double"))

# ---------------------------------------------------------------------------
# Task 6: Train / test split
# ---------------------------------------------------------------------------
section("TASK 6: TRAIN / TEST SPLIT (80 / 20)")
train, test = df.randomSplit([0.8, 0.2], seed=SEED)
train.cache(); test.cache()
print(f"Training rows: {train.count()}   Testing rows: {test.count()}")

# ---------------------------------------------------------------------------
# Task 3d + 4: Pipeline stages  (MLlib format = 'features' vector + 'label')
# ---------------------------------------------------------------------------
imputed_cols = [f"{c}_imp" if c in ZERO_INVALID else c for c in FEATURES]
imputer = Imputer(strategy="median", inputCols=ZERO_INVALID,
                  outputCols=[f"{c}_imp" for c in ZERO_INVALID])
assembler = VectorAssembler(inputCols=imputed_cols, outputCol="raw_features")
scaler = StandardScaler(inputCol="raw_features", outputCol="features",
                        withMean=True, withStd=True)

section("TASK 3d: DATA IN SPARK MLlib FORMAT (label + features vector)")
prep = Pipeline(stages=[imputer, assembler, scaler]).fit(train)
prep.transform(train).select("label", "raw_features", "features").show(5, truncate=60)

# ---------------------------------------------------------------------------
# Task 5 + 7: Three classifiers, each in its own full pipeline
# ---------------------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(maxIter=100, regParam=0.01),
    "Decision Tree":       DecisionTreeClassifier(maxDepth=5, seed=SEED),
    "Random Forest":       RandomForestClassifier(numTrees=100, maxDepth=6, seed=SEED),
}

acc_e  = MulticlassClassificationEvaluator(metricName="accuracy")
prec_e = MulticlassClassificationEvaluator(metricName="precisionByLabel", metricLabel=1.0)
rec_e  = MulticlassClassificationEvaluator(metricName="recallByLabel", metricLabel=1.0)
f1_e   = MulticlassClassificationEvaluator(metricName="fMeasureByLabel", metricLabel=1.0)
wf1_e  = MulticlassClassificationEvaluator(metricName="f1")
auc_e  = BinaryClassificationEvaluator(metricName="areaUnderROC")

results, fitted = [], {}
section("TASK 7: TRAIN AND EVALUATE")
for name, clf in models.items():
    pipe = Pipeline(stages=[imputer, assembler, scaler, clf])
    t0 = time.time()
    model = pipe.fit(train)
    train_s = time.time() - t0
    pred = model.transform(test).cache()
    row = {
        "Model": name,
        "Accuracy": acc_e.evaluate(pred),
        "Precision": prec_e.evaluate(pred),
        "Recall": rec_e.evaluate(pred),
        "F1": f1_e.evaluate(pred),
        "Weighted F1": wf1_e.evaluate(pred),
        "AUC": auc_e.evaluate(pred),
        "Train s": train_s,
    }
    results.append(row); fitted[name] = model
    print(f"\n--- {name} --- (trained in {train_s:.2f}s)")
    print("Confusion matrix (rows = actual, cols = predicted):")
    cm = pred.groupBy("label").pivot("prediction", [0.0, 1.0]).count().fillna(0).orderBy("label")
    cm = cm.withColumnRenamed("0.0", "pred_0").withColumnRenamed("1.0", "pred_1")
    cm.show()

# ---------------------------------------------------------------------------
# Task 8: Comparison table
# ---------------------------------------------------------------------------
section("TASK 8: PERFORMANCE COMPARISON (test set; Precision/Recall/F1 for class 1 = diabetic)")
hdr = f"{'Model':<22}{'Accuracy':>9}{'Precision':>10}{'Recall':>8}{'F1':>8}{'W-F1':>8}{'AUC':>8}"
print(hdr); print("-" * len(hdr))
for r in results:
    print(f"{r['Model']:<22}{r['Accuracy']:>9.4f}{r['Precision']:>10.4f}{r['Recall']:>8.4f}"
          f"{r['F1']:>8.4f}{r['Weighted F1']:>8.4f}{r['AUC']:>8.4f}")
with open("output/performance_comparison.csv", "w") as f:
    f.write("Model,Accuracy,Precision,Recall,F1,WeightedF1,AUC\n")
    for r in results:
        f.write(f"{r['Model']},{r['Accuracy']:.4f},{r['Precision']:.4f},{r['Recall']:.4f},"
                f"{r['F1']:.4f},{r['Weighted F1']:.4f},{r['AUC']:.4f}\n")
print("(saved to output/performance_comparison.csv)")

# Robustness check: one 123-row test split is noisy, so also run 5-fold CV
section("TASK 8b: 5-FOLD CROSS-VALIDATED F1 (robustness check on all 768 rows)")
cv_f1 = {}
for name, clf in models.items():
    cv = CrossValidator(estimator=Pipeline(stages=[imputer, assembler, scaler, clf]),
                        estimatorParamMaps=ParamGridBuilder().build(),
                        evaluator=f1_e, numFolds=5, seed=SEED, parallelism=2)
    cv_f1[name] = cv.fit(df).avgMetrics[0]
    print(f"  {name:<22} mean F1 (class 1) = {cv_f1[name]:.4f}")
for r in results:
    r["CV F1"] = cv_f1[r["Model"]]
with open("output/performance_comparison.csv", "w") as f:
    f.write("Model,Accuracy,Precision,Recall,F1,WeightedF1,AUC,CV5_F1\n")
    for r in results:
        f.write(f"{r['Model']},{r['Accuracy']:.4f},{r['Precision']:.4f},{r['Recall']:.4f},"
                f"{r['F1']:.4f},{r['Weighted F1']:.4f},{r['AUC']:.4f},{r['CV F1']:.4f}\n")

# ---------------------------------------------------------------------------
# Task 9: Best model
# ---------------------------------------------------------------------------
section("TASK 9: BEST-PERFORMING MODEL")
best = max(results, key=lambda r: (round(r["CV F1"], 4), r["AUC"]))
best_name = best["Model"]
split_best = max(results, key=lambda r: r["F1"])["Model"]
print(f"Best model: {best_name}")
print(f"  Test set : Accuracy {best['Accuracy']:.4f} | Precision {best['Precision']:.4f} | "
      f"Recall {best['Recall']:.4f} | F1 {best['F1']:.4f} | AUC {best['AUC']:.4f}")
print(f"  5-fold CV: F1 {best['CV F1']:.4f}")
print("Selection rule: highest 5-fold cross-validated F1 for the diabetic class (AUC as")
print("tie-break). F1 is used instead of accuracy because only ~35% of patients are")
print("diabetic, so accuracy alone can hide missed diabetics.")
if split_best != best_name:
    print(f"Note: on the single 80/20 split, {split_best} had the highest F1, but in 5-fold CV")
    print(f"it scored lowest -> its test-split result was largely luck of that one split")
    print(f"(only ~123 test rows). Cross-validation is the more reliable basis for choosing.")

rf = fitted["Random Forest"].stages[-1]
imp = sorted(zip(imputed_cols, rf.featureImportances.toArray()), key=lambda x: -x[1])
print("\nRandom Forest feature importances:")
for c, v in imp:
    print(f"  {c.replace('_imp', ''):<26}{v:.4f}  {'#' * int(v * 100)}")
lr = fitted["Logistic Regression"].stages[-1]
print("\nLogistic Regression coefficients (on standardised features):")
for c, v in sorted(zip(imputed_cols, lr.coefficients.toArray()), key=lambda x: -abs(x[1])):
    print(f"  {c.replace('_imp', ''):<26}{v:+.4f}")

fitted[best_name].write().overwrite().save("output/best_model")
print("\nBest pipeline model saved to output/best_model/")

# ---------------------------------------------------------------------------
# Task 10: Predict new patient records
# ---------------------------------------------------------------------------
section("TASK 10: PREDICTIONS FOR NEW PATIENT RECORDS")
new_patients = spark.createDataFrame([
    ("P-001", 1, 89.0, 66.0, 23.0, 94.0, 28.1, 0.167, 21),
    ("P-002", 8, 183.0, 64.0, 0.0, 0.0, 23.3, 0.672, 32),     # 0 = not recorded
    ("P-003", 0, 137.0, 40.0, 35.0, 168.0, 43.1, 2.288, 33),
    ("P-004", 3, 110.0, 76.0, 20.0, 100.0, 25.5, 0.300, 25),
    ("P-005", 10, 168.0, 74.0, 0.0, 0.0, 38.0, 0.537, 34),
    ("P-006", 2, 120.0, 70.0, 30.0, 135.0, 34.5, 0.450, 45),
], ["PatientID"] + FEATURES)
for c in ZERO_INVALID:   # same cleaning rule as training data
    new_patients = new_patients.withColumn(
        c, F.when(F.col(c) == 0, None).otherwise(F.col(c)).cast("double"))

out = (fitted[best_name].transform(new_patients)
       .withColumn("P(diabetes)", F.round(vector_to_array("probability")[1], 3))
       .withColumn("Prediction", F.when(F.col("prediction") == 1, "Diabetic")
                   .otherwise("Non-diabetic")))
out.select("PatientID", "Glucose", "BMI", "Age", "P(diabetes)", "Prediction").show(truncate=False)

print("Same patients, all three models (probability of diabetes):")
cmp = new_patients.select("PatientID")
for name, m in fitted.items():
    cmp = cmp.join(m.transform(new_patients)
                   .select("PatientID", F.round(vector_to_array("probability")[1], 3).alias(name)),
                   "PatientID")
cmp.orderBy("PatientID").show(truncate=False)
import csv
rows = out.select("PatientID", *FEATURES, "P(diabetes)", "Prediction").collect()
with open("output/new_patient_predictions.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["PatientID", *FEATURES, "P(diabetes)", "Prediction"])
    w.writerows([list(r) for r in rows])
print("(saved to output/new_patient_predictions.csv)")

section("DISTRIBUTED EXECUTION INFO")
print(f"Master: {spark.sparkContext.master} | default parallelism: "
      f"{spark.sparkContext.defaultParallelism} | train partitions: {train.rdd.getNumPartitions()}")

if "--hold" in sys.argv:
    secs = int(sys.argv[sys.argv.index("--hold") + 1])
    print(f"Holding Spark UI at {spark.sparkContext.uiWebUrl} for {secs}s ...")
    time.sleep(secs)
spark.stop()
