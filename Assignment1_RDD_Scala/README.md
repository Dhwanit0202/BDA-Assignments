# Assignment 1: Scala Programming and Distributed Data Processing using RDDs

**Title:** Student Academic Performance Analysis Using Apache Spark RDDs

| File | Purpose |
|---|---|
| `src/main/scala/StudentAnalysis.scala` | Complete Scala application (all 7 tasks) |
| `build.sbt` | sbt build definition |
| `data/students.csv` | The 20 student records used (same data as the `Student` objects in code) |
| `output/assignment1_output.txt` | Full console output of the run |
| `output/screenshots/` | Spark UI: jobs, DAGs, stages, executors |

## How to run

```bash
# Option A: sbt
sbt run

# Option B: compile + spark-submit
sbt package
spark-submit --class StudentAnalysis --master "local[4]" target/scala-2.13/studentanalysisrdd_2.13-1.0.jar
```
While the job runs, the Spark UI is at http://localhost:4040.
Tested with Spark 4.3.0, Scala 2.13.18, Java 21.

---

## Task 1: Entity class
```scala
case class Student(studentId: Int, name: String, department: String, semester: Int, marks: Double)
```
A Scala **case class** gives immutable fields, `equals/hashCode`, pattern matching and automatic serialisation, so Spark can ship `Student` objects to executors.

## Task 2: Collection → RDD
20 `Student` objects are created in a `Seq` and distributed with `sc.parallelize(students, 4)`. That gives an RDD with **4 partitions** of 5 records each.

## Task 3: Results

| Operation | RDD API used | Result |
|---|---|---|
| Display all records | `collect()` | 20 records printed |
| Marks > 75 | `filter(_.marks > 75)` | **12 of 20** students |
| Students per department | `map(s => (dept,1)).reduceByKey(_+_)` | AIDS 5, CSE 5, ECE 4, CIVIL 3, ME 3 |
| Average marks | `map(_.marks).reduce(_+_) / count()` | **77.48** (also checked with `mean()`) |
| Average per department | `reduceByKey` on `(sum, count)` pairs | AIDS 86.50, ECE 80.75, CSE 79.20, ME 68.33, CIVIL 64.33 |
| Highest marks | `reduce((a,b) => if (a.marks >= b.marks) a else b)` | **Ishita Gupta (108, AIDS) – 95.5** |

## Task 4: Transformations vs Actions

| | Transformations | Actions |
|---|---|---|
| Returns | A new RDD | A value to the driver (or writes output) |
| Executes? | No. Only recorded in the lineage (lazy) | Yes. Submits a Spark job |
| Used here | `map`, `filter`, `reduceByKey`, `mapValues`, `sortBy`, `sortByKey`, `mapPartitionsWithIndex` | `collect`, `count`, `reduce`, `take`, `takeOrdered`, `mean` |

What the program shows: defining `map()` and `filter()` took ~5 ms and returned `MapPartitionsRDD` objects, and **no job appeared in the Spark UI**. Calling `take(3)` and `count()` submitted jobs 15 and 16.

There are also two kinds of transformation:
* **Narrow** (`map`, `filter`): each output partition needs one input partition, so there is no data movement.
* **Wide** (`reduceByKey`, `sortByKey`): records with the same key must meet, so Spark does a **shuffle**.

## Task 5: Lazy evaluation
An accumulator counts how many rows the first `map` actually processes:
```
After defining 4 transformations + reduceByKey -> rows evaluated = 0
After calling collect() (an action)       -> rows evaluated = 20
```
Spark records the plan as a lineage graph and runs it only when an action needs a result. This lets Spark:
* pipeline the `map → filter → map → filter` chain in one pass over each partition
* skip work that is never used
* rebuild lost partitions from the lineage (fault tolerance) instead of replicating data

## Task 6: DAG
`toDebugString` for the lazy pipeline:
```
(4) lazyPipelineRDD ShuffledRDD[30] at reduceByKey
 +-(4) MapPartitionsRDD[29] at filter
    |  MapPartitionsRDD[28] at map
    |  MapPartitionsRDD[27] at filter
    |  MapPartitionsRDD[26] at map
    |  studentRDD ParallelCollectionRDD[0] at parallelize
```
**Spark UI, Job 17** (`output/screenshots/02_dag_lazy_pipeline_job17.png`):

![DAG job 17](output/screenshots/02_dag_lazy_pipeline_job17.png)

* **Stage 24**: `parallelize → map → filter → map → filter`. All narrow, so the DAG scheduler fuses them into one stage. 4 tasks, one per partition.
* **Stage 25**: `reduceByKey`. The shuffle boundary (the `+-` in `toDebugString`) starts a new stage. Stage 24 writes 379 B of shuffle data and Stage 25 reads it.

**Job 7** (department count + `sortByKey`) shows **Stage 9 as "skipped"** (`03_dag_dept_count_job7.png`). Its shuffle output had already been computed by the earlier `sortByKey` sampling job, so Spark reused the shuffle files instead of recomputing them.

## Task 7: How Spark distributes the work

```
            Driver (main(), SparkContext, DAGScheduler, TaskScheduler)
                 │  1. action called → job
                 │  2. DAG split into stages at shuffle boundaries
                 │  3. each stage → one task per partition
     ┌───────────┼───────────┐
 Executor 1   Executor 2   Executor N     (Cluster Manager: YARN / K8s / Standalone allocates them)
 task p0,p1   task p2      task p3 ...    each task runs the pipelined narrow ops on its partition
     └──── shuffle write ──┴──── shuffle read ────┘ → next stage
```
1. The **driver** runs `main()`. The `SparkContext` connects to a **cluster manager**, which launches **executors** (JVMs with CPU cores and memory) on worker nodes.
2. The RDD is split into **partitions**. Here there are 4: `p0 = 101–105`, `p1 = 106–110`, `p2 = 111–115`, `p3 = 116–120` (printed by `mapPartitionsWithIndex`).
3. On an action, the **DAGScheduler** builds stages and the **TaskScheduler** sends one **task per partition** to free executor cores. It prefers data locality, i.e. a node that already holds the partition.
4. At a shuffle, map-side tasks write partitioned output to local disk. Reduce-side tasks fetch their key range over the network. `reduceByKey` also combines values map-side first, which cuts network traffic.
5. Results return to the driver (`collect`, `reduce`) or are written to storage. If an executor fails, its tasks are re-run elsewhere using the lineage.

In this run the master is `local[4]`: one JVM with 4 worker threads standing in for 4 executor cores. The same code runs unchanged on a real cluster with `--master yarn` or `spark://host:7077`.
