/*
 * ASSIGNMENT 1: Scala Programming and Distributed Data Processing using RDDs
 * Title   : Student Academic Performance Analysis Using Apache Spark RDDs
 *
 * Run (sbt)        : sbt run
 * Run (spark-shell): spark-shell -i src/main/scala/StudentAnalysis.scala   (then the script calls main)
 * Spark UI         : http://localhost:4040 while the job is running
 */

import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.rdd.RDD

// ---------------------------------------------------------------------------
// Task 1: Entity class Student
// ---------------------------------------------------------------------------
case class Student(
    studentId: Int,
    name: String,
    department: String,
    semester: Int,
    marks: Double
)

object StudentAnalysis {

  def section(title: String): Unit = {
    println()
    println("=" * 78)
    println(title)
    println("=" * 78)
  }

  def main(args: Array[String]): Unit = {

    // Re-use an existing SparkContext (spark-shell) or create one (sbt / spark-submit)
    val conf = new SparkConf()
      .setAppName("Assignment1-StudentAnalysis-RDD")
      .setIfMissing("spark.master", "local[*]")
    val sc = SparkContext.getOrCreate(conf)
    sc.setLogLevel("WARN")

    // -------------------------------------------------------------------------
    // Task 2: Create multiple Student objects and convert into an RDD
    // -------------------------------------------------------------------------
    val students = Seq(
      Student(101, "Aarav Sharma",   "CSE",  3, 88.5),
      Student(102, "Diya Patel",     "ECE",  3, 72.0),
      Student(103, "Rohan Verma",    "ME",   5, 65.5),
      Student(104, "Ananya Iyer",    "CSE",  5, 91.0),
      Student(105, "Kabir Singh",    "AIDS", 1, 79.5),
      Student(106, "Meera Nair",     "ECE",  5, 84.0),
      Student(107, "Arjun Reddy",    "ME",   3, 58.0),
      Student(108, "Ishita Gupta",   "AIDS", 3, 95.5),
      Student(109, "Vihaan Joshi",   "CSE",  1, 69.0),
      Student(110, "Saanvi Kulkarni","CIVIL",3, 76.5),
      Student(111, "Aditya Mehta",   "AIDS", 1, 82.0),
      Student(112, "Priya Menon",    "CIVIL",5, 61.5),
      Student(113, "Krishna Das",    "ECE",  1, 74.5),
      Student(114, "Neha Chauhan",   "CSE",  3, 77.0),
      Student(115, "Rahul Bansal",   "ME",   1, 81.5),
      Student(116, "Tanvi Rao",      "AIDS", 5, 89.0),
      Student(117, "Siddharth Jain", "CIVIL",1, 55.0),
      Student(118, "Pooja Mishra",   "ECE",  3, 92.5),
      Student(119, "Yash Agarwal",   "CSE",  5, 70.5),
      Student(120, "Riya Kapoor",    "AIDS", 3, 86.5)
    )

    // parallelize() distributes the local collection into 4 partitions
    val studentRDD: RDD[Student] = sc.parallelize(students, numSlices = 4)
    studentRDD.setName("studentRDD")

    section("TASK 2: RDD CREATED")
    println(s"RDD name          : ${studentRDD.name}")
    println(s"Number of records : ${studentRDD.count()}")
    println(s"Partitions        : ${studentRDD.getNumPartitions}")

    // -------------------------------------------------------------------------
    // Task 3: RDD operations
    // -------------------------------------------------------------------------

    // 3a. Display all student records  (collect() is an ACTION)
    section("TASK 3a: ALL STUDENT RECORDS")
    println(f"${"ID"}%-5s ${"Name"}%-17s ${"Dept"}%-6s ${"Sem"}%-4s ${"Marks"}%6s")
    println("-" * 42)
    studentRDD.collect().foreach { s =>
      println(f"${s.studentId}%-5d ${s.name}%-17s ${s.department}%-6s ${s.semester}%-4d ${s.marks}%6.1f")
    }

    // 3b. Students who scored more than 75 marks  (filter = TRANSFORMATION)
    section("TASK 3b: STUDENTS WITH MARKS > 75")
    val above75 = studentRDD.filter(_.marks > 75).setName("above75RDD")
    above75.sortBy(-_.marks).collect().foreach { s =>
      println(f"${s.studentId}%-5d ${s.name}%-17s ${s.department}%-6s ${s.marks}%6.1f")
    }
    println(s"Count: ${above75.count()} of ${studentRDD.count()} students")

    // 3c. Total number of students in each department  (map + reduceByKey)
    section("TASK 3c: NUMBER OF STUDENTS PER DEPARTMENT")
    val deptCount = studentRDD
      .map(s => (s.department, 1))
      .reduceByKey(_ + _)
      .setName("deptCountRDD")
    deptCount.sortByKey().collect().foreach { case (d, c) => println(f"$d%-6s : $c") }

    // 3d. Average marks of students (overall and per department)
    section("TASK 3d: AVERAGE MARKS")
    val totalMarks = studentRDD.map(_.marks).reduce(_ + _)
    val overallAvg = totalMarks / studentRDD.count()
    println(f"Overall average marks : $overallAvg%.2f")
    println(f"(cross-check with mean(): ${studentRDD.map(_.marks).mean()}%.2f)")
    println("\nAverage marks per department:")
    val deptAvg = studentRDD
      .map(s => (s.department, (s.marks, 1)))
      .reduceByKey((a: (Double, Int), b: (Double, Int)) => (a._1 + b._1, a._2 + b._2))
      .mapValues { case (sum, cnt) => sum / cnt }
    deptAvg.sortBy(-_._2).collect().foreach { case (d, a) => println(f"  $d%-6s : $a%.2f") }

    // 3e. Student with the highest marks  (reduce = ACTION)
    section("TASK 3e: STUDENT WITH THE HIGHEST MARKS")
    val topper = studentRDD.reduce((a, b) => if (a.marks >= b.marks) a else b)
    println(s"Topper : ${topper.name} (ID ${topper.studentId}, ${topper.department}, " +
      s"Sem ${topper.semester}) with ${topper.marks} marks")
    println("Top 3 (takeOrdered): ")
    studentRDD.takeOrdered(3)(Ordering.by[Student, Double](-_.marks))
      .foreach(s => println(s"  ${s.name} - ${s.marks}"))

    // -------------------------------------------------------------------------
    // Task 4: Transformations vs Actions
    // -------------------------------------------------------------------------
    section("TASK 4: TRANSFORMATIONS vs ACTIONS")
    val t0 = System.nanoTime()
    val namesUpper = studentRDD.map(s => s.name.toUpperCase)    // transformation
    val cseOnly    = studentRDD.filter(_.department == "CSE")   // transformation
    val t1 = System.nanoTime()
    println(f"Defining map() and filter() took ${(t1 - t0) / 1e6}%.3f ms -> returned RDD objects, NO job ran")
    println(s"  namesUpper type : ${namesUpper.getClass.getSimpleName}")
    println(s"  cseOnly type    : ${cseOnly.getClass.getSimpleName}")
    val t2 = System.nanoTime()
    val firstThree = namesUpper.take(3)                           // action
    val cseCount   = cseOnly.count()                              // action
    val t3 = System.nanoTime()
    println(f"Calling take() and count() took ${(t3 - t2) / 1e6}%.3f ms -> Spark jobs were submitted")
    println(s"  take(3)  -> ${firstThree.mkString(", ")}")
    println(s"  count()  -> $cseCount CSE students")
    println(
      """
        |Transformations used : map, filter, reduceByKey, mapValues, sortBy, sortByKey
        |                       (lazy, return a NEW RDD, build lineage)
        |Actions used         : collect, count, reduce, take, takeOrdered, mean, foreach
        |                       (trigger a job, return a value to the driver)""".stripMargin)

    // -------------------------------------------------------------------------
    // Task 5: Multiple transformations + lazy evaluation
    // -------------------------------------------------------------------------
    section("TASK 5: LAZY EVALUATION")
    val evalCounter = sc.longAccumulator("rowsEvaluated")
    val pipeline = studentRDD
      .map { s => evalCounter.add(1); s }                         // side-effect counter
      .filter(_.semester >= 3)
      .map(s => (s.department, s.marks))
      .filter(_._2 > 70)
      .reduceByKey((a: Double, b: Double) => math.max(a, b))
      .setName("lazyPipelineRDD")
    println(s"After defining 4 transformations + reduceByKey -> rows evaluated = ${evalCounter.value}")
    println("(0 means Spark has not executed anything yet; it only recorded the lineage)")
    val result = pipeline.collect()
    println(s"After calling collect() (an action)       -> rows evaluated = ${evalCounter.value}")
    println("Result (dept -> max marks for sem>=3 and marks>70):")
    result.sortBy(_._1).foreach { case (d, m) => println(s"  $d -> $m") }

    // -------------------------------------------------------------------------
    // Task 6: Examine the DAG / lineage
    // -------------------------------------------------------------------------
    section("TASK 6: RDD LINEAGE (toDebugString)")
    println("Lineage of lazyPipelineRDD (indentation '+-' marks a shuffle / new stage):")
    println(pipeline.toDebugString)
    println("\nLineage of deptCountRDD:")
    println(deptCount.toDebugString)
    println(
      """
        |Reading the DAG: the narrow transformations (map, filter, map, filter) are pipelined
        |into Stage 0 (ShuffleMapStage). reduceByKey needs all values for a key, so it causes a
        |shuffle -> Stage 1 (ResultStage). Open the Spark UI -> Jobs -> 'DAG Visualization'
        |to see the same two-stage graph.""".stripMargin)

    section("TASK 7: HOW THIS JOB IS DISTRIBUTED")
    println(s"Master            : ${sc.master}")
    println(s"Default parallel. : ${sc.defaultParallelism}")
    println(s"studentRDD parts  : ${studentRDD.getNumPartitions} -> 4 tasks per stage")
    println("Records per partition:")
    studentRDD.mapPartitionsWithIndex { (idx, it) =>
      Iterator((idx, it.map(_.studentId).toList))
    }.collect().foreach { case (i, ids) => println(s"  partition $i -> ${ids.mkString(", ")}") }
    println("See README.md for the full driver/executor/task explanation.")

    // Keep UI alive for screenshots when requested: pass "--hold <seconds>"
    val holdIdx = args.indexOf("--hold")
    if (holdIdx >= 0 && args.length > holdIdx + 1) {
      println(s"\nHolding Spark UI open at ${sc.uiWebUrl.getOrElse("n/a")} for ${args(holdIdx + 1)} s ...")
      Thread.sleep(args(holdIdx + 1).toLong * 1000)
    }
  }
}
