name := "StudentAnalysisRDD"
version := "1.0"
scalaVersion := "2.13.18"

// Tested with Apache Spark 4.3.0 (Scala 2.13, Java 17/21)
libraryDependencies += "org.apache.spark" %% "spark-core" % "4.3.0"

// Spark needs these on Java 17+ when started from sbt
fork := true
javaOptions ++= Seq(
  "--add-opens=java.base/java.lang=ALL-UNNAMED",
  "--add-opens=java.base/java.nio=ALL-UNNAMED",
  "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED",
  "--add-opens=java.base/java.util=ALL-UNNAMED"
)
