package vn.edu.perceive.eval

import java.util.Collections
import java.util.TreeMap

/** Confidence-ranked object detection AP, without Android dependencies. */
object DetectionMetrics {
    class Box(@JvmField val classId: Int, @JvmField val score: Float, @JvmField val left: Float,
              @JvmField val top: Float, @JvmField val right: Float, @JvmField val bottom: Float) {
        init {
            require(score.isFinite() && left.isFinite() && top.isFinite() && right.isFinite() &&
                bottom.isFinite() && right > left && bottom > top) {
                "Boxes require finite values and positive area"
            }
        }
    }

    class Sample(id: String?, groundTruth: List<Box>?, predictions: List<Box>?) {
        @JvmField val id: String
        @JvmField val groundTruth: List<Box>
        @JvmField val predictions: List<Box>

        init {
            require(id != null && groundTruth != null && predictions != null &&
                !(groundTruth as List<*>).contains(null) && !(predictions as List<*>).contains(null)) {
                "Sample fields and boxes must not be null"
            }
            this.id = id
            this.groundTruth = Collections.unmodifiableList(ArrayList(groundTruth))
            this.predictions = Collections.unmodifiableList(ArrayList(predictions))
        }
    }

    class Result internal constructor(@JvmField val map50: Double, @JvmField val map5095: Double,
                                      @JvmField val images: Int, @JvmField val groundTruths: Int)
    private class Prediction(val image: Int, val box: Box)

    @JvmStatic fun evaluate(samples: List<Sample>?): Result {
        require(samples != null && !(samples as List<*>).contains(null)) { "Samples must not be null" }
        val counts = TreeMap<Int, Int>()
        var total = 0
        for (sample in samples) for (box in sample.groundTruth) {
            counts[box.classId] = (counts[box.classId] ?: 0) + 1
            total++
        }
        if (total == 0) return Result(Double.NaN, Double.NaN, samples.size, 0)
        var sum50 = 0.0
        var sumAll = 0.0
        for ((classId, count) in counts) {
            val predictions = ArrayList<Prediction>()
            for ((i, sample) in samples.withIndex()) for (box in sample.predictions) {
                if (box.classId == classId) predictions.add(Prediction(i, box))
            }
            // Stable sorting preserves input order for equal confidence scores.
            predictions.sortWith { a, b -> java.lang.Float.compare(b.box.score, a.box.score) }
            for (t in 0 until 10) {
                val ap = averagePrecision(samples, predictions, classId, count, (50 + 5 * t) / 100.0)
                if (t == 0) sum50 += ap
                sumAll += ap
            }
        }
        return Result(sum50 / counts.size, sumAll / (counts.size * 10.0), samples.size, total)
    }

    private fun averagePrecision(samples: List<Sample>, predictions: List<Prediction>, classId: Int,
                                 groundTruths: Int, threshold: Double): Double {
        val matched = Array(samples.size) { BooleanArray(samples[it].groundTruth.size) }
        val precision = DoubleArray(predictions.size)
        val recall = DoubleArray(predictions.size)
        var tp = 0
        for ((i, prediction) in predictions.withIndex()) {
            val truth = samples[prediction.image].groundTruth
            var best = -1
            var bestIou = threshold
            for (j in truth.indices) {
                if (!matched[prediction.image][j] && truth[j].classId == classId) {
                    val iou = iou(prediction.box, truth[j])
                    if (iou >= bestIou && (best < 0 || iou > bestIou)) {
                        bestIou = iou
                        best = j
                    }
                }
            }
            if (best >= 0) { matched[prediction.image][best] = true; tp++ }
            precision[i] = tp.toDouble() / (i + 1)
            recall[i] = tp.toDouble() / groundTruths
        }
        var sum = 0.0
        for (r in 0..100) {
            var max = 0.0
            for (i in predictions.indices) if (recall[i] >= r / 100.0) max = maxOf(max, precision[i])
            sum += max
        }
        return sum / 101.0
    }

    private fun iou(a: Box, b: Box): Double {
        val width = maxOf(0.0, minOf(a.right, b.right).toDouble() - maxOf(a.left, b.left))
        val height = maxOf(0.0, minOf(a.bottom, b.bottom).toDouble() - maxOf(a.top, b.top))
        val intersection = width * height
        val areaA = (a.right.toDouble() - a.left) * (a.bottom.toDouble() - a.top)
        val areaB = (b.right.toDouble() - b.left) * (b.bottom.toDouble() - b.top)
        return intersection / (areaA + areaB - intersection)
    }
}
