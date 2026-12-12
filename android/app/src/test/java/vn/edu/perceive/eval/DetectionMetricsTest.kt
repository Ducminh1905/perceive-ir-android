package vn.edu.perceive.eval

import org.junit.Assert.*
import org.junit.Test

class DetectionMetricsTest {
    private val eps = 1e-9
    private fun box(cls: Int, score: Float, right: Float) = DetectionMetrics.Box(cls, score, 0f, 0f, right, 10f)
    private fun boxes(vararg boxes: DetectionMetrics.Box) = boxes.toList()
    private fun sample(id: String, gt: List<DetectionMetrics.Box>, predictions: List<DetectionMetrics.Box>) = DetectionMetrics.Sample(id, gt, predictions)
    private fun evaluate(vararg samples: DetectionMetrics.Sample) = DetectionMetrics.evaluate(samples.toList())

    @Test fun perfectAndClassAveraging() {
        val result = evaluate(sample("a", boxes(box(0, 1f, 10f), box(1, 1f, 10f)), boxes(box(0, .9f, 10f), box(1, .8f, 10f))))
        assertEquals(1.0, result.map50, eps); assertEquals(1.0, result.map5095, eps)
        assertEquals(1, result.images); assertEquals(2, result.groundTruths)
    }
    @Test fun duplicatesCountAsFalsePositivesAndRankingMatters() {
        val result = evaluate(sample("a", boxes(box(0, 1f, 10f)), boxes(box(0, .9f, 10f), box(0, .8f, 10f))),
            sample("b", boxes(box(0, 1f, 10f)), boxes(box(0, .7f, 10f))))
        assertEquals((51.0 + 50.0 * 2 / 3) / 101, result.map50, eps)
        assertEquals(result.map50, result.map5095, eps)
    }
    @Test fun missingAndWrongClassPredictions() {
        var result = evaluate(sample("a", boxes(box(0, 1f, 10f), box(1, 1f, 10f)), boxes(box(0, .9f, 10f), box(2, .8f, 10f))))
        assertEquals(.5, result.map50, eps); assertEquals(.5, result.map5095, eps)
        result = evaluate(sample("a", boxes(box(0, 1f, 10f)), boxes(box(1, .9f, 10f))))
        assertEquals(0.0, result.map50, eps)
    }
    @Test fun neverMatchesAcrossImagesEvenWithSameId() {
        val result = evaluate(sample("same", boxes(box(0, 1f, 10f)), boxes()), sample("same", boxes(), boxes(box(0, .9f, 10f))))
        assertEquals(0.0, result.map50, eps); assertEquals(0.0, result.map5095, eps); assertEquals(2, result.images)
    }
    @Test fun thresholdsIncludeExactIouBoundary() {
        val result = evaluate(sample("a", boxes(box(0, 1f, 10f)), boxes(box(0, .9f, 5f))))
        assertEquals(1.0, result.map50, eps); assertEquals(.1, result.map5095, eps)
    }
    @Test fun noGroundTruthReturnsNan() {
        val result = evaluate(sample("a", boxes(), boxes(box(7, .9f, 10f))))
        assertTrue(result.map50.isNaN()); assertTrue(result.map5095.isNaN())
        assertEquals(1, result.images); assertEquals(0, result.groundTruths)
        assertTrue(DetectionMetrics.evaluate(emptyList()).map50.isNaN())
    }
    @Test fun invalidBoxesAreRejected() {
        for (value in floatArrayOf(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)) {
            try { box(0, value, 10f); fail("Non-finite score accepted") } catch (_: IllegalArgumentException) { }
            try { box(0, 1f, value); fail("Non-finite coordinate accepted") } catch (_: IllegalArgumentException) { }
        }
        try { box(0, 1f, 0f); fail("Zero-area box accepted") } catch (_: IllegalArgumentException) { }
    }
}
