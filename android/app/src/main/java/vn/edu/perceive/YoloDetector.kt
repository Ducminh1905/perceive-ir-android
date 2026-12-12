package vn.edu.perceive

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.io.File
import java.nio.FloatBuffer
import java.util.Locale
import vn.edu.perceive.eval.DetectionMetrics.Box

/** Ultralytics YOLOv8/v11 detect ONNX, nms=False, FP32 [1,3,640,640]. */
class YoloDetector @Throws(Exception::class) constructor(model: File) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val input: String

    init {
        session = OrtSession.SessionOptions().use { options ->
            options.setIntraOpNumThreads(minOf(4, Runtime.getRuntime().availableProcessors()))
            env.createSession(model.absolutePath, options)
        }
        input = session.inputNames.iterator().next()
        val shape = (session.inputInfo[input]!!.info as TensorInfo).shape
        if (!shape.contentEquals(longArrayOf(1, 3, SIZE.toLong(), SIZE.toLong()))) {
            session.close()
            throw IllegalArgumentException("YOLO cần FP32 input [1,3,640,640], export dynamic=False.")
        }
        val output = (session.outputInfo.values.iterator().next().info as TensorInfo).shape
        // Restrict to COCO detection. Segmentation, v5/objectness and embedded NMS differ.
        if (!output.contentEquals(longArrayOf(1, 84, 8400))) {
            session.close()
            throw IllegalArgumentException("Chỉ hỗ trợ YOLOv8/v11 COCO detection output [1,84,8400], nms=False.")
        }
    }

    @Throws(Exception::class)
    fun detect(image: Bitmap): List<Box> {
        val scale = minOf(SIZE / image.width.toFloat(), SIZE / image.height.toFloat())
        val rw = Math.round(image.width * scale)
        val rh = Math.round(image.height * scale)
        val dx = (SIZE - rw) / 2
        val dy = (SIZE - rh) / 2
        val letter = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(letter)
        canvas.drawColor(Color.rgb(114, 114, 114))
        canvas.drawBitmap(image, null, Rect(dx, dy, dx + rw, dy + rh), Paint(Paint.FILTER_BITMAP_FLAG))
        val rgb = IntArray(SIZE * SIZE)
        letter.getPixels(rgb, 0, SIZE, 0, 0, SIZE, SIZE)
        letter.recycle()
        val values = FloatArray(3 * SIZE * SIZE)
        for (p in rgb.indices) {
            values[p] = (rgb[p] shr 16 and 255) / 255f
            values[rgb.size + p] = (rgb[p] shr 8 and 255) / 255f
            values[2 * rgb.size + p] = (rgb[p] and 255) / 255f
        }
        val candidates = ArrayList<Box>()
        OnnxTensor.createTensor(env, FloatBuffer.wrap(values), longArrayOf(1, 3, SIZE.toLong(), SIZE.toLong())).use { tensor ->
            session.run(mapOf(input to tensor)).use { result ->
                @Suppress("UNCHECKED_CAST")
                val out = (result[0].value as Array<Array<FloatArray>>)[0]
                for (i in out[0].indices) {
                    var cls = 0
                    var score = out[4][i]
                    for (c in 1 until 80) if (out[4 + c][i] > score) {
                        cls = c
                        score = out[4 + c][i]
                    }
                    if (!java.lang.Float.isFinite(score) || score < CONFIDENCE || score > 1) continue
                    val left = clip((out[0][i] - out[2][i] / 2 - dx) / scale, image.width)
                    val top = clip((out[1][i] - out[3][i] / 2 - dy) / scale, image.height)
                    val right = clip((out[0][i] + out[2][i] / 2 - dx) / scale, image.width)
                    val bottom = clip((out[1][i] + out[3][i] / 2 - dy) / scale, image.height)
                    if (java.lang.Float.isFinite(left) && java.lang.Float.isFinite(top) &&
                        java.lang.Float.isFinite(right) && java.lang.Float.isFinite(bottom) && right > left && bottom > top
                    ) candidates.add(Box(cls, score, left, top, right, bottom))
                }
            }
        }
        candidates.sortWith { a, b -> java.lang.Float.compare(b.score, a.score) }
        val kept = ArrayList<Box>()
        for (box in candidates) {
            var suppress = false
            for (other in kept) if (box.classId == other.classId && iou(box, other) > NMS_IOU) {
                suppress = true
                break
            }
            if (!suppress) kept.add(box)
            if (kept.size == MAX_DETECTIONS) break
        }
        return kept
    }

    @Throws(OrtException::class)
    override fun close() = session.close()

    companion object {
        const val CONFIDENCE = 0.001f
        const val NMS_IOU = 0.7f
        const val MAX_DETECTIONS = 100
        private const val SIZE = 640

        private fun clip(x: Float, max: Int): Float = Math.max(0f, Math.min(max.toFloat(), x))

        private fun iou(a: Box, b: Box): Float {
            val area = Math.max(0f, Math.min(a.right, b.right) - Math.max(a.left, b.left)) *
                Math.max(0f, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top))
            return area / ((a.right - a.left) * (a.bottom - a.top) + (b.right - b.left) * (b.bottom - b.top) - area)
        }

        @JvmStatic
        fun overlay(source: Bitmap, boxes: List<Box>): Bitmap {
            val result = source.copy(Bitmap.Config.ARGB_8888, true)
            val canvas = Canvas(result)
            val paint = Paint(Paint.ANTI_ALIAS_FLAG)
            paint.strokeWidth = Math.max(2f, source.width / 250f)
            paint.textSize = Math.max(16f, source.width / 40f)
            for (box in boxes) if (box.score >= 0.25f) {
                paint.color = Color.rgb(0, 180, 110)
                paint.style = Paint.Style.STROKE
                canvas.drawRect(box.left, box.top, box.right, box.bottom, paint)
                paint.style = Paint.Style.FILL
                canvas.drawText(String.format(Locale.US, "class %d %.2f", box.classId, box.score), box.left, Math.max(paint.textSize, box.top), paint)
            }
            return result
        }
    }
}
