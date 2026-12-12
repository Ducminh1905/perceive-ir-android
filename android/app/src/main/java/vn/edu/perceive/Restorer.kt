package vn.edu.perceive

import android.graphics.Bitmap
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.ceil

/** Fixed NCHW RGB [0,1], matching work/export_onnx.py. */
class Restorer @Throws(Exception::class) constructor(model: File) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val input: String

    init {
        session = OrtSession.SessionOptions().use { options ->
            options.setIntraOpNumThreads(minOf(4, Runtime.getRuntime().availableProcessors()))
            env.createSession(model.absolutePath, options)
        }
        input = session.inputNames.iterator().next()
        val inputInfo = session.inputInfo[input]!!.info as TensorInfo
        val outputInfo = session.outputInfo.values.firstOrNull()?.info as? TensorInfo
        val expected = longArrayOf(1, 3, TILE.toLong(), TILE.toLong())
        if (!inputInfo.shape.contentEquals(expected) || inputInfo.type != OnnxJavaType.FLOAT ||
            outputInfo == null || !outputInfo.shape.contentEquals(expected) || outputInfo.type != OnnxJavaType.FLOAT) {
            session.close()
            throw IllegalArgumentException("Perceive-IR cần input/output FP32 [1,3,256,256].")
        }
    }

    fun interface Progress {
        fun update(done: Int, total: Int)
    }

    @Throws(Exception::class)
    fun restore(source: Bitmap, progress: Progress): Bitmap {
        val w = source.width
        val h = source.height
        val pixels = IntArray(w * h)
        source.getPixels(pixels, 0, w, 0, 0, w, h)
        val sums = FloatArray(w * h * 3)
        val weights = FloatArray(w * h)
        val nx = maxOf(1, ceil((w - TILE) / STEP.toDouble()).toInt() + 1)
        val ny = maxOf(1, ceil((h - TILE) / STEP.toDouble()).toInt() + 1)
        var done = 0
        for (iy in 0 until ny) for (ix in 0 until nx) {
            if (Thread.currentThread().isInterrupted) throw InterruptedException("Đã dừng")
            val x0 = minOf(ix * STEP, maxOf(0, w - TILE))
            val y0 = minOf(iy * STEP, maxOf(0, h - TILE))
            val data = FloatArray(3 * TILE * TILE)
            for (y in 0 until TILE) for (x in 0 until TILE) {
                val rgb = pixels[reflect(y0 + y, h) * w + reflect(x0 + x, w)]
                val p = y * TILE + x
                data[p] = (rgb shr 16 and 255) / 255f
                data[TILE * TILE + p] = (rgb shr 8 and 255) / 255f
                data[2 * TILE * TILE + p] = (rgb and 255) / 255f
            }
            OnnxTensor.createTensor(env, FloatBuffer.wrap(data), longArrayOf(1, 3, TILE.toLong(), TILE.toLong())).use { tensor ->
                session.run(mapOf(input to tensor)).use { result ->
                    @Suppress("UNCHECKED_CAST")
                    val out = result[0].value as Array<Array<Array<FloatArray>>>
                    if (out.size != 1 || out[0].size != 3 || out[0][0].size != TILE || out[0][0][0].size != TILE) {
                        throw IllegalArgumentException("Output restoration không phải [1,3,256,256].")
                    }
                    for (y in 0 until minOf(TILE, h - y0)) for (x in 0 until minOf(TILE, w - x0)) {
                        val p = (y0 + y) * w + x0 + x
                        val weight = (minOf(x + 1, TILE - x, 16) * minOf(y + 1, TILE - y, 16)).toFloat()
                        weights[p] += weight
                        for (c in 0 until 3) {
                            val value = out[0][c][y][x]
                            if (!java.lang.Float.isFinite(value)) throw IllegalStateException("Model trả về NaN/Infinity.")
                            sums[c * w * h + p] += value * weight
                        }
                    }
                }
            }
            progress.update(++done, nx * ny)
        }
        for (p in pixels.indices) {
            val r = channel(sums[p] / weights[p])
            val g = channel(sums[w * h + p] / weights[p])
            val b = channel(sums[2 * w * h + p] / weights[p])
            pixels[p] = (0xff000000.toInt() or (r shl 16) or (g shl 8) or b)
        }
        return Bitmap.createBitmap(pixels, w, h, Bitmap.Config.ARGB_8888)
    }

    @Throws(OrtException::class)
    override fun close() = session.close()

    private companion object {
        const val TILE = 256
        const val STEP = 224

        fun channel(x: Float): Int = Math.round(Math.max(0f, Math.min(1f, x)) * 255)

        fun reflect(x: Int, size: Int): Int {
            if (size == 1) return 0
            val p = x % (2 * size - 2)
            return if (p < size) p else 2 * size - 2 - p
        }
    }
}
