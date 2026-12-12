package vn.edu.perceive

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import org.json.JSONObject
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.security.MessageDigest
import java.util.Locale
import java.util.UUID

data class AppState(
    val status: String = "Sẵn sàng. Nhập model ONNX để bắt đầu.",
    val models: String = "Chưa nhập model",
    val busy: Boolean = false,
    val before: Bitmap? = null,
    val after: Bitmap? = null,
    val hasResults: Boolean = false
)

class AppViewModel(application: Application) : AndroidViewModel(application) {
    private val context = application.applicationContext
    private val preferences = context.getSharedPreferences("perceive", 0)
    private var modelDir: File? = preferences.getString("models", null)?.let(::File)
    private var lastRun: File? = preferences.getString("lastRun", null)?.let(::File)
        ?.takeIf { File(it, "summary.txt").isFile }
    private val _state = kotlinx.coroutines.flow.MutableStateFlow(AppState())
    val state: kotlinx.coroutines.flow.StateFlow<AppState> = _state

    init { refresh() }

    private fun refresh() {
        val dir = modelDir
        val description = if (dir == null) "Chưa nhập model" else
            "Perceive-IR: ${if (File(dir, "perceive_ir_256.onnx").isFile) "có" else "thiếu"} · YOLO: ${if (File(dir, "yolo11n.onnx").isFile) "có" else "thiếu"}"
        _state.value = _state.value.copy(models = description, hasResults = lastRun != null)
    }

    private fun progress(message: String) { _state.value = _state.value.copy(status = message) }

    private fun runJob(block: () -> String) {
        if (_state.value.busy) return
        _state.value = _state.value.copy(busy = true)
        viewModelScope.launch {
            val result = try {
                kotlinx.coroutines.runInterruptible(Dispatchers.IO) { block() }
            } catch (e: kotlinx.coroutines.CancellationException) {
                throw e
            } catch (e: OutOfMemoryError) {
                "Thiếu RAM. Không có kết quả hoàn tất."
            } catch (e: Exception) {
                "Không hoàn tất: ${e.javaClass.simpleName}: ${e.message}"
            }
            _state.value = _state.value.copy(status = result, busy = false)
            refresh()
        }
    }

    fun importModels(tree: Uri) = runJob {
        val destination = File(context.filesDir, "models-${UUID.randomUUID()}")
        if (!destination.mkdirs()) throw IOException("Không tạo được thư mục model")
        val cr = context.contentResolver
        val files = FilesIO.children(cr, FilesIO.root(tree))
        if (!files.containsKey("perceive_ir_256.onnx")) throw IOException("Thiếu perceive_ir_256.onnx")
        for ((name, uri) in files) {
            if (!name.matches(Regex("[A-Za-z0-9_.-]+")) || name == "." || name == "..") throw IOException("Tên file không an toàn: $name")
            progress("Đang nhập $name...")
            FilesIO.open(cr, uri).use { input -> FileOutputStream(File(destination, name)).use { FilesIO.copy(input, it) } }
        }
        progress("Kiểm tra model...")
        Restorer(File(destination, "perceive_ir_256.onnx")).use { }
        File(destination, "yolo11n.onnx").takeIf { it.isFile }?.let { YoloDetector(it).use { _ -> } }
        modelDir = destination
        preferences.edit().putString("models", destination.absolutePath).apply()
        "Đã nhập model."
    }

    private fun requireModels(yolo: Boolean): File {
        val dir = modelDir ?: throw IOException("Nhập model trước")
        if (!File(dir, "perceive_ir_256.onnx").isFile || (yolo && !File(dir, "yolo11n.onnx").isFile))
            throw IOException("Thiếu model Perceive-IR hoặc YOLO cần thiết")
        return dir
    }

    private fun newRun(): File {
        val root = context.getExternalFilesDir("runs") ?: throw IOException("Không có bộ nhớ lưu kết quả")
        return File(root, "run-${UUID.randomUUID()}").also { if (!it.mkdirs()) throw IOException("Không tạo được lượt chạy") }
    }

    private fun complete(dir: File) {
        if (Thread.currentThread().isInterrupted) throw InterruptedException("Đã dừng")
        lastRun = dir
        preferences.edit().putString("lastRun", dir.absolutePath).apply()
    }

    fun restore(uri: Uri) = runJob {
        val dir = requireModels(false)
        progress("Đọc ảnh và nạp Perceive-IR...")
        val low = FilesIO.bitmap(context.contentResolver, uri)
        var restored: Bitmap? = null
        try {
            val start = System.nanoTime()
            restored = Restorer(File(dir, "perceive_ir_256.onnx")).use { r ->
                r.restore(low) { done, total -> progress("Khôi phục ô $done/$total") }
            }
            val seconds = (System.nanoTime() - start) / 1e9
            val run = newRun()
            FilesIO.png(low, File(run, "input.png"))
            FilesIO.png(restored, File(run, "restored.png"))
            val yolo = File(dir, "yolo11n.onnx")
            val (before, after) = if (yolo.isFile) {
                progress("Chạy YOLO trước/sau...")
                YoloDetector(yolo).use { detector ->
                    YoloDetector.overlay(low, detector.detect(low)) to YoloDetector.overlay(restored, detector.detect(restored))
                }.also { (a, b) -> FilesIO.png(a, File(run, "before_detection.png")); FilesIO.png(b, File(run, "after_detection.png")) }
            } else low.copy(Bitmap.Config.ARGB_8888, false) to restored.copy(Bitmap.Config.ARGB_8888, false)
            val summary = String.format(Locale.US, "Hoàn tất %dx%d · %.1f giây (gồm nạp model).\nKhông tính mAP cho ảnh đơn không có ground truth.", low.width, low.height, seconds)
            Benchmark.write(File(run, "summary.txt"), summary)
            Benchmark.write(File(run, "models.json"), modelInfo(dir).toString(2))
            complete(run)
            _state.value = _state.value.copy(before = before, after = after)
            summary
        } finally {
            low.recycle()
            restored?.recycle()
        }
    }

    fun benchmark(tree: Uri) = runJob {
        val dir = requireModels(true)
        val run = newRun()
        progress("Đang nạp model và kiểm tra bộ test...")
        val info = modelInfo(dir)
        Restorer(File(dir, "perceive_ir_256.onnx")).use { restorer ->
            YoloDetector(File(dir, "yolo11n.onnx")).use { yolo ->
                val summary = Benchmark.run(context.contentResolver, tree, restorer, yolo, run, info) { progress(it) }
                complete(run)
                _state.value = _state.value.copy(before = null, after = null)
                "$summary\nĐã lưu ${run.name}. Xuất ZIP để lấy báo cáo và ảnh."
            }
        }
    }

    fun export(uri: Uri) = runJob {
        val run = lastRun ?: throw IOException("Chưa có kết quả hoàn tất")
        progress("Đang xuất ZIP...")
        val output = context.contentResolver.openOutputStream(uri, "w") ?: throw IOException("Không mở được file đích")
        FilesIO.zip(run, output)
        "Đã xuất ảnh và báo cáo ZIP."
    }

    private fun modelInfo(dir: File): JSONObject {
        val result = JSONObject()
        for (file in (dir.listFiles() ?: throw IOException("Không đọc được model")).sortedBy { it.name }) {
            progress("SHA-256: ${file.name}")
            val digest = MessageDigest.getInstance("SHA-256")
            FileInputStream(file).use { input ->
                val bytes = ByteArray(65536)
                while (true) { val n = input.read(bytes); if (n == -1) break; digest.update(bytes, 0, n) }
            }
            val hash = digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) }
            result.put(file.name, JSONObject().put("bytes", file.length()).put("sha256", hash))
        }
        return result
    }
}
