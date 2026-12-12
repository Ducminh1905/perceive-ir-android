package vn.edu.perceive

import android.content.ContentResolver
import android.graphics.Bitmap
import android.net.Uri
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.util.Date
import java.util.Locale
import vn.edu.perceive.eval.DetectionMetrics
import vn.edu.perceive.eval.DetectionMetrics.Box
import vn.edu.perceive.eval.DetectionMetrics.Sample

object Benchmark {
    @JvmField val TASKS = arrayOf("denoise", "dehaze", "derain", "deblur", "lowlight")
    fun interface Progress { fun update(message: String) }

    @JvmStatic fun run(cr: ContentResolver, tree: Uri, restorer: Restorer, yolo: YoloDetector,
                       dir: File, modelInfo: JSONObject, progress: Progress): String {
        val root = FilesIO.root(tree)
        val manifest = JSONObject(FilesIO.text(cr, FilesIO.resolve(cr, root, "dataset.json")))
        if (manifest.getInt("schema_version") != 1 || manifest.getString("class_names") != "coco80")
            throw IOException("dataset.json cần schema_version=1, class_names=coco80")
        val items = manifest.getJSONArray("samples")
        if (items.length() == 0) throw IOException("Bộ test rỗng")
        val ids = HashSet<String>()
        val images = ArrayList<Uri>()
        val annotations = ArrayList<Uri>()
        for (i in 0 until items.length()) {
            val item = items.getJSONObject(i)
            val id = item.getString("id")
            if (!id.matches(Regex("[A-Za-z0-9_-]{1,80}")) || !ids.add(id)) throw IOException("ID phải duy nhất và chỉ chứa chữ, số, _ hoặc -")
            if (item.getString("degradation") !in TASKS) throw IOException("Loại suy thoái không hợp lệ")
            images.add(FilesIO.resolve(cr, root, item.getString("image")))
            annotations.add(FilesIO.resolve(cr, root, item.getString("labels")))
        }
        val before = TASKS.associateWith { ArrayList<Sample>() }
        val after = TASKS.associateWith { ArrayList<Sample>() }
        val records = JSONArray()
        for (i in 0 until items.length()) {
            if (Thread.currentThread().isInterrupted) throw InterruptedException("Đã dừng benchmark")
            val item = items.getJSONObject(i)
            val id = item.getString("id")
            val task = item.getString("degradation")
            val prefix = "${i + 1}/${items.length()} · $task · $id"
            progress.update("$prefix · đọc ảnh")
            val low = FilesIO.bitmap(cr, images[i])
            var restored: Bitmap? = null
            try {
                val gt = FilesIO.labels(FilesIO.text(cr, annotations[i]), low.width, low.height)
                var start = System.nanoTime()
                val result = restorer.restore(low) { done, total -> progress.update("$prefix · khôi phục $done/$total") }
                restored = result
                val restoreMs = (System.nanoTime() - start) / 1e6
                progress.update("$prefix · YOLO trước/sau")
                start = System.nanoTime()
                val b = yolo.detect(low)
                val beforeMs = (System.nanoTime() - start) / 1e6
                start = System.nanoTime()
                val a = yolo.detect(result)
                val afterMs = (System.nanoTime() - start) / 1e6
                before.getValue(task).add(Sample(id, gt, b))
                after.getValue(task).add(Sample(id, gt, a))
                val imageDir = File(dir, id)
                if (!imageDir.mkdirs()) throw IOException("Không tạo được thư mục kết quả")
                FilesIO.png(low, File(imageDir, "input.png"))
                FilesIO.png(result, File(imageDir, "restored.png"))
                val overlayB = YoloDetector.overlay(low, b)
                try { FilesIO.png(overlayB, File(imageDir, "before_detection.png")) } finally { overlayB.recycle() }
                val overlayA = YoloDetector.overlay(result, a)
                try { FilesIO.png(overlayA, File(imageDir, "after_detection.png")) } finally { overlayA.recycle() }
                records.put(JSONObject().put("id", id).put("degradation", task).put("width", low.width).put("height", low.height)
                    .put("restore_ms", restoreMs).put("yolo_before_ms", beforeMs).put("yolo_after_ms", afterMs)
                    .put("ground_truth", boxes(gt)).put("before", boxes(b)).put("after", boxes(a)))
            } finally { low.recycle(); restored?.recycle() }
        }
        val groups = JSONObject()
        val summary = StringBuilder("Kết quả benchmark (AP %)\n")
        val allB = ArrayList<Sample>()
        val allA = ArrayList<Sample>()
        for (task in TASKS) {
            val b = DetectionMetrics.evaluate(before.getValue(task))
            val a = DetectionMetrics.evaluate(after.getValue(task))
            groups.put(task, comparison(b, a))
            summary.append(line(task, b, a))
            allB.addAll(before.getValue(task)); allA.addAll(after.getValue(task))
        }
        val b = DetectionMetrics.evaluate(allB)
        val a = DetectionMetrics.evaluate(allA)
        summary.append(line("Tổng (pooled)", b, a))
        summary.append("N/A = không có đối tượng ground truth. Δ là điểm phần trăm; không đảm bảo khôi phục sẽ tăng AP.\n")
        val report = JSONObject().put("schema_version", 1).put("created_at", Date().toString())
            .put("device", android.os.Build.MANUFACTURER + " " + android.os.Build.MODEL).put("android_sdk", android.os.Build.VERSION.SDK_INT)
            .put("models", modelInfo).put("protocol", "bbox AP 101-point, IoU .50:.05:.95, classes with GT; no COCO crowd/area rules")
            .put("confidence", YoloDetector.CONFIDENCE).put("nms_iou", YoloDetector.NMS_IOU).put("max_detections", YoloDetector.MAX_DETECTIONS)
            .put("restoration", "RGB 0..1 NCHW, 256 tile, stride 224, reflect padding, weighted overlap; no resize")
            .put("dataset", manifest).put("per_degradation", groups).put("overall", comparison(b, a)).put("samples", records)
        write(File(dir, "report.json"), report.toString(2))
        write(File(dir, "summary.txt"), summary.toString())
        return summary.toString()
    }

    private fun line(name: String, b: DetectionMetrics.Result, a: DetectionMetrics.Result): String =
        String.format(Locale.US, "%s · %d ảnh, %d GT\n  AP50 %s → %s (Δ %s)\n  AP50:95 %s → %s (Δ %s)\n", name, b.images, b.groundTruths, pct(b.map50), pct(a.map50), pct(a.map50 - b.map50), pct(b.map5095), pct(a.map5095), pct(a.map5095 - b.map5095))
    private fun pct(v: Double) = if (v.isNaN()) "N/A" else String.format(Locale.US, "%.2f", v * 100)
    private fun number(d: Double): Any = if (d.isFinite()) d else JSONObject.NULL
    private fun comparison(b: DetectionMetrics.Result, a: DetectionMetrics.Result): JSONObject =
        JSONObject().put("images", b.images).put("ground_truths", b.groundTruths)
            .put("before", JSONObject().put("map50", number(b.map50)).put("map5095", number(b.map5095)))
            .put("after", JSONObject().put("map50", number(a.map50)).put("map5095", number(a.map5095)))
            .put("delta", JSONObject().put("map50", number(a.map50 - b.map50)).put("map5095", number(a.map5095 - b.map5095)))
    private fun boxes(boxes: List<Box>): JSONArray {
        val out = JSONArray()
        for (b in boxes) out.put(JSONObject().put("class_id", b.classId).put("score", b.score)
            .put("xyxy", JSONArray(doubleArrayOf(b.left.toDouble(), b.top.toDouble(), b.right.toDouble(), b.bottom.toDouble()))))
        return out
    }
    @JvmStatic fun write(file: File, value: String) { file.outputStream().bufferedWriter(Charsets.UTF_8).use { it.write(value) } }
}
