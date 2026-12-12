package vn.edu.perceive

import android.content.ContentResolver
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.provider.DocumentsContract
import android.provider.OpenableColumns
import java.io.*
import java.util.TreeMap
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import vn.edu.perceive.eval.DetectionMetrics.Box

object FilesIO {
    @JvmStatic fun name(cr: ContentResolver, uri: Uri): String {
        cr.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null).use { c ->
            if (c != null && c.moveToFirst()) return c.getString(0)
        }
        throw IOException("Không đọc được tên file")
    }

    @JvmStatic fun children(cr: ContentResolver, folder: Uri): Map<String, Uri> {
        val id = DocumentsContract.getDocumentId(folder)
        val children = DocumentsContract.buildChildDocumentsUriUsingTree(folder, id)
        val result = TreeMap<String, Uri>()
        cr.query(children, arrayOf(DocumentsContract.Document.COLUMN_DOCUMENT_ID, DocumentsContract.Document.COLUMN_DISPLAY_NAME), null, null, null).use { c ->
            if (c == null) throw IOException("Không đọc được thư mục")
            while (c.moveToNext()) result[c.getString(1)] = DocumentsContract.buildDocumentUriUsingTree(folder, c.getString(0))
        }
        return result
    }

    @JvmStatic fun root(tree: Uri): Uri = DocumentsContract.buildDocumentUriUsingTree(tree, DocumentsContract.getTreeDocumentId(tree))

    @JvmStatic fun resolve(cr: ContentResolver, root: Uri, path: String): Uri {
        var current = root
        for (part in path.split('/')) {
            if (part.isEmpty() || part == "." || part == ".." || part.contains('\\')) throw IOException("Đường dẫn không hợp lệ: $path")
            current = children(cr, current)[part] ?: throw IOException("Thiếu file: $path")
        }
        return current
    }

    @JvmStatic fun open(cr: ContentResolver, uri: Uri): InputStream =
        cr.openInputStream(uri) ?: throw IOException("Không mở được $uri")

    @JvmStatic fun text(cr: ContentResolver, uri: Uri): String {
        open(cr, uri).use { input ->
            val out = ByteArrayOutputStream()
            val buf = ByteArray(8192)
            while (true) {
                val n = input.read(buf)
                if (n == -1) break
                if (out.size() + n > 8 * 1024 * 1024) throw IOException("File văn bản lớn hơn 8 MB")
                out.write(buf, 0, n)
            }
            return out.toString(Charsets.UTF_8.name())
        }
    }

    @JvmStatic fun bitmap(cr: ContentResolver, uri: Uri): Bitmap {
        val options = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        open(cr, uri).use { BitmapFactory.decodeStream(it, null, options) }
        // No silent downsampling: coordinates and test protocol must stay reproducible.
        if (options.outWidth <= 0 || options.outHeight <= 0 || options.outWidth.toLong() * options.outHeight > 4_000_000)
            throw IOException("Ảnh không hợp lệ hoặc lớn hơn 4 megapixel. Chuẩn bị ảnh test nhỏ hơn; app không tự resize.")
        options.inJustDecodeBounds = false
        options.inPreferredConfig = Bitmap.Config.ARGB_8888
        return open(cr, uri).use { BitmapFactory.decodeStream(it, null, options) ?: throw IOException("Không giải mã được ảnh") }
    }

    @JvmStatic fun labels(text: String, w: Int, h: Int): List<Box> {
        val boxes = ArrayList<Box>()
        for (line in text.split(Regex("\\R"))) {
            if (line.trim().isEmpty()) continue
            val p = line.trim().split(Regex("\\s+"))
            if (p.size != 5) throw IOException("Nhãn detection phải có 5 cột: class cx cy width height")
            try {
                val cls = p[0].toInt(); val cx = p[1].toFloat(); val cy = p[2].toFloat()
                val bw = p[3].toFloat(); val bh = p[4].toFloat()
                require(cls in 0 until 80 && cx.isFinite() && cy.isFinite() && bw.isFinite() && bh.isFinite() &&
                    bw > 0 && bh > 0 && cx - bw / 2 >= -0.00001 && cy - bh / 2 >= -0.00001 &&
                    cx + bw / 2 <= 1.00001 && cy + bh / 2 <= 1.00001)
                boxes.add(Box(cls, 1f, maxOf(0f, (cx - bw / 2) * w), maxOf(0f, (cy - bh / 2) * h),
                    minOf(w.toFloat(), (cx + bw / 2) * w), minOf(h.toFloat(), (cy + bh / 2) * h)))
            } catch (e: IllegalArgumentException) { throw IOException("Nhãn không hợp lệ: $line", e) }
        }
        return boxes
    }

    @JvmStatic fun copy(input: InputStream, out: OutputStream) {
        val buf = ByteArray(65536)
        while (true) {
            val n = input.read(buf)
            if (n == -1) break
            if (Thread.currentThread().isInterrupted) throw InterruptedIOException()
            out.write(buf, 0, n)
        }
    }

    @JvmStatic fun png(bitmap: Bitmap, file: File) {
        FileOutputStream(file).use { if (!bitmap.compress(Bitmap.CompressFormat.PNG, 100, it)) throw IOException("Không lưu được ảnh") }
    }

    @JvmStatic fun zip(dir: File, output: OutputStream) {
        ZipOutputStream(output).use { zipEntries(dir, dir, it) }
    }

    private fun zipEntries(root: File, dir: File, zip: ZipOutputStream) {
        val files = dir.listFiles() ?: throw IOException("Không đọc được kết quả")
        for (file in files) if (file.isDirectory) zipEntries(root, file, zip) else {
            zip.putNextEntry(ZipEntry(root.toPath().relativize(file.toPath()).toString().replace('\\', '/')))
            FileInputStream(file).use { copy(it, zip) }
            zip.closeEntry()
        }
    }
}
