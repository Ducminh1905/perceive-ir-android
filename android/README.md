# Android — Perceive-IR Lab

App native Kotlin, giao diện Jetpack Compose, Navigation Compose và ViewModel; Android 8.0+ (API 26), arm64/x86_64. Inference dùng ONNX Runtime Android; YOLO detection, AP và xuất báo cáo đều chạy trên thiết bị, không cần Internet. Chọn nhánh **object detection** của đề bài, chưa triển khai segmentation. Hiện hỗ trợ chọn ảnh và lưu qua Android Storage Access Framework; chưa có chức năng camera.

## Chạy nhanh trên Windows bằng giả lập

Android không chạy bằng `npm start`: cần mở giả lập, build APK, cài APK và mở ứng dụng. Các lệnh dưới đây dùng **PowerShell trong VS Code**, chạy tại **thư mục gốc dự án** — thư mục chứa cả `android/`, `work/` và `tools/`, không phải bên trong `android/`.

### Bước 0 — Kiểm tra công cụ

Cần JDK 17 hoặc 21, Android SDK platform 35, Android Emulator và một máy ảo Android. Máy hiện tại đã được cấu hình SDK tại `tools/android-sdk` và máy ảo tên `PerceiveIR_API35`; thư mục `tools/`, `local.properties` và máy ảo **không có sẵn khi clone repo trên máy khác**.

Kiểm tra Java và danh sách máy ảo:

```powershell
java -version
.\tools\android-sdk\emulator\emulator.exe -list-avds
```

Trên máy khác, cài các công cụ tương ứng và cấu hình `ANDROID_HOME` hoặc tạo `android/local.properties` với `sdk.dir` trỏ đến SDK; thay đường dẫn lệnh và tên máy ảo bên dưới cho phù hợp. Gradle wrapper sẽ tải Gradle và các dependency trong lần build đầu, cần kết nối mạng. Không cần Node.js hay extension VS Code riêng để build.

### Bước 1 — Mở Android Emulator

Trong terminal thứ nhất:

```powershell
.\tools\android-sdk\emulator\emulator.exe -avd PerceiveIR_API35 -memory 3072 -cores 2 -gpu auto -scale 0.5
```

Đợi đến khi màn hình chính Android hiện ra. Lần đầu có thể mất vài phút; giữ terminal này mở. `-scale 0.5` chỉ thu nhỏ cửa sổ trên màn hình máy tính. Nếu Windows báo thiếu bộ nhớ, đóng các ứng dụng không cần thiết; model thực có thể vẫn cần nhiều RAM hơn.

### Bước 2 — Kiểm tra kết nối giả lập

Mở **terminal PowerShell thứ hai** ở thư mục gốc dự án và chạy:

```powershell
.\tools\android-sdk\platform-tools\adb.exe devices
```

Đợi đến khi xuất hiện `emulator-5554` với trạng thái `device` (số hiệu có thể khác). Nếu là `offline` hoặc danh sách trống, chờ giả lập khởi động xong rồi chạy lại. Các lệnh sau giả định chỉ có một thiết bị ADB đang kết nối; nếu có nhiều thiết bị, thêm `-s emulator-5554` sau `adb.exe`, thay bằng ID thực tế.

### Bước 3 — Build ứng dụng

Trong terminal thứ hai, vẫn tại thư mục gốc:

```powershell
.\android\gradlew.bat -p android assembleDebug
```

Chờ `BUILD SUCCESSFUL`. APK được tạo tại `android/app/build/outputs/apk/debug/app-debug.apk`. Chỉ mở app đã cài mà không sửa code thì không cần build lại; sau mỗi lần sửa code, build lại trước khi cài.

### Bước 4 — Cài và mở app

```powershell
.\tools\android-sdk\platform-tools\adb.exe install -r .\android\app\build\outputs\apk\debug\app-debug.apk
.\tools\android-sdk\platform-tools\adb.exe shell am start -n vn.edu.perceive/.MainActivity
```

Khi lệnh cài báo `Success`, app **Perceive-IR Lab** sẽ mở trên giả lập. `-r` cài đè phiên bản cũ. Lần sau nếu chưa sửa code, có thể mở app bằng biểu tượng trên giả lập hoặc chạy lại lệnh `am start`; không cần cài lại.

### Bước 5 — Thử giao diện trước khi có model

Trên màn hình chính, mở **Khôi phục ảnh** hoặc **Benchmark 5 loại suy thoái**, rồi dùng **Quay lại**. Các thao tác khôi phục và benchmark sẽ báo thiếu model cho tới khi nhập model tương ứng. Build và mở được app **không xác nhận inference hoạt động**.

### Bước 6 — Nhập model và thử một ảnh

Hiện repo không kèm trọng số, file ONNX hoặc ảnh test. Trước tiên làm theo [README ở thư mục gốc](../README.md) để chuẩn bị source, checkpoint, DINOv2 và chạy `python work/export_onnx.py` từ thư mục gốc. Script sẽ tạo `work/onnx/perceive_ir_256.onnx`; nếu export tạo thêm external data, giữ nguyên tên file và đặt cùng thư mục. Chi tiết model ở phần tiếp theo.

Sau khi đã có model, tạo thư mục `models` trên máy chỉ chứa `perceive_ir_256.onnx` và các file external data của nó. Từ thư mục gốc dự án, thay `C:\duong-dan\models` bằng đường dẫn thật:

```powershell
.\tools\android-sdk\platform-tools\adb.exe shell mkdir -p /sdcard/Download/models
.\tools\android-sdk\platform-tools\adb.exe push C:\duong-dan\models\. /sdcard/Download/models/
```

Trong app chọn **Nhập thư mục model ONNX** → trong bộ chọn file chọn **Downloads** → mở thư mục **models** → **Use this folder / Sử dụng thư mục này** → cho phép truy cập. Chờ app nhập và kiểm tra model. Nếu không thấy bộ nhớ trong, mở menu bên trái của bộ chọn file. Chép model có thể mất thời gian và cần đủ dung lượng cả ở thư mục Downloads lẫn bộ nhớ riêng của app.

Để thử ảnh, chọn một PNG đã có trên máy và thay đường dẫn thật trong lệnh sau:

```powershell
.\tools\android-sdk\platform-tools\adb.exe push C:\duong-dan\anh-thu.png /sdcard/Download/anh-thu.png
```

Trong app chọn **Khôi phục ảnh** → **Chọn ảnh** → chọn ảnh trong Downloads. Chờ kết quả trước/sau; trở về màn hình chính và chọn **Xuất kết quả ZIP** để lưu kết quả qua bộ chọn file Android. Không cần YOLO cho bước thử một ảnh, nhưng có thể mất nhiều thời gian hoặc thiếu RAM trên giả lập; runtime với model thực chưa được xác minh.

### Bước 7 — Chạy test và benchmark

Để chạy unit test và lint trên máy tính:

```powershell
.\android\gradlew.bat -p android testDebugUnitTest lintDebug
```

Đây là kiểm tra mã, **không phải** đo chất lượng model trên ảnh thật. Để đo mAP, cần nhập thêm `yolo11n.onnx` cùng Perceive-IR và chuẩn bị tập ảnh có ground truth theo mục **Bộ test năm suy thoái** bên dưới. Chép thư mục bộ test vào Downloads bằng `adb push`, sau đó trong app chọn **Benchmark 5 loại suy thoái** → **Chọn thư mục và chạy benchmark** → chọn thư mục chứa `dataset.json`. Khi hoàn tất, quay về màn hình chính → **Xuất kết quả ZIP**.

## Model

Trên máy tính chuẩn bị một thư mục chỉ chứa:

```text
models/
  perceive_ir_256.onnx
  perceive_ir_256.onnx.data  # nếu export có external data, giữ nguyên tên
  yolo11n.onnx
```

- Perceive-IR: tạo bằng `python work/export_onnx.py` sau khi chuẩn bị checkpoint và source theo README gốc. Input/output FP32 `[1,3,256,256]`, RGB 0..1. App không tự chuẩn hóa DINO lần nữa vì DINO đã nằm trong graph gộp.
- YOLO: dùng Ultralytics YOLO11n **detection COCO pretrained** export ONNX FP32, `imgsz=640`, `batch=1`, `dynamic=False`, `nms=False`, `opset=17`. Ví dụ trong môi trường Python riêng có Ultralytics:

  ```bash
  yolo export model=yolo11n.pt format=onnx imgsz=640 batch=1 dynamic=False nms=False half=False opset=17
  ```

  App chỉ nhận input `[1,3,640,640]`, output `[1,84,8400]`. Không dùng YOLO segmentation, YOLOv5, end-to-end/NMS embedded hoặc model custom class. Cần tuân thủ giấy phép model/thư viện khi phân phối.
- Chép thư mục vào điện thoại và dùng nút **Nhập thư mục model ONNX**. App sao chép toàn bộ file trong thư mục vào bộ nhớ riêng, kiểm tra shape trước khi kích hoạt. External data phải ở cùng cấp, không dùng thư mục con. Không đặt file không liên quan trong thư mục này.
- Trọng số không kèm APK/repo. Chưa có model thực trong workspace này để kiểm chứng runtime end-to-end. DINOv2 + Perceive-IR FP32 có thể tốn nhiều RAM; không cam kết chạy trên điện thoại cấu hình thấp.

## Khôi phục một ảnh

Chọn ảnh qua bộ chọn file Android. App giữ nguyên kích thước pixel (tối đa 4 megapixel), không tự resize, không áp EXIF orientation; chuẩn bị ảnh PNG đúng chiều trước khi thử nghiệm. Khôi phục bằng ô 256, stride 224, reflect padding và ghép overlap có trọng số. Đây là phương án triển khai Android, **không tương đương whole-image inference của bài báo**, nên kết quả có thể khác.

Nếu đã nhập YOLO, app vẽ detection trước/sau (chỉ hiển thị box score ≥ 0.25). Ảnh đơn không có nhãn không được tính mAP. Kết quả lưu trong bộ nhớ app và có thể xuất ZIP bằng Storage Access Framework, không cần quyền truy cập toàn bộ ổ đĩa.

## Bộ test năm suy thoái

Nguồn tham khảo: [repository Perceive-IR](https://github.com/House-yuyu/Perceive-IR): denoise (CBSD68), dehaze (SOTS-Outdoor), derain (Rain100L), deblur (GoPro test), lowlight (LOL-v1 test). Đọc protocol của bài báo/checkpoint trước khi chọn ảnh; bộ test không được đóng gói hay tự tải trong app.

Các tập restoration thường **không có nhãn detection**. Cần gán nhãn đối tượng thật bằng tay theo COCO80 trên ảnh sạch cùng cảnh/cùng tọa độ, kiểm tra lại, rồi dùng chung cho ảnh suy thoái và khôi phục. Không dùng prediction YOLO trên ảnh sạch làm ground truth để tuyên bố mAP chuẩn. Các đối tượng ngoài 80 lớp COCO không nằm trong phạm vi đánh giá này. Với benchmark nhỏ, vài ảnh mỗi loại chỉ là minh họa, không phải bằng chứng tổng quát.

```text
test-set/
  dataset.json
  images/
    noise_01.png
    haze_01.png
    rain_01.png
    blur_01.png
    dark_01.png
  labels/
    noise_01.txt
    haze_01.txt
    rain_01.txt
    blur_01.txt
    dark_01.txt
```

Ví dụ manifest trong `dataset.example.json`. Chép thành `dataset.json` và sửa đường dẫn/nguồn phù hợp. Một sample có:

```json
{"id":"noise_01","degradation":"denoise","image":"images/noise_01.png","labels":"labels/noise_01.txt"}
```

- `schema_version`: 1; `class_names`: `coco80`.
- `degradation` chỉ nhận `denoise`, `dehaze`, `derain`, `deblur`, `lowlight`.
- ID duy nhất, tối đa 80 ký tự chữ/số/`_`/`-`.
- Đường dẫn tương đối trong thư mục chọn, không có `..`.
- Mỗi dòng nhãn: `class_id cx cy width height`, tọa độ chuẩn hóa 0..1; ID class theo **thứ tự COCO80 của Ultralytics**, không phải category_id COCO gốc (ví dụ person=0, bicycle=1, car=2).
- Nhãn rỗng nghĩa là ảnh thật sự không có đối tượng trong các lớp đánh giá. Thiếu file nhãn là lỗi, không tự coi là ảnh âm tính.
- Cần vài ảnh **có đối tượng được gán nhãn** cho mỗi loại để AP có ý nghĩa. Nhóm không có GT hiển thị N/A; app vẫn cho phép chạy tập con để debug và báo số ảnh từng nhóm.

Trên máy, ví dụ bộ test nằm tại `C:\duong-dan\test-set`, chạy lệnh từ thư mục gốc dự án:

```powershell
.\tools\android-sdk\platform-tools\adb.exe shell mkdir -p /sdcard/Download/test-set
.\tools\android-sdk\platform-tools\adb.exe push C:\duong-dan\test-set\. /sdcard/Download/test-set/
```

Trong app chọn **Benchmark 5 loại suy thoái** → **Chọn thư mục và chạy benchmark**, chọn thư mục `test-set` chứa trực tiếp `dataset.json`, xác nhận quyền truy cập và giữ app ở foreground trong lúc chạy. Sau khi xong, về màn hình chính chọn **Xuất kết quả ZIP**, chọn Downloads và bấm lưu. Để lấy file ZIP về máy tính, thay tên file nếu đã lưu khác:

```powershell
.\tools\android-sdk\platform-tools\adb.exe pull /sdcard/Download/perceive-results.zip .\perceive-results.zip
```

Công việc chạy trên worker thread; đóng activity sẽ yêu cầu dừng, nhưng một lần ONNX inference đang chạy có thể chưa dừng ngay. Không có resume/background service. Mỗi lượt chạy tạo thư mục mới; chỉ lượt hoàn tất được chọn để xuất. Các lượt dang dở và model import cũ được giữ trong storage app; xóa dữ liệu app sẽ xóa chúng.

## Protocol và kết quả

- YOLO letterbox 640 với nền 114; RGB/255, cùng model và cấu hình cho trước/sau.
- Confidence ≥ 0.001, NMS theo class IoU 0.7, tối đa 100 detection/ảnh.
- AP nội suy 101 điểm, ghép one-to-one trong cùng ảnh/class; AP50 và AP50:95 (IoU .50:.05:.95).
- Trung bình trên các class có GT trong nhóm; toàn bộ GT rỗng trả N/A (`null` trong JSON), không trả số 0 giả.
- Kết quả là **bbox AP theo protocol ghi trong báo cáo**, chưa triển khai COCO crowd/ignore/area rules, không tuyên bố trùng tuyệt đối `pycocotools` hoặc Ultralytics validator.
- mAP được tính trên toàn bộ ảnh của nhóm, không lấy trung bình AP từng ảnh. Kết quả tổng là pooled dataset; không phải trung bình đều năm loại.
- Δ trên màn hình là điểm phần trăm. Khôi phục ảnh không bảo đảm tăng detection AP.

ZIP chứa `report.json`, `summary.txt` và mỗi sample: `input.png`, `restored.png`, `before_detection.png`, `after_detection.png`. JSON chứa manifest, SHA-256 của mọi file model, thiết bị, latency, GT, toàn bộ prediction sau NMS, cấu hình và AP trước/sau. Giữ lại tên tập test và thông tin tạo suy thoái trong manifest để đối chiếu thí nghiệm. ZIP không tự gửi ra ngoài thiết bị.
