package vn.edu.perceive

import android.os.Bundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.rememberNavController

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme {
                val vm: AppViewModel = viewModel()
                val state by vm.state.collectAsState()
                DisposableEffect(state.busy) {
                    if (state.busy) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                    else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                    onDispose { window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON) }
                }
                App(vm, state)
            }
        }
    }
}

@Composable
private fun App(vm: AppViewModel, state: AppState) {
    val nav = rememberNavController()
    val models = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { it?.let(vm::importModels) }
    val image = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { it?.let(vm::restore) }
    val dataset = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { it?.let(vm::benchmark) }
    val zip = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/zip")) { it?.let(vm::export) }
    NavHost(navController = nav, startDestination = "home") {
        composable("home") {
            Page {
                Text("Perceive-IR Lab", style = MaterialTheme.typography.headlineMedium)
                Text("Khôi phục ảnh và đánh giá YOLO trên Android")
                Text(state.models)
                Button(onClick = { models.launch(null) }, enabled = !state.busy, modifier = Modifier.fillMaxWidth()) { Text("Nhập thư mục model ONNX") }
                Button(onClick = { nav.navigate("restore") }, enabled = !state.busy, modifier = Modifier.fillMaxWidth()) { Text("Khôi phục ảnh") }
                Button(onClick = { nav.navigate("benchmark") }, enabled = !state.busy, modifier = Modifier.fillMaxWidth()) { Text("Benchmark 5 loại suy thoái") }
                Button(onClick = { zip.launch("perceive-results.zip") }, enabled = !state.busy && state.hasResults, modifier = Modifier.fillMaxWidth()) { Text("Xuất kết quả ZIP") }
                Status(state)
            }
        }
        composable("restore") {
            Page {
                Text("Khôi phục ảnh", style = MaterialTheme.typography.headlineMedium)
                Text(state.models)
                Button(onClick = { image.launch(arrayOf("image/*")) }, enabled = !state.busy, modifier = Modifier.fillMaxWidth()) { Text("Chọn ảnh") }
                Button(onClick = { nav.popBackStack() }, enabled = !state.busy) { Text("Quay lại") }
                Status(state)
                state.before?.let { Text("Trước khôi phục"); Image(it.asImageBitmap(), contentDescription = "Ảnh trước khôi phục", modifier = Modifier.fillMaxWidth()) }
                state.after?.let { Text("Sau khôi phục"); Image(it.asImageBitmap(), contentDescription = "Ảnh sau khôi phục", modifier = Modifier.fillMaxWidth()) }
            }
        }
        composable("benchmark") {
            Page {
                Text("Benchmark detection", style = MaterialTheme.typography.headlineMedium)
                Text("Nhiễu · Sương mù · Mưa · Nhòe · Thiếu sáng")
                Text("Chọn bộ test có dataset.json và nhãn COCO80. mAP cần ground truth; app không tự tạo nhãn.")
                Text(state.models)
                Button(onClick = { dataset.launch(null) }, enabled = !state.busy, modifier = Modifier.fillMaxWidth()) { Text("Chọn thư mục và chạy benchmark") }
                Button(onClick = { nav.popBackStack() }, enabled = !state.busy) { Text("Quay lại") }
                Status(state)
            }
        }
    }
}

@Composable
private fun Page(content: @Composable ColumnScope.() -> Unit) {
    Column(Modifier.fillMaxSize().systemBarsPadding().verticalScroll(rememberScrollState()).padding(20.dp), verticalArrangement = Arrangement.spacedBy(12.dp), content = content)
}

@Composable
private fun Status(state: AppState) {
    if (state.busy) LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
    Text(state.status)
}
