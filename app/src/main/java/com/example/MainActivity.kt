package com.example

import android.content.ClipData
import android.content.ClipboardManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.Science
import androidx.compose.material.icons.filled.Speed
import androidx.compose.material.icons.outlined.Memory
import androidx.compose.material.icons.outlined.Science
import androidx.compose.material.icons.outlined.Speed
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.data.NativeEngineRepository
import com.example.ui.AppTab
import com.example.ui.EngineViewModel
import com.example.ui.screens.BenchmarkScreen
import com.example.ui.screens.HardwareScreen
import com.example.ui.screens.KernelTestsScreen
import com.example.ui.theme.LlamaEngineTheme
import kotlinx.coroutines.launch

class MainActivity : ComponentActivity() {
  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    enableEdgeToEdge()
    val repository = NativeEngineRepository(applicationContext)
    setContent {
      LlamaEngineTheme(darkTheme = true) {
        val vm: EngineViewModel = viewModel(factory = EngineViewModel.Factory(repository))
        LlamaEngineApp(viewModel = vm)
      }
    }
  }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun LlamaEngineApp(viewModel: EngineViewModel) {
  val uiState by viewModel.uiState.collectAsStateWithLifecycle()
  val context = LocalContext.current
  val snackbarHostState = remember { SnackbarHostState() }
  val scope = rememberCoroutineScope()
  val copiedMsg = stringResource(R.string.report_copied_snackbar)

  val ggufPicker =
    rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
      viewModel.onGgufFilePicked(uri)
    }

  BackHandler(enabled = uiState.activeTab != AppTab.HARDWARE) {
    viewModel.selectTab(AppTab.HARDWARE)
  }

  Scaffold(
    modifier = Modifier.fillMaxSize(),
    containerColor = MaterialTheme.colorScheme.background,
    contentWindowInsets = WindowInsets.safeDrawing,
    snackbarHost = { SnackbarHost(snackbarHostState) },
    topBar = {
      CenterAlignedTopAppBar(
        title = {
          Text(
            text = stringResource(R.string.top_bar_title),
            style = MaterialTheme.typography.titleMedium,
          )
        },
        colors =
          TopAppBarDefaults.centerAlignedTopAppBarColors(
            containerColor = MaterialTheme.colorScheme.surface,
            titleContentColor = MaterialTheme.colorScheme.onSurface,
          ),
      )
    },
    bottomBar = {
      NavigationBar(containerColor = MaterialTheme.colorScheme.surface) {
        NavigationBarItem(
          selected = uiState.activeTab == AppTab.HARDWARE,
          onClick = { viewModel.selectTab(AppTab.HARDWARE) },
          icon = {
            Icon(
              imageVector =
                if (uiState.activeTab == AppTab.HARDWARE) Icons.Filled.Memory
                else Icons.Outlined.Memory,
              contentDescription = stringResource(R.string.tab_hardware),
            )
          },
          label = { Text(stringResource(R.string.tab_hardware)) },
          modifier = Modifier.testTag("nav_hardware"),
        )
        NavigationBarItem(
          selected = uiState.activeTab == AppTab.TESTS,
          onClick = { viewModel.selectTab(AppTab.TESTS) },
          icon = {
            Icon(
              imageVector =
                if (uiState.activeTab == AppTab.TESTS) Icons.Filled.Science
                else Icons.Outlined.Science,
              contentDescription = stringResource(R.string.tab_tests),
            )
          },
          label = { Text(stringResource(R.string.tab_tests)) },
          modifier = Modifier.testTag("nav_tests"),
        )
        NavigationBarItem(
          selected = uiState.activeTab == AppTab.BENCHMARK,
          onClick = { viewModel.selectTab(AppTab.BENCHMARK) },
          icon = {
            Icon(
              imageVector =
                if (uiState.activeTab == AppTab.BENCHMARK) Icons.Filled.Speed
                else Icons.Outlined.Speed,
              contentDescription = stringResource(R.string.tab_benchmark),
            )
          },
          label = { Text(stringResource(R.string.tab_benchmark)) },
          modifier = Modifier.testTag("nav_benchmark"),
        )
      }
    },
  ) { innerPadding ->
    val contentModifier = Modifier.fillMaxSize().padding(innerPadding)
    when (uiState.activeTab) {
      AppTab.HARDWARE ->
        HardwareScreen(
          uiState = uiState,
          onRefresh = { viewModel.refreshTelemetry() },
          modifier = contentModifier,
        )

      AppTab.TESTS ->
        KernelTestsScreen(
          uiState = uiState,
          onSelectThreads = { viewModel.setTestThreads(it) },
          onRunSuite = { viewModel.runKernelSuite() },
          onCopyReport = {
            val cm = context.getSystemService(ClipboardManager::class.java)
            cm?.setPrimaryClip(ClipData.newPlainText("A36 Kernel Report", viewModel.formatClipboardReport()))
            scope.launch { snackbarHostState.showSnackbar(copiedMsg) }
          },
          modifier = contentModifier,
        )

      AppTab.BENCHMARK ->
        BenchmarkScreen(
          uiState = uiState,
          onRunMicroBench = { viewModel.runCpuMicroBenchComparison() },
          onPickGguf = { ggufPicker.launch(arrayOf("*/*")) },
          onToggleThreads = { t -> viewModel.updateGgufConfig { it.copy(threads = t) } },
          onToggleUbatch = { ub -> viewModel.updateGgufConfig { it.copy(nUbatch = ub, nBatch = ub) } },
          onSelectRepackMode = { mode -> viewModel.setRepackMode(mode) },
          onToggleKvQ8 = { q8 -> viewModel.updateGgufConfig { it.copy(quantKvQ8 = q8) } },
          onToggleTuningSweep = { on -> viewModel.updateGgufConfig { it.copy(tuningSweep = on) } },
          onRunGgufBench = { viewModel.runGgufBenchmark() },
          modifier = contentModifier,
        )
    }
  }
}
