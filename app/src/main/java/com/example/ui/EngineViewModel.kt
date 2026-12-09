package com.example.ui

import android.net.Uri
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.example.data.EngineRepository
import com.example.model.GgufBenchConfig
import com.example.model.GgufBenchReport
import com.example.model.HardwareTelemetry
import com.example.model.KernelSuiteReport
import com.example.model.MicroBenchReport
import com.example.model.RepackMode
import java.util.Locale
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

enum class AppTab {
  HARDWARE,
  TESTS,
  BENCHMARK,
}

data class EngineUiState(
  val activeTab: AppTab = AppTab.HARDWARE,
  val telemetryLoading: Boolean = false,
  val telemetry: HardwareTelemetry? = null,
  val telemetryError: String? = null,
  val testThreads: Int = 4,
  val suiteRunning: Boolean = false,
  val suiteReport: KernelSuiteReport? = null,
  val suiteError: String? = null,
  val microBenchRunning: Boolean = false,
  val microBenchPCoresReport: MicroBenchReport? = null,
  val microBenchAllCoresReport: MicroBenchReport? = null,
  val microBenchError: String? = null,
  val selectedModelUri: Uri? = null,
  val selectedModelName: String? = null,
  val ggufConfig: GgufBenchConfig = GgufBenchConfig(),
  val ggufBenchRunning: Boolean = false,
  val ggufBenchReport: GgufBenchReport? = null,
  val ggufBenchError: String? = null,
)

class EngineViewModel(private val repository: EngineRepository) : ViewModel() {

  private val _uiState = MutableStateFlow(EngineUiState())
  val uiState: StateFlow<EngineUiState> = _uiState.asStateFlow()

  init {
    refreshTelemetry()
  }

  fun selectTab(tab: AppTab) {
    _uiState.update { it.copy(activeTab = tab) }
  }

  fun setTestThreads(threads: Int) {
    _uiState.update { it.copy(testThreads = threads) }
  }

  fun refreshTelemetry() {
    if (_uiState.value.telemetryLoading) return
    _uiState.update { it.copy(telemetryLoading = true, telemetryError = null) }
    viewModelScope.launch {
      repository
        .getHardwareTelemetry()
        .onSuccess { info ->
          val suggestedThreads = if (info.pCores in 1..8) info.pCores else 4
          _uiState.update { state ->
            state.copy(
              telemetryLoading = false,
              telemetry = info,
              telemetryError = null,
              testThreads = if (state.suiteReport == null) suggestedThreads else state.testThreads,
            )
          }
        }
        .onFailure { err ->
          _uiState.update {
            it.copy(telemetryLoading = false, telemetryError = err.message ?: "Erro ao ler hardware")
          }
        }
    }
  }

  fun runKernelSuite() {
    val state = _uiState.value
    if (state.suiteRunning) return
    _uiState.update { it.copy(suiteRunning = true, suiteError = null) }
    viewModelScope.launch {
      repository
        .runKernelSuite(state.testThreads)
        .onSuccess { report ->
          _uiState.update {
            it.copy(suiteRunning = false, suiteReport = report, suiteError = null)
          }
          refreshTelemetry()
        }
        .onFailure { err ->
          _uiState.update {
            it.copy(suiteRunning = false, suiteError = err.message ?: "Falha na suíte de testes")
          }
        }
    }
  }

  fun runCpuMicroBenchComparison() {
    if (_uiState.value.microBenchRunning) return
    val pThreads = (_uiState.value.telemetry?.pCores ?: 4).coerceIn(1, 8)
    val allThreads = (_uiState.value.telemetry?.cpuTotal ?: 8).coerceIn(pThreads, 8)

    _uiState.update {
      it.copy(
        microBenchRunning = true,
        microBenchError = null,
        microBenchPCoresReport = null,
        microBenchAllCoresReport = null,
      )
    }

    viewModelScope.launch {
      val pRes = repository.runCpuMicroBench(pThreads, pinPCores = true)
      if (pRes.isFailure) {
        _uiState.update {
          it.copy(
            microBenchRunning = false,
            microBenchError = pRes.exceptionOrNull()?.message ?: "Erro no benchmark P-cores",
          )
        }
        return@launch
      }
      _uiState.update { it.copy(microBenchPCoresReport = pRes.getOrNull()) }

      val allRes =
        if (allThreads > pThreads) {
          repository.runCpuMicroBench(allThreads, pinPCores = false)
        } else {
          pRes
        }

      allRes
        .onSuccess { rep ->
          _uiState.update {
            it.copy(
              microBenchRunning = false,
              microBenchAllCoresReport = rep,
              microBenchError = null,
            )
          }
        }
        .onFailure { err ->
          _uiState.update {
            it.copy(
              microBenchRunning = false,
              microBenchError = err.message ?: "Erro no benchmark All-cores",
            )
          }
        }
    }
  }

  fun onGgufFilePicked(uri: Uri?) {
    if (uri == null) return
    viewModelScope.launch {
      val name = repository.resolveDisplayName(uri)
      _uiState.update {
        it.copy(
          selectedModelUri = uri,
          selectedModelName = name,
          ggufBenchError = null,
          ggufBenchReport = null,
        )
      }
    }
  }

  fun updateGgufConfig(transform: (GgufBenchConfig) -> GgufBenchConfig) {
    _uiState.update { it.copy(ggufConfig = transform(it.ggufConfig)) }
  }

  fun setRepackMode(mode: RepackMode) {
    updateGgufConfig { it.copy(repackMode = mode) }
  }

  fun runGgufBenchmark() {
    val state = _uiState.value
    val uri = state.selectedModelUri ?: return
    if (state.ggufBenchRunning) return

    _uiState.update { it.copy(ggufBenchRunning = true, ggufBenchError = null, ggufBenchReport = null) }
    viewModelScope.launch {
      repository
        .runGgufBenchmark(uri, state.ggufConfig)
        .onSuccess { report ->
          _uiState.update {
            it.copy(
              ggufBenchRunning = false,
              ggufBenchReport = report,
              ggufBenchError = if (!report.ok) report.error else null,
            )
          }
          refreshTelemetry()
        }
        .onFailure { err ->
          _uiState.update {
            it.copy(
              ggufBenchRunning = false,
              ggufBenchError = err.message ?: "Falha ao executar benchmark GGUF",
            )
          }
        }
    }
  }

  fun formatClipboardReport(): String {
    val st = _uiState.value
    val sb = StringBuilder()
    st.telemetry?.let { t ->
      sb.appendLine("=== Llama Engine A36 CPU Lab ===")
      sb.appendLine("Device: ${t.deviceModel} (${t.hardware}) | API ${t.androidApi}")
      sb.appendLine("Arch: ${t.arch} | Cores: ${t.cpuTotal} (P=${t.pCores}, E=${t.eCores})")
      sb.appendLine("ISA: NEON=${t.hasNeon} FP16=${t.hasFp16} DotProd=${t.hasDotProd} I8MM=${t.hasI8mm} SVE=${t.hasSve}")
      sb.appendLine(
        String.format(
          Locale.US,
          "RAM: %.1f MiB avail / %.1f MiB total",
          t.memAvailableBytes / (1024.0 * 1024.0),
          t.memTotalBytes / (1024.0 * 1024.0),
        )
      )
    }
    st.suiteReport?.let { s ->
      sb.appendLine()
      sb.appendLine(
        String.format(
          Locale.US,
          "Kernel Suite (%dT): %d/%d PASS in %.2f ms",
          s.threads,
          s.passedCount,
          s.results.size,
          s.totalMs,
        )
      )
      s.results.forEach { r ->
        sb.appendLine(
          String.format(
            Locale.US,
            "[%s] %s (%.2f ms) -> %s",
            if (r.passed) "PASS" else "FAIL",
            r.title,
            r.durationMs,
            r.detail,
          )
        )
      }
    }
    st.microBenchPCoresReport?.let { p ->
      sb.appendLine()
      sb.appendLine("MicroBench P-cores (${p.threads}T):")
      p.entries.forEach { e ->
        sb.appendLine(String.format(Locale.US, "  %s: %.2f ms (%.2f GFLOP/s)", e.label, e.msPerIter, e.gflops))
      }
    }
    st.microBenchAllCoresReport?.let { a ->
      sb.appendLine("MicroBench All-cores (${a.threads}T):")
      a.entries.forEach { e ->
        sb.appendLine(String.format(Locale.US, "  %s: %.2f ms (%.2f GFLOP/s)", e.label, e.msPerIter, e.gflops))
      }
    }
    st.ggufBenchReport?.takeIf { it.ok }?.let { g ->
      sb.appendLine()
      sb.appendLine(
        String.format(
          Locale.US,
          "GGUF (%s): load=%.0fms pp=%.2f tok/s tg=%.2f tok/s ub=%d memAfter=%.1f MiB",
          st.selectedModelName ?: "model",
          g.loadMs,
          g.ppTokPerSec,
          g.tgTokPerSec,
          g.actualUbatch,
          g.memAvailAfterMb,
        )
      )
      sb.appendLine(String.format(Locale.US,
        "Decode: média=%.2fms mediana=%.2fms P95=%.2fms mín=%.2fms máx=%.2fms desvio=%.2fms CV=%.1f%%",
        g.decodeMeanMs, g.decodeMedianMs, g.decodeP95Ms, g.decodeMinMs, g.decodeMaxMs,
        g.decodeStdDevMs, g.decodeCvPercent))
      sb.appendLine("Medição: ${g.measurementType} (tokens sintéticos; não mede entrega/UI de chat)")
      sb.appendLine("Latências por token (ms):")
      sb.appendLine(g.tokenLatenciesMs.joinToString(",") { String.format(Locale.US, "%.3f", it) })
    }
    return sb.toString()
  }

  class Factory(private val repository: EngineRepository) : ViewModelProvider.Factory {
    @Suppress("UNCHECKED_CAST")
    override fun <T : ViewModel> create(modelClass: Class<T>): T {
      if (modelClass.isAssignableFrom(EngineViewModel::class.java)) {
        return EngineViewModel(repository) as T
      }
      throw IllegalArgumentException("Unknown ViewModel class: ${modelClass.name}")
    }
  }
}
