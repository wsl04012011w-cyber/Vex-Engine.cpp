package com.example.data

import android.content.Context
import android.net.Uri
import android.os.Build
import android.provider.OpenableColumns
import com.example.model.EngineJsonParser
import com.example.model.GgufBenchConfig
import com.example.model.GgufBenchReport
import com.example.model.HardwareTelemetry
import com.example.model.KernelSuiteReport
import com.example.model.MicroBenchReport
import com.example.nativebridge.NativeLlamaEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

interface EngineRepository {
  suspend fun getHardwareTelemetry(): Result<HardwareTelemetry>

  suspend fun runKernelSuite(nThreads: Int): Result<KernelSuiteReport>

  suspend fun runCpuMicroBench(nThreads: Int, pinPCores: Boolean): Result<MicroBenchReport>

  suspend fun runGgufBenchmark(uri: Uri, config: GgufBenchConfig): Result<GgufBenchReport>

  suspend fun resolveDisplayName(uri: Uri): String
}

class NativeEngineRepository(private val appContext: Context) : EngineRepository {

  private fun ensureNativeLoaded() {
    if (!NativeLlamaEngine.isLoaded()) {
      throw IllegalStateException(
        "Biblioteca nativa a36_test_runner não carregada: ${NativeLlamaEngine.loadErrorMessage() ?: "desconhecido"}"
      )
    }
  }

  override suspend fun getHardwareTelemetry(): Result<HardwareTelemetry> =
    withContext(Dispatchers.Default) {
      runCatching {
        ensureNativeLoaded()
        val json = NativeLlamaEngine.nativeGetHardwareTelemetry()
        EngineJsonParser.parseTelemetry(
          json = json,
          deviceModel = "${Build.MANUFACTURER} ${Build.MODEL}".trim(),
          hardware = Build.HARDWARE,
          androidApi = Build.VERSION.SDK_INT,
          supportedAbis = Build.SUPPORTED_ABIS.joinToString(", "),
        )
      }
    }

  override suspend fun runKernelSuite(nThreads: Int): Result<KernelSuiteReport> =
    withContext(Dispatchers.Default) {
      runCatching {
        ensureNativeLoaded()
        val json = NativeLlamaEngine.nativeRunKernelSuite(nThreads)
        EngineJsonParser.parseKernelSuite(json)
      }
    }

  override suspend fun runCpuMicroBench(
    nThreads: Int,
    pinPCores: Boolean,
  ): Result<MicroBenchReport> =
    withContext(Dispatchers.Default) {
      runCatching {
        ensureNativeLoaded()
        val json = NativeLlamaEngine.nativeRunCpuMicroBench(nThreads, pinPCores)
        EngineJsonParser.parseMicroBench(json)
      }
    }

  override suspend fun runGgufBenchmark(
    uri: Uri,
    config: GgufBenchConfig,
  ): Result<GgufBenchReport> =
    withContext(Dispatchers.IO) {
      runCatching {
        ensureNativeLoaded()
        val pfd =
          appContext.contentResolver.openFileDescriptor(uri, "r")
            ?: throw IllegalStateException("Não foi possível abrir o descritor do arquivo GGUF.")
        pfd.use { descriptor ->
          val json =
            NativeLlamaEngine.nativeRunGgufBenchmark(
              fd = descriptor.fd,
              nThreads = config.threads,
              nBatch = config.nBatch,
              nUbatch = config.nUbatch,
              nPrompt = config.nPrompt,
              nGen = config.nGen,
              pinPCores = config.pinPCores,
              repackMode = config.repackMode.nativeValue,
              quantKvQ8 = config.quantKvQ8,
            )
          EngineJsonParser.parseGgufBench(json)
        }
      }
    }

  override suspend fun resolveDisplayName(uri: Uri): String =
    withContext(Dispatchers.IO) {
      runCatching {
          appContext.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
            ?.use { cursor ->
              if (cursor.moveToFirst()) {
                val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                if (idx >= 0) return@runCatching cursor.getString(idx)
              }
            }
          uri.lastPathSegment
        }
        .getOrNull()
        ?.takeIf { it.isNotBlank() } ?: "modelo.gguf"
    }
}
