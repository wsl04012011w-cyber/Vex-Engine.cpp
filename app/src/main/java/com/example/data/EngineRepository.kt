package com.example.data

import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.ParcelFileDescriptor
import android.provider.OpenableColumns
import com.example.model.EngineJsonParser
import com.example.model.GgufBenchConfig
import com.example.model.GgufBenchReport
import com.example.model.HardwareTelemetry
import com.example.model.KernelSuiteReport
import com.example.model.MicroBenchReport
import com.example.nativebridge.NativeLlamaEngine
import java.io.File
import java.io.FileOutputStream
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

  init {
    AppLogger.initialize(appContext)
    AppLogger.info("Aplicativo iniciado. Android API=${Build.VERSION.SDK_INT}, ABI=${Build.SUPPORTED_ABIS.joinToString()}")
  }

  private fun ensureNativeLoaded() {
    if (!NativeLlamaEngine.isLoaded()) {
      val message = NativeLlamaEngine.loadErrorMessage() ?: "desconhecido"
      AppLogger.error("Biblioteca nativa não carregada: $message")
      throw IllegalStateException("Biblioteca nativa a36_test_runner não carregada: $message")
    }
  }

  override suspend fun getHardwareTelemetry(): Result<HardwareTelemetry> =
    withContext(Dispatchers.Default) {
      runCatching {
        ensureNativeLoaded()
        AppLogger.info("Lendo telemetria de hardware")
        val json = NativeLlamaEngine.nativeGetHardwareTelemetry()
        EngineJsonParser.parseTelemetry(
          json = json,
          deviceModel = "${Build.MANUFACTURER} ${Build.MODEL}".trim(),
          hardware = Build.HARDWARE,
          androidApi = Build.VERSION.SDK_INT,
          supportedAbis = Build.SUPPORTED_ABIS.joinToString(", "),
        )
      }.onFailure { AppLogger.error("Falha na telemetria", it) }
    }

  override suspend fun runKernelSuite(nThreads: Int): Result<KernelSuiteReport> =
    withContext(Dispatchers.Default) {
      runCatching {
        ensureNativeLoaded()
        AppLogger.info("Iniciando suíte de kernels; threads=$nThreads")
        val json = NativeLlamaEngine.nativeRunKernelSuite(nThreads)
        EngineJsonParser.parseKernelSuite(json)
      }.onFailure { AppLogger.error("Falha na suíte de kernels", it) }
    }

  override suspend fun runCpuMicroBench(
    nThreads: Int,
    pinPCores: Boolean,
  ): Result<MicroBenchReport> =
    withContext(Dispatchers.Default) {
      runCatching {
        ensureNativeLoaded()
        AppLogger.info("Iniciando microbenchmark; threads=$nThreads pinPCores=$pinPCores")
        val json = NativeLlamaEngine.nativeRunCpuMicroBench(nThreads, pinPCores)
        EngineJsonParser.parseMicroBench(json)
      }.onFailure { AppLogger.error("Falha no microbenchmark", it) }
    }

  override suspend fun runGgufBenchmark(
    uri: Uri,
    config: GgufBenchConfig,
  ): Result<GgufBenchReport> =
    withContext(Dispatchers.IO) {
      var stagedFile: File? = null
      val result = runCatching {
        ensureNativeLoaded()
        val displayName = resolveDisplayName(uri)
        AppLogger.info("GGUF selecionado: name=$displayName uri=$uri config=$config")

        // SAF providers can expose pipe/non-seekable descriptors. llama.cpp uses mmap,
        // so stage the document into a regular local file before passing its FD to JNI.
        val input = appContext.contentResolver.openInputStream(uri)
          ?: throw IllegalStateException("O Android não conseguiu abrir o conteúdo selecionado: $uri")
        val stagingDir = File(appContext.cacheDir, "gguf-import")
        if (!stagingDir.exists() && !stagingDir.mkdirs()) {
          input.close()
          throw IllegalStateException("Não foi possível criar a pasta temporária para o GGUF.")
        }
        val safePrefix = displayName.substringBeforeLast('.', displayName)
          .replace(Regex("[^A-Za-z0-9_-]"), "_").take(32).ifBlank { "model" }
        val localFile = File.createTempFile("$safePrefix-", ".gguf", stagingDir)
        stagedFile = localFile

        val byteCount = input.use { source ->
          FileOutputStream(localFile).use { destination -> source.copyTo(destination, 1024 * 1024) }
        }
        AppLogger.info("GGUF copiado para cache: bytes=$byteCount path=${localFile.absolutePath}")

        if (byteCount < 4L) {
          throw IllegalArgumentException("Arquivo muito pequeno para ser um GGUF ($byteCount bytes).")
        }
        val magic = localFile.inputStream().use { stream ->
          ByteArray(4).also { if (stream.read(it) != 4) throw IllegalStateException("Não foi possível ler o cabeçalho GGUF.") }
        }
        val magicText = magic.toString(Charsets.US_ASCII)
        AppLogger.info("Cabeçalho do arquivo: magic=$magicText")
        if (magicText != "GGUF") {
          throw IllegalArgumentException("O arquivo selecionado não possui cabeçalho GGUF (magic=$magicText). Verifique se selecionou o modelo correto.")
        }

        ParcelFileDescriptor.open(localFile, ParcelFileDescriptor.MODE_READ_ONLY).use { descriptor ->
          AppLogger.info("Descritor local aberto: fd=${descriptor.fd}; iniciando llama_model_load_from_file")
          // The native run is a single long call; poll its progress so the app log shows where it is.
          val benchRunning = java.util.concurrent.atomic.AtomicBoolean(true)
          val progressThread = Thread {
            while (benchRunning.get()) {
              runCatching { NativeLlamaEngine.nativeDrainBenchProgress() }
                .getOrNull()?.lineSequence()?.filter { it.isNotBlank() }?.forEach { AppLogger.info(it) }
              try { Thread.sleep(1000) } catch (_: InterruptedException) { break }
            }
          }.apply { isDaemon = true; start() }
          val json = try { NativeLlamaEngine.nativeRunGgufBenchmark(
            fd = descriptor.fd,
            nThreads = config.threads,
            nBatch = config.nBatch,
            nUbatch = config.nUbatch,
            nPrompt = config.nPrompt,
            nGen = config.nGen,
            pinPCores = config.pinPCores,
            repackMode = config.repackMode.nativeValue,
            quantKvQ8 = config.quantKvQ8,
            tuningSweep = config.tuningSweep,
          ) } finally {
            benchRunning.set(false)
            progressThread.interrupt()
            runCatching { NativeLlamaEngine.nativeDrainBenchProgress() }
              .getOrNull()?.lineSequence()?.filter { it.isNotBlank() }?.forEach { AppLogger.info(it) }
          }
          AppLogger.info("Resposta JNI do benchmark GGUF: $json")
          val report = EngineJsonParser.parseGgufBench(json)
          if (!report.ok) AppLogger.error("llama.cpp não carregou/executou o GGUF: ${report.error}")
          report
        }
      }.onFailure { AppLogger.error("Falha no fluxo de carregamento GGUF", it) }

      stagedFile?.let { file ->
        if (file.exists() && !file.delete()) AppLogger.info("Não foi possível remover arquivo temporário: ${file.absolutePath}")
      }
      result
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
      }.getOrNull()?.takeIf { it.isNotBlank() } ?: "modelo.gguf"
    }
}
