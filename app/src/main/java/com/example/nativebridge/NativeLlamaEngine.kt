package com.example.nativebridge

object NativeLlamaEngine {
  private val loadResult: Result<Unit> by lazy {
    runCatching { System.loadLibrary("a36_test_runner") }
  }

  fun isLoaded(): Boolean = loadResult.isSuccess

  fun loadErrorMessage(): String? = loadResult.exceptionOrNull()?.message

  external fun nativeGetHardwareTelemetry(): String

  external fun nativeRunKernelSuite(nThreads: Int): String

  external fun nativeRunCpuMicroBench(nThreads: Int, pinPCores: Boolean): String

  // Returns (and clears) progress lines the native benchmark produced since the last call.
  external fun nativeDrainBenchProgress(): String

  external fun nativeRunGgufBenchmark(
    fd: Int,
    nThreads: Int,
    nBatch: Int,
    nUbatch: Int,
    nPrompt: Int,
    nGen: Int,
    pinPCores: Boolean,
    repackMode: Int,
    quantKvQ8: Boolean,
    tuningSweep: Boolean,
  ): String
}
