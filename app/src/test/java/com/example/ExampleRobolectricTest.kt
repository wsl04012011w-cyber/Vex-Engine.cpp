package com.example

import android.content.Context
import android.net.Uri
import androidx.test.core.app.ApplicationProvider
import com.example.data.EngineRepository
import com.example.model.EngineJsonParser
import com.example.model.GgufBenchConfig
import com.example.model.GgufBenchReport
import com.example.model.HardwareTelemetry
import com.example.model.KernelSuiteReport
import com.example.model.KernelTestCaseResult
import com.example.model.MicroBenchReport
import com.example.ui.AppTab
import com.example.ui.EngineViewModel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.resetMain
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.test.setMain
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@OptIn(ExperimentalCoroutinesApi::class)
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class ExampleRobolectricTest {

  private val testDispatcher = StandardTestDispatcher()

  @Before
  fun setUp() {
    Dispatchers.setMain(testDispatcher)
  }

  @After
  fun tearDown() {
    Dispatchers.resetMain()
  }

  @Test
  fun `app_name matches Llama Engine`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    val appName = context.getString(R.string.app_name)
    assertEquals("Llama Engine", appName)
  }

  @Test
  fun `parse telemetry and kernel suite json cleanly`() {
    val telemetryJson =
      """
      {
        "arch": "arm64-v8a",
        "hasNeon": true,
        "hasFp16": true,
        "hasDotProd": true,
        "hasI8mm": false,
        "hasSve": false,
        "sveLen": 0,
        "hasSme": false,
        "hasSme2": false,
        "cpuTotal": 8,
        "pCores": 4,
        "eCores": 4,
        "isHeterogeneous": true,
        "memTotalBytes": 6442450944,
        "memFreeBytes": 524288000,
        "memAvailableBytes": 2936012800,
        "ggmlFreeBytes": 2936012800,
        "ggmlTotalBytes": 6442450944,
        "cores": [{"cpu": 0, "isPCore": false, "maxFreqKHz": 1800000, "curFreqKHz": 1200000}],
        "thermals": [{"name": "cpu-0", "tempC": 36.5}]
      }
      """.trimIndent()

    val parsed =
      EngineJsonParser.parseTelemetry(
        json = telemetryJson,
        deviceModel = "samsung SM-A366E",
        hardware = "qcom",
        androidApi = 35,
        supportedAbis = "arm64-v8a",
      )
    assertEquals(8, parsed.cpuTotal)
    assertEquals(4, parsed.pCores)
    assertTrue(parsed.hasDotProd)
    assertFalse(parsed.hasI8mm)
    assertEquals(1, parsed.cores.size)
    assertEquals(1, parsed.thermals.size)

    val suiteJson =
      """
      {
        "threads": 4,
        "totalMs": 12.5,
        "results": [
          {"id": "arm_topo", "title": "ARM64 ISA", "passed": true, "durationMs": 1.2, "detail": "OK"}
        ]
      }
      """.trimIndent()
    val suite = EngineJsonParser.parseKernelSuite(suiteJson)
    assertTrue(suite.allPassed)
    assertEquals(4, suite.threads)
  }

  @Test
  fun `viewModel executes kernel suite and updates state`() = runTest {
    val fakeRepo =
      object : EngineRepository {
        override suspend fun getHardwareTelemetry(): Result<HardwareTelemetry> =
          Result.success(
            HardwareTelemetry(
              deviceModel = "SM-A366E",
              hardware = "qcom",
              androidApi = 35,
              supportedAbis = "arm64-v8a",
              arch = "arm64-v8a",
              hasNeon = true,
              hasFp16 = true,
              hasDotProd = true,
              hasI8mm = false,
              hasSve = false,
              sveLen = 0,
              hasSme = false,
              hasSme2 = false,
              cpuTotal = 8,
              pCores = 4,
              eCores = 4,
              isHeterogeneous = true,
              memTotalBytes = 6_000_000_000L,
              memFreeBytes = 1_000_000_000L,
              memAvailableBytes = 2_800_000_000L,
              ggmlFreeBytes = 2_800_000_000L,
              ggmlTotalBytes = 6_000_000_000L,
              cores = emptyList(),
              thermals = emptyList(),
            )
          )

        override suspend fun runKernelSuite(nThreads: Int): Result<KernelSuiteReport> =
          Result.success(
            KernelSuiteReport(
              threads = nThreads,
              totalMs = 8.4,
              results =
                listOf(
                  KernelTestCaseResult("arm_topo", "ARM64 ISA", true, 1.1, "P=4 E=4 DotProd=1")
                ),
            )
          )

        override suspend fun runCpuMicroBench(
          nThreads: Int,
          pinPCores: Boolean,
        ): Result<MicroBenchReport> =
          Result.success(MicroBenchReport(nThreads, pinPCores, emptyList(), 2800.0, 2790.0))

        override suspend fun runGgufBenchmark(
          uri: Uri,
          config: GgufBenchConfig,
        ): Result<GgufBenchReport> =
          Result.success(GgufBenchReport(true, 100.0, 42.0, 11.5, 512, 2800.0, 2200.0, ""))

        override suspend fun resolveDisplayName(uri: Uri): String = "model.gguf"
      }

    val vm = EngineViewModel(fakeRepo)
    advanceUntilIdle()
    assertEquals(4, vm.uiState.value.testThreads)

    vm.selectTab(AppTab.TESTS)
    vm.runKernelSuite()
    advanceUntilIdle()
    assertTrue(vm.uiState.value.suiteReport?.allPassed == true)
    assertTrue(vm.formatClipboardReport().contains("P=4, E=4"))
  }
}
