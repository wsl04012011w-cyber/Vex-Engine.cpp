package com.example.model

import org.json.JSONObject

data class CoreInfo(
  val cpu: Int,
  val isPCore: Boolean,
  val maxFreqKHz: Long,
  val curFreqKHz: Long,
)

data class ThermalZoneInfo(
  val name: String,
  val tempC: Double,
)

data class HardwareTelemetry(
  val deviceModel: String,
  val hardware: String,
  val androidApi: Int,
  val supportedAbis: String,
  val arch: String,
  val hasNeon: Boolean,
  val hasFp16: Boolean,
  val hasDotProd: Boolean,
  val hasI8mm: Boolean,
  val hasSve: Boolean,
  val sveLen: Int,
  val hasSme: Boolean,
  val hasSme2: Boolean,
  val cpuTotal: Int,
  val pCores: Int,
  val eCores: Int,
  val isHeterogeneous: Boolean,
  val memTotalBytes: Long,
  val memFreeBytes: Long,
  val memAvailableBytes: Long,
  val ggmlFreeBytes: Long,
  val ggmlTotalBytes: Long,
  val cores: List<CoreInfo>,
  val thermals: List<ThermalZoneInfo>,
  val hasKleidiai: Boolean = false,
)

data class KernelTestCaseResult(
  val id: String,
  val title: String,
  val passed: Boolean,
  val durationMs: Double,
  val detail: String,
)

data class KernelSuiteReport(
  val threads: Int,
  val totalMs: Double,
  val results: List<KernelTestCaseResult>,
) {
  val passedCount: Int get() = results.count { it.passed }
  val allPassed: Boolean get() = results.isNotEmpty() && passedCount == results.size
}

data class MicroBenchEntry(
  val label: String,
  val msPerIter: Double,
  val gflops: Double,
  val error: String,
)

data class MicroBenchReport(
  val threads: Int,
  val pinPCores: Boolean,
  val entries: List<MicroBenchEntry>,
  val memAvailBeforeMb: Double,
  val memAvailAfterMb: Double,
)

enum class RepackMode(val nativeValue: Int) {
  AUTO(-1),
  ZERO_COPY_MMAP(0),
  FORCE_REPACK(1),
}

data class GgufBenchConfig(
  // Decode is memory-bound: on the Galaxy A36 2 threads beat 3 and 4 (11.2 vs 10.3 vs 9.0 tok/s).
  // Prefill still runs on max(threads, 4) P-core threads (n_threads_batch in the JNI runner).
  val threads: Int = 2,
  val pinPCores: Boolean = true,
  val nBatch: Int = 512,
  val nUbatch: Int = 512,
  val nPrompt: Int = 128,
  val nGen: Int = 64,
  val repackMode: RepackMode = RepackMode.AUTO,
  val quantKvQ8: Boolean = false,
  // Sweeps threads/priority/barrier-yield/pinning/GEMV chunking after the normal run (~1-2 min).
  val tuningSweep: Boolean = false,
)

data class GgufBenchReport(
  val ok: Boolean,
  val loadMs: Double,
  val ppTokPerSec: Double,
  val tgTokPerSec: Double,
  val actualUbatch: Int,
  val memAvailBeforeMb: Double,
  val memAvailAfterMb: Double,
  val error: String,
  val ppColdTokPerSec: Double = 0.0,
  val ppUntiledTokPerSec: Double = 0.0,
  val tgMedianTokPerSec: Double = 0.0,
  val nThreadsBatch: Int = 0,
  val thpMode: String = "",
  val anonHugeMb: Double = 0.0,
  val sweepBestDecode: String = "",
  val sweepBestPrefill: String = "",
)

object EngineJsonParser {
  fun parseTelemetry(
    json: String,
    deviceModel: String,
    hardware: String,
    androidApi: Int,
    supportedAbis: String,
  ): HardwareTelemetry {
    val obj = JSONObject(json)
    val coresArr = obj.optJSONArray("cores")
    val cores = buildList {
      if (coresArr != null) {
        for (i in 0 until coresArr.length()) {
          val c = coresArr.getJSONObject(i)
          add(
            CoreInfo(
              cpu = c.optInt("cpu", i),
              isPCore = c.optBoolean("isPCore", false),
              maxFreqKHz = c.optLong("maxFreqKHz", 0L),
              curFreqKHz = c.optLong("curFreqKHz", 0L),
            )
          )
        }
      }
    }
    val thermArr = obj.optJSONArray("thermals")
    val thermals = buildList {
      if (thermArr != null) {
        for (i in 0 until thermArr.length()) {
          val t = thermArr.getJSONObject(i)
          add(
            ThermalZoneInfo(
              name = t.optString("name", "zone$i"),
              tempC = t.optDouble("tempC", 0.0),
            )
          )
        }
      }
    }
    return HardwareTelemetry(
      deviceModel = deviceModel,
      hardware = hardware,
      androidApi = androidApi,
      supportedAbis = supportedAbis,
      arch = obj.optString("arch", "unknown"),
      hasNeon = obj.optBoolean("hasNeon", false),
      hasFp16 = obj.optBoolean("hasFp16", false),
      hasDotProd = obj.optBoolean("hasDotProd", false),
      hasI8mm = obj.optBoolean("hasI8mm", false),
      hasSve = obj.optBoolean("hasSve", false),
      sveLen = obj.optInt("sveLen", 0),
      hasSme = obj.optBoolean("hasSme", false),
      hasSme2 = obj.optBoolean("hasSme2", false),
      cpuTotal = obj.optInt("cpuTotal", 0),
      pCores = obj.optInt("pCores", 0),
      eCores = obj.optInt("eCores", 0),
      isHeterogeneous = obj.optBoolean("isHeterogeneous", false),
      memTotalBytes = obj.optLong("memTotalBytes", 0L),
      memFreeBytes = obj.optLong("memFreeBytes", 0L),
      memAvailableBytes = obj.optLong("memAvailableBytes", 0L),
      ggmlFreeBytes = obj.optLong("ggmlFreeBytes", 0L),
      ggmlTotalBytes = obj.optLong("ggmlTotalBytes", 0L),
      cores = cores,
      thermals = thermals,
      hasKleidiai = obj.optBoolean("hasKleidiai", false),
    )
  }

  fun parseKernelSuite(json: String): KernelSuiteReport {
    val obj = JSONObject(json)
    val arr = obj.optJSONArray("results")
    val list = buildList {
      if (arr != null) {
        for (i in 0 until arr.length()) {
          val r = arr.getJSONObject(i)
          add(
            KernelTestCaseResult(
              id = r.optString("id", "case_$i"),
              title = r.optString("title", ""),
              passed = r.optBoolean("passed", false),
              durationMs = r.optDouble("durationMs", 0.0),
              detail = r.optString("detail", ""),
            )
          )
        }
      }
    }
    return KernelSuiteReport(
      threads = obj.optInt("threads", 4),
      totalMs = obj.optDouble("totalMs", 0.0),
      results = list,
    )
  }

  fun parseMicroBench(json: String): MicroBenchReport {
    val obj = JSONObject(json)
    val arr = obj.optJSONArray("entries")
    val entries = buildList {
      if (arr != null) {
        for (i in 0 until arr.length()) {
          val e = arr.getJSONObject(i)
          add(
            MicroBenchEntry(
              label = e.optString("label", ""),
              msPerIter = e.optDouble("msPerIter", 0.0),
              gflops = e.optDouble("gflops", 0.0),
              error = e.optString("error", ""),
            )
          )
        }
      }
    }
    return MicroBenchReport(
      threads = obj.optInt("threads", 4),
      pinPCores = obj.optBoolean("pinPCores", true),
      entries = entries,
      memAvailBeforeMb = obj.optDouble("memAvailBeforeMb", 0.0),
      memAvailAfterMb = obj.optDouble("memAvailAfterMb", 0.0),
    )
  }

  fun parseGgufBench(json: String): GgufBenchReport {
    val obj = JSONObject(json)
    return GgufBenchReport(
      ok = obj.optBoolean("ok", false),
      loadMs = obj.optDouble("loadMs", 0.0),
      ppTokPerSec = obj.optDouble("ppTokPerSec", 0.0),
      tgTokPerSec = obj.optDouble("tgTokPerSec", 0.0),
      actualUbatch = obj.optInt("actualUbatch", 0),
      memAvailBeforeMb = obj.optDouble("memAvailBeforeMb", 0.0),
      memAvailAfterMb = obj.optDouble("memAvailAfterMb", 0.0),
      error = obj.optString("error", ""),
      ppColdTokPerSec = obj.optDouble("ppColdTokPerSec", 0.0),
      ppUntiledTokPerSec = obj.optDouble("ppUntiledTokPerSec", 0.0),
      tgMedianTokPerSec = obj.optDouble("tgMedianTokPerSec", 0.0),
      nThreadsBatch = obj.optInt("nThreadsBatch", 0),
      thpMode = obj.optString("thpMode", ""),
      anonHugeMb = obj.optDouble("anonHugeMb", 0.0),
      sweepBestDecode = bestSweepEntry(obj, "decode", "medTokPerSec"),
      sweepBestPrefill = bestSweepEntry(obj, "prefill", "bestTokPerSec"),
    )
  }

  private fun bestSweepEntry(obj: JSONObject, phase: String, metric: String): String {
    val arr = obj.optJSONArray("tuningSweep") ?: return ""
    var best: JSONObject? = null
    for (i in 0 until arr.length()) {
      val e = arr.optJSONObject(i) ?: continue
      if (e.optString("phase") != phase) continue
      if (best == null || e.optDouble(metric, 0.0) > best.optDouble(metric, 0.0)) best = e
    }
    val b = best ?: return ""
    val prio = when (b.optInt("prio")) { 1 -> "MEDIUM"; 2 -> "HIGH"; 3 -> "REALTIME"; else -> b.optInt("prio").toString() }
    return String.format(
      java.util.Locale.US,
      "%.2f tok/s • %dT %s yield=%s%s%s nice=%d",
      b.optDouble(metric, 0.0),
      b.optInt("threads"),
      prio,
      if (b.optInt("yieldLog2") == 0) "off" else "2^" + b.optInt("yieldLog2"),
      if (b.optBoolean("strict")) " strict" else "",
      if (b.optInt("gemvMult") > 0) " gemv×" + b.optInt("gemvMult") else "",
      b.optInt("nice"),
    )
  }
}
