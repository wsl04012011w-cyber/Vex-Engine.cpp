package com.example.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Bolt
import androidx.compose.material.icons.filled.FolderOpen
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.outlined.Tune
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import com.example.R
import com.example.model.MicroBenchReport
import com.example.model.RepackMode
import com.example.ui.EngineUiState
import java.util.Locale

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun BenchmarkScreen(
  uiState: EngineUiState,
  onRunMicroBench: () -> Unit,
  onPickGguf: () -> Unit,
  onToggleThreads: (Int) -> Unit,
  onToggleUbatch: (Int) -> Unit,
  onSelectRepackMode: (RepackMode) -> Unit,
  onToggleKvQ8: (Boolean) -> Unit,
  onToggleTuningSweep: (Boolean) -> Unit = {},
  onRunGgufBench: () -> Unit,
  modifier: Modifier = Modifier,
) {
  Box(modifier = modifier.fillMaxSize(), contentAlignment = Alignment.TopCenter) {
    LazyColumn(
      modifier = Modifier.fillMaxSize().widthIn(max = 720.dp),
      contentPadding = PaddingValues(horizontal = 16.dp, vertical = 16.dp),
      verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
      item {
        MicroBenchControlCard(
          running = uiState.microBenchRunning,
          onRunMicroBench = onRunMicroBench,
        )
      }

      uiState.microBenchError?.let { err ->
        item {
          Card(
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.errorContainer)
          ) {
            Text(
              text = err,
              color = MaterialTheme.colorScheme.onErrorContainer,
              style = MaterialTheme.typography.bodyMedium,
              modifier = Modifier.padding(16.dp),
            )
          }
        }
      }

      uiState.microBenchPCoresReport?.let { pReport ->
        item {
          MicroBenchComparisonCard(
            pReport = pReport,
            allReport = uiState.microBenchAllCoresReport,
          )
        }
      }

      item {
        GgufBenchCard(
          uiState = uiState,
          onPickGguf = onPickGguf,
          onToggleThreads = onToggleThreads,
          onToggleUbatch = onToggleUbatch,
          onSelectRepackMode = onSelectRepackMode,
          onToggleKvQ8 = onToggleKvQ8,
          onToggleTuningSweep = onToggleTuningSweep,
          onRunGgufBench = onRunGgufBench,
        )
      }
    }
  }
}

@Composable
private fun MicroBenchControlCard(running: Boolean, onRunMicroBench: () -> Unit) {
  Card(
    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer),
    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
  ) {
    Column(modifier = Modifier.fillMaxWidth().padding(16.dp)) {
      Row(verticalAlignment = Alignment.CenterVertically) {
        Icon(
          imageVector = Icons.Default.Bolt,
          contentDescription = null,
          tint = MaterialTheme.colorScheme.primary,
          modifier = Modifier.size(20.dp),
        )
        Spacer(modifier = Modifier.width(8.dp))
        Text(
          text = stringResource(R.string.microbench_title),
          style = MaterialTheme.typography.titleMedium,
        )
      }
      Spacer(modifier = Modifier.height(6.dp))
      Text(
        text = stringResource(R.string.microbench_desc),
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
      Spacer(modifier = Modifier.height(12.dp))
      Button(
        onClick = onRunMicroBench,
        enabled = !running,
        modifier = Modifier.fillMaxWidth().minimumInteractiveComponentSize().testTag("run_microbench_button"),
      ) {
        if (running) {
          CircularProgressIndicator(
            modifier = Modifier.size(18.dp),
            strokeWidth = 2.dp,
            color = MaterialTheme.colorScheme.onPrimary,
          )
          Spacer(modifier = Modifier.width(8.dp))
          Text(stringResource(R.string.running_microbench))
        } else {
          Icon(Icons.Default.PlayArrow, contentDescription = null)
          Spacer(modifier = Modifier.width(6.dp))
          Text(stringResource(R.string.run_microbench_cta))
        }
      }
    }
  }
}

@Composable
private fun MicroBenchComparisonCard(pReport: MicroBenchReport, allReport: MicroBenchReport?) {
  Card(
    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer),
    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
  ) {
    Column(modifier = Modifier.fillMaxWidth().padding(16.dp)) {
      Text(
        text = "Comparativo P-cores (${pReport.threads}T) vs Todos (${allReport?.threads ?: pReport.threads}T)",
        style = MaterialTheme.typography.titleSmall,
        color = MaterialTheme.colorScheme.primary,
      )
      Spacer(modifier = Modifier.height(10.dp))
      pReport.entries.forEachIndexed { idx, pEntry ->
        val allEntry = allReport?.entries?.getOrNull(idx)
        Surface(
          shape = MaterialTheme.shapes.small,
          color = MaterialTheme.colorScheme.surfaceContainerHigh,
          modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp),
        ) {
          Column(modifier = Modifier.padding(10.dp)) {
            Text(text = pEntry.label, style = MaterialTheme.typography.labelLarge)
            Spacer(modifier = Modifier.height(4.dp))
            Row(
              modifier = Modifier.fillMaxWidth(),
              horizontalArrangement = Arrangement.SpaceBetween,
            ) {
              Text(
                text = String.format(Locale.US, "P-cores: %.2f ms (%.1f GF/s)", pEntry.msPerIter, pEntry.gflops),
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.primary,
              )
              if (allEntry != null) {
                Text(
                  text = String.format(Locale.US, "All: %.2f ms (%.1f GF/s)", allEntry.msPerIter, allEntry.gflops),
                  style = MaterialTheme.typography.labelMedium,
                  color = MaterialTheme.colorScheme.secondary,
                )
              }
            }
          }
        }
      }
      Spacer(modifier = Modifier.height(6.dp))
      Text(
        text =
          String.format(
            Locale.US,
            "RAM livre: %.0f MiB -> %.0f MiB",
            pReport.memAvailBeforeMb,
            (allReport ?: pReport).memAvailAfterMb,
          ),
        style = MaterialTheme.typography.labelSmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
    }
  }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun GgufBenchCard(
  uiState: EngineUiState,
  onPickGguf: () -> Unit,
  onToggleThreads: (Int) -> Unit,
  onToggleUbatch: (Int) -> Unit,
  onSelectRepackMode: (RepackMode) -> Unit,
  onToggleKvQ8: (Boolean) -> Unit,
  onToggleTuningSweep: (Boolean) -> Unit = {},
  onRunGgufBench: () -> Unit,
) {
  val cfg = uiState.ggufConfig
  Card(
    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer),
    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
  ) {
    Column(modifier = Modifier.fillMaxWidth().padding(16.dp)) {
      Row(verticalAlignment = Alignment.CenterVertically) {
        Icon(
          imageVector = Icons.Outlined.Tune,
          contentDescription = null,
          tint = MaterialTheme.colorScheme.secondary,
          modifier = Modifier.size(20.dp),
        )
        Spacer(modifier = Modifier.width(8.dp))
        Text(
          text = stringResource(R.string.gguf_bench_title),
          style = MaterialTheme.typography.titleMedium,
        )
      }
      Spacer(modifier = Modifier.height(4.dp))
      Text(
        text = stringResource(R.string.gguf_bench_desc),
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
      Spacer(modifier = Modifier.height(12.dp))
      OutlinedButton(
        onClick = onPickGguf,
        modifier = Modifier.fillMaxWidth().minimumInteractiveComponentSize().testTag("pick_gguf_button"),
      ) {
        Icon(Icons.Default.FolderOpen, contentDescription = null)
        Spacer(modifier = Modifier.width(8.dp))
        Text(uiState.selectedModelName ?: stringResource(R.string.select_gguf_file))
      }

      Spacer(modifier = Modifier.height(12.dp))
      Text(text = "Threads / Micro-batch", style = MaterialTheme.typography.labelMedium)
      FlowRow(
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
      ) {
        FilterChip(
          selected = cfg.threads == 2,
          onClick = { onToggleThreads(2) },
          label = { Text("2T") },
          modifier = Modifier.minimumInteractiveComponentSize().testTag("gguf_threads_2"),
        )
        FilterChip(
          selected = cfg.threads == 3,
          onClick = { onToggleThreads(3) },
          label = { Text("3T") },
          modifier = Modifier.minimumInteractiveComponentSize().testTag("gguf_threads_3"),
        )
        FilterChip(
          selected = cfg.threads == 4,
          onClick = { onToggleThreads(4) },
          label = { Text("4T P-cores") },
          modifier = Modifier.minimumInteractiveComponentSize().testTag("gguf_threads_4"),
        )
        FilterChip(
          selected = cfg.threads == 8,
          onClick = { onToggleThreads(8) },
          label = { Text("8T Todos") },
          modifier = Modifier.minimumInteractiveComponentSize().testTag("gguf_threads_8"),
        )
        FilterChip(
          selected = cfg.nUbatch == 256,
          onClick = { onToggleUbatch(256) },
          label = { Text("ub=256") },
          modifier = Modifier.minimumInteractiveComponentSize().testTag("gguf_ubatch_256"),
        )
        FilterChip(
          selected = cfg.nUbatch == 512,
          onClick = { onToggleUbatch(512) },
          label = { Text("ub=512") },
          modifier = Modifier.minimumInteractiveComponentSize().testTag("gguf_ubatch_512"),
        )
      }

      Spacer(modifier = Modifier.height(8.dp))
      Text(text = "Estratégia mmap / CPU Repack (~2.8 GB budget)", style = MaterialTheme.typography.labelMedium)
      FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        FilterChip(
          selected = cfg.repackMode == RepackMode.AUTO,
          onClick = { onSelectRepackMode(RepackMode.AUTO) },
          label = { Text("Auto") },
          modifier = Modifier.minimumInteractiveComponentSize().testTag("repack_auto"),
        )
        FilterChip(
          selected = cfg.repackMode == RepackMode.ZERO_COPY_MMAP,
          onClick = { onSelectRepackMode(RepackMode.ZERO_COPY_MMAP) },
          label = { Text("Zero-Copy mmap") },
          modifier = Modifier.minimumInteractiveComponentSize().testTag("repack_zero"),
        )
        FilterChip(
          selected = cfg.repackMode == RepackMode.FORCE_REPACK,
          onClick = { onSelectRepackMode(RepackMode.FORCE_REPACK) },
          label = { Text("Forçar Repack") },
          modifier = Modifier.minimumInteractiveComponentSize().testTag("repack_force"),
        )
      }

      Spacer(modifier = Modifier.height(8.dp))
      Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
      ) {
        Column(modifier = Modifier.weight(1f)) {
          Text(text = "KV Cache Quantizado (Q8_0)", style = MaterialTheme.typography.bodyMedium)
          Text(
            text = "Economiza ~45% da RAM do KV Cache",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
          )
        }
        Switch(
          checked = cfg.quantKvQ8,
          onCheckedChange = onToggleKvQ8,
          modifier = Modifier.minimumInteractiveComponentSize().testTag("kv_q8_switch"),
        )
      }

      Spacer(modifier = Modifier.height(8.dp))
      Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
      ) {
        Column(modifier = Modifier.weight(1f)) {
          Text(text = "Varredura de tuning", style = MaterialTheme.typography.bodyMedium)
          Text(
            text = "Testa threads, prioridade, yield e pinning (+1-2 min)",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
          )
        }
        Switch(
          checked = cfg.tuningSweep,
          onCheckedChange = onToggleTuningSweep,
          modifier = Modifier.minimumInteractiveComponentSize().testTag("tuning_sweep_switch"),
        )
      }

      Spacer(modifier = Modifier.height(12.dp))
      Button(
        onClick = onRunGgufBench,
        enabled = uiState.selectedModelUri != null && !uiState.ggufBenchRunning,
        modifier = Modifier.fillMaxWidth().minimumInteractiveComponentSize().testTag("run_gguf_bench_button"),
      ) {
        if (uiState.ggufBenchRunning) {
          CircularProgressIndicator(
            modifier = Modifier.size(18.dp),
            strokeWidth = 2.dp,
            color = MaterialTheme.colorScheme.onPrimary,
          )
          Spacer(modifier = Modifier.width(8.dp))
          Text(stringResource(R.string.running_gguf_bench))
        } else {
          Icon(Icons.Default.PlayArrow, contentDescription = null)
          Spacer(modifier = Modifier.width(6.dp))
          Text(stringResource(R.string.run_gguf_bench_cta))
        }
      }

      uiState.ggufBenchError?.let { err ->
        Spacer(modifier = Modifier.height(10.dp))
        Text(
          text = err,
          style = MaterialTheme.typography.bodySmall,
          color = MaterialTheme.colorScheme.error,
        )
      }

      uiState.ggufBenchReport?.takeIf { it.ok }?.let { rep ->
        Spacer(modifier = Modifier.height(12.dp))
        Surface(
          shape = MaterialTheme.shapes.small,
          color = MaterialTheme.colorScheme.primaryContainer,
          modifier = Modifier.fillMaxWidth(),
        ) {
          Column(modifier = Modifier.padding(12.dp)) {
            Text(
              text = String.format(Locale.US, "Prefill: %.2f tok/s  |  Decode: %.2f tok/s", rep.ppTokPerSec, rep.tgTokPerSec),
              style = MaterialTheme.typography.labelLarge,
              color = MaterialTheme.colorScheme.onPrimaryContainer,
            )
            Spacer(modifier = Modifier.height(4.dp))
            Text(
              text =
                String.format(
                  Locale.US,
                  "Load: %.0f ms • ubatch real: %d • RAM livre: %.0f -> %.0f MiB",
                  rep.loadMs,
                  rep.actualUbatch,
                  rep.memAvailBeforeMb,
                  rep.memAvailAfterMb,
                ),
              style = MaterialTheme.typography.labelMedium,
              color = MaterialTheme.colorScheme.onPrimaryContainer,
            )
            Spacer(modifier = Modifier.height(4.dp))
            Text(
              text =
                String.format(
                  Locale.US,
                  "Prefill frio: %.2f tok/s • Decode mediana: %.2f tok/s • threads batch: %d",
                  rep.ppColdTokPerSec,
                  rep.tgMedianTokPerSec,
                  rep.nThreadsBatch,
                ),
              style = MaterialTheme.typography.labelMedium,
              color = MaterialTheme.colorScheme.onPrimaryContainer,
            )
            Text(
              text = String.format(Locale.US, "Prefill sem tiling L2 (A/B): %.2f tok/s", rep.ppUntiledTokPerSec),
              style = MaterialTheme.typography.labelMedium,
              color = MaterialTheme.colorScheme.onPrimaryContainer,
            )
            Text(
              text = String.format(Locale.US, "THP: %s • huge pages: %.0f MiB", rep.thpMode, rep.anonHugeMb),
              style = MaterialTheme.typography.labelMedium,
              color = MaterialTheme.colorScheme.onPrimaryContainer,
            )
            if (rep.sweepBestDecode.isNotEmpty()) {
              Text(
                text = "Melhor decode (sweep): ${rep.sweepBestDecode}",
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onPrimaryContainer,
              )
            }
            if (rep.sweepBestPrefill.isNotEmpty()) {
              Text(
                text = "Melhor prefill (sweep): ${rep.sweepBestPrefill}",
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onPrimaryContainer,
              )
            }
          }
        }
      }
    }
  }
}
