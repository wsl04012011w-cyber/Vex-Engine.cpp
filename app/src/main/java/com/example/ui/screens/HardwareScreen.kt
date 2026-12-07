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
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Speed
import androidx.compose.material.icons.filled.Thermostat
import androidx.compose.material.icons.outlined.Cancel
import androidx.compose.material.icons.outlined.DeveloperBoard
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.example.R
import com.example.model.CoreInfo
import com.example.model.HardwareTelemetry
import com.example.ui.EngineUiState
import java.util.Locale

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun HardwareScreen(
  uiState: EngineUiState,
  onRefresh: () -> Unit,
  modifier: Modifier = Modifier,
) {
  Box(modifier = modifier.fillMaxSize(), contentAlignment = Alignment.TopCenter) {
    LazyColumn(
      modifier = Modifier.fillMaxSize().widthIn(max = 720.dp),
      contentPadding = PaddingValues(horizontal = 16.dp, vertical = 16.dp),
      verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
      item {
        DeviceHeaderCard(
          telemetry = uiState.telemetry,
          loading = uiState.telemetryLoading,
          onRefresh = onRefresh,
        )
      }

      uiState.telemetryError?.let { errorMsg ->
        item {
          Card(
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.errorContainer)
          ) {
            Text(
              text = errorMsg,
              color = MaterialTheme.colorScheme.onErrorContainer,
              style = MaterialTheme.typography.bodyMedium,
              modifier = Modifier.padding(16.dp),
            )
          }
        }
      }

      uiState.telemetry?.let { info ->
        item { MemoryBudgetCard(info = info) }

        item { IsaCapabilitiesCard(info = info) }

        if (info.cores.isNotEmpty()) {
          item { CpuTopologyCard(cores = info.cores) }
        }

        if (info.thermals.isNotEmpty()) {
          item { ThermalZonesCard(info = info) }
        }
      }
    }
  }
}

@Composable
private fun DeviceHeaderCard(
  telemetry: HardwareTelemetry?,
  loading: Boolean,
  onRefresh: () -> Unit,
) {
  Card(
    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer),
    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
  ) {
    Row(
      modifier = Modifier.fillMaxWidth().padding(16.dp),
      verticalAlignment = Alignment.CenterVertically,
    ) {
      Surface(
        shape = MaterialTheme.shapes.medium,
        color = MaterialTheme.colorScheme.primaryContainer,
        modifier = Modifier.size(48.dp),
      ) {
        Box(contentAlignment = Alignment.Center) {
          Icon(
            imageVector = Icons.Outlined.DeveloperBoard,
            contentDescription = stringResource(R.string.cd_soc_icon),
            tint = MaterialTheme.colorScheme.primary,
          )
        }
      }
      Spacer(modifier = Modifier.width(12.dp))
      Column(modifier = Modifier.weight(1f)) {
        Text(
          text = telemetry?.deviceModel ?: stringResource(R.string.loading_device),
          style = MaterialTheme.typography.titleMedium,
          color = MaterialTheme.colorScheme.onSurface,
        )
        Spacer(modifier = Modifier.height(2.dp))
        Text(
          text =
            if (telemetry != null) {
              "SoC: ${telemetry.hardware} • ${telemetry.arch} • API ${telemetry.androidApi}"
            } else {
              stringResource(R.string.detecting_hardware)
            },
          style = MaterialTheme.typography.labelMedium,
          color = MaterialTheme.colorScheme.secondary,
        )
        if (telemetry != null) {
          Spacer(modifier = Modifier.height(2.dp))
          Text(
            text = "ABIs: ${telemetry.supportedAbis}",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
          )
        }
      }
      if (loading) {
        CircularProgressIndicator(
          modifier = Modifier.size(28.dp),
          strokeWidth = 2.5.dp,
          color = MaterialTheme.colorScheme.primary,
        )
      } else {
        FilledTonalIconButton(
          onClick = onRefresh,
          modifier = Modifier.minimumInteractiveComponentSize().testTag("refresh_telemetry_button"),
        ) {
          Icon(
            imageVector = Icons.Default.Refresh,
            contentDescription = stringResource(R.string.cd_refresh_telemetry),
          )
        }
      }
    }
  }
}

@Composable
private fun MemoryBudgetCard(info: HardwareTelemetry) {
  val totalMb = info.memTotalBytes / (1024.0 * 1024.0)
  val availMb = info.memAvailableBytes / (1024.0 * 1024.0)
  val usedRatio =
    if (totalMb > 0.0) ((totalMb - availMb) / totalMb).toFloat().coerceIn(0f, 1f) else 0f

  Card(
    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer),
    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
  ) {
    Column(modifier = Modifier.fillMaxWidth().padding(16.dp)) {
      Row(verticalAlignment = Alignment.CenterVertically) {
        Icon(
          imageVector = Icons.Default.Memory,
          contentDescription = stringResource(R.string.cd_memory_icon),
          tint = MaterialTheme.colorScheme.primary,
          modifier = Modifier.size(20.dp),
        )
        Spacer(modifier = Modifier.width(8.dp))
        Text(
          text = stringResource(R.string.ram_budget_title),
          style = MaterialTheme.typography.titleSmall,
        )
      }
      Spacer(modifier = Modifier.height(12.dp))
      Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
      ) {
        Text(
          text = String.format(Locale.US, "Disponível: %.0f MiB", availMb),
          style = MaterialTheme.typography.labelLarge,
          color = MaterialTheme.colorScheme.primary,
        )
        Text(
          text = String.format(Locale.US, "Total: %.0f MiB", totalMb),
          style = MaterialTheme.typography.labelMedium,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
      }
      Spacer(modifier = Modifier.height(8.dp))
      LinearProgressIndicator(
        progress = { usedRatio },
        modifier = Modifier.fillMaxWidth().height(8.dp).clip(MaterialTheme.shapes.small),
        color =
          if (availMb < 1600.0) MaterialTheme.colorScheme.tertiary else MaterialTheme.colorScheme.primary,
        trackColor = MaterialTheme.colorScheme.surfaceContainerHigh,
      )
      Spacer(modifier = Modifier.height(8.dp))
      Text(
        text =
          String.format(
            Locale.US,
            "ggml_backend_dev_memory -> livre: %.0f MiB / total: %.0f MiB",
            info.ggmlFreeBytes / (1024.0 * 1024.0),
            info.ggmlTotalBytes / (1024.0 * 1024.0),
          ),
        style = MaterialTheme.typography.labelMedium,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
    }
  }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun IsaCapabilitiesCard(info: HardwareTelemetry) {
  Card(
    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer),
    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
  ) {
    Column(modifier = Modifier.fillMaxWidth().padding(16.dp)) {
      Text(
        text = stringResource(R.string.isa_features_title),
        style = MaterialTheme.typography.titleSmall,
      )
      Spacer(modifier = Modifier.height(4.dp))
      Text(
        text = stringResource(R.string.isa_features_subtitle),
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
      Spacer(modifier = Modifier.height(12.dp))
      FlowRow(
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
      ) {
        IsaBadge("NEON", info.hasNeon)
        IsaBadge("FP16", info.hasFp16)
        IsaBadge("DotProd", info.hasDotProd)
        IsaBadge("KleidiAI", info.hasKleidiai)
        IsaBadge("I8MM", info.hasI8mm)
        IsaBadge("SVE", info.hasSve)
        IsaBadge("SME", info.hasSme)
      }
      Spacer(modifier = Modifier.height(12.dp))
      Text(
        text =
          "Topologia: ${info.cpuTotal} núcleos (${info.pCores} P-cores / ${info.eCores} E-cores" +
            if (info.isHeterogeneous) " • big.LITTLE)" else " • homogêneo)",
        style = MaterialTheme.typography.labelMedium,
        color = MaterialTheme.colorScheme.secondary,
      )
    }
  }
}

@Composable
private fun IsaBadge(name: String, supported: Boolean) {
  Surface(
    shape = MaterialTheme.shapes.small,
    color =
      if (supported) MaterialTheme.colorScheme.primaryContainer
      else MaterialTheme.colorScheme.surfaceContainerHigh,
    border =
      BorderStroke(
        1.dp,
        if (supported) MaterialTheme.colorScheme.primary.copy(alpha = 0.55f)
        else MaterialTheme.colorScheme.outlineVariant,
      ),
  ) {
    Row(
      modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
      verticalAlignment = Alignment.CenterVertically,
    ) {
      Icon(
        imageVector = if (supported) Icons.Default.CheckCircle else Icons.Outlined.Cancel,
        contentDescription = "$name ${if (supported) "suportado" else "ausente"}",
        tint =
          if (supported) MaterialTheme.colorScheme.primary
          else MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = Modifier.size(14.dp),
      )
      Spacer(modifier = Modifier.width(6.dp))
      Text(
        text = name,
        style = MaterialTheme.typography.labelMedium,
        color =
          if (supported) MaterialTheme.colorScheme.onPrimaryContainer
          else MaterialTheme.colorScheme.onSurfaceVariant,
      )
    }
  }
}

@Composable
private fun CpuTopologyCard(cores: List<CoreInfo>) {
  Card(
    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer),
    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
  ) {
    Column(modifier = Modifier.fillMaxWidth().padding(16.dp)) {
      Row(verticalAlignment = Alignment.CenterVertically) {
        Icon(
          imageVector = Icons.Default.Speed,
          contentDescription = stringResource(R.string.cd_cpu_freq_icon),
          tint = MaterialTheme.colorScheme.secondary,
          modifier = Modifier.size(20.dp),
        )
        Spacer(modifier = Modifier.width(8.dp))
        Text(
          text = stringResource(R.string.cpu_cores_title),
          style = MaterialTheme.typography.titleSmall,
        )
      }
      Spacer(modifier = Modifier.height(10.dp))
      cores.forEach { core ->
        Row(
          modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp),
          horizontalArrangement = Arrangement.SpaceBetween,
          verticalAlignment = Alignment.CenterVertically,
        ) {
          Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
              text = "cpu${core.cpu}",
              style = MaterialTheme.typography.labelLarge,
              modifier = Modifier.width(48.dp),
            )
            Surface(
              shape = MaterialTheme.shapes.extraSmall,
              color =
                if (core.isPCore) MaterialTheme.colorScheme.primaryContainer
                else MaterialTheme.colorScheme.tertiaryContainer,
            ) {
              Text(
                text = if (core.isPCore) "P-CORE" else "E-CORE",
                style = MaterialTheme.typography.labelSmall,
                color =
                  if (core.isPCore) MaterialTheme.colorScheme.onPrimaryContainer
                  else MaterialTheme.colorScheme.onTertiaryContainer,
                modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp),
              )
            }
          }
          val maxMhz = if (core.maxFreqKHz > 0) "${core.maxFreqKHz / 1000} MHz max" else "n/d"
          val curMhz = if (core.curFreqKHz > 0) "${core.curFreqKHz / 1000} MHz" else ""
          Text(
            text = if (curMhz.isNotEmpty()) "$curMhz / $maxMhz" else maxMhz,
            style = MaterialTheme.typography.labelMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
          )
        }
      }
    }
  }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ThermalZonesCard(info: HardwareTelemetry) {
  Card(
    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer),
    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
  ) {
    Column(modifier = Modifier.fillMaxWidth().padding(16.dp)) {
      Row(verticalAlignment = Alignment.CenterVertically) {
        Icon(
          imageVector = Icons.Default.Thermostat,
          contentDescription = stringResource(R.string.cd_thermal_icon),
          tint = MaterialTheme.colorScheme.tertiary,
          modifier = Modifier.size(20.dp),
        )
        Spacer(modifier = Modifier.width(8.dp))
        Text(
          text = stringResource(R.string.thermal_zones_title),
          style = MaterialTheme.typography.titleSmall,
        )
      }
      Spacer(modifier = Modifier.height(10.dp))
      FlowRow(
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
      ) {
        info.thermals.take(8).forEach { zone ->
          Surface(
            shape = MaterialTheme.shapes.small,
            color = MaterialTheme.colorScheme.surfaceContainerHigh,
          ) {
            Text(
              text = String.format(Locale.US, "%s: %.1f°C", zone.name, zone.tempC),
              style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.Medium),
              modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
            )
          }
        }
      }
    }
  }
}
