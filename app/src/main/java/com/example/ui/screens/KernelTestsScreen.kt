package com.example.ui.screens

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.spring
import androidx.compose.animation.fadeIn
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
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
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material.icons.filled.Error
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.outlined.Science
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import com.example.R
import com.example.model.KernelTestCaseResult
import com.example.ui.EngineUiState
import java.util.Locale

@Composable
fun KernelTestsScreen(
  uiState: EngineUiState,
  onSelectThreads: (Int) -> Unit,
  onRunSuite: () -> Unit,
  onCopyReport: () -> Unit,
  modifier: Modifier = Modifier,
) {
  Box(modifier = modifier.fillMaxSize(), contentAlignment = Alignment.TopCenter) {
    LazyColumn(
      modifier = Modifier.fillMaxSize().widthIn(max = 720.dp),
      contentPadding = PaddingValues(horizontal = 16.dp, vertical = 16.dp),
      verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
      item {
        SuiteControlCard(
          selectedThreads = uiState.testThreads,
          running = uiState.suiteRunning,
          hasReport = uiState.suiteReport != null,
          onSelectThreads = onSelectThreads,
          onRunSuite = onRunSuite,
          onCopyReport = onCopyReport,
        )
      }

      uiState.suiteError?.let { error ->
        item {
          Card(
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.errorContainer)
          ) {
            Text(
              text = error,
              color = MaterialTheme.colorScheme.onErrorContainer,
              style = MaterialTheme.typography.bodyMedium,
              modifier = Modifier.padding(16.dp),
            )
          }
        }
      }

      uiState.suiteReport?.let { report ->
        item {
          Surface(
            shape = MaterialTheme.shapes.medium,
            color =
              if (report.allPassed) MaterialTheme.colorScheme.primaryContainer
              else MaterialTheme.colorScheme.errorContainer,
            border =
              BorderStroke(
                1.dp,
                if (report.allPassed) MaterialTheme.colorScheme.primary
                else MaterialTheme.colorScheme.error,
              ),
          ) {
            Row(
              modifier = Modifier.fillMaxWidth().padding(16.dp),
              horizontalArrangement = Arrangement.SpaceBetween,
              verticalAlignment = Alignment.CenterVertically,
            ) {
              Column {
                Text(
                  text =
                    if (report.allPassed) stringResource(R.string.suite_all_passed)
                    else stringResource(R.string.suite_some_failed),
                  style = MaterialTheme.typography.titleMedium,
                  color =
                    if (report.allPassed) MaterialTheme.colorScheme.onPrimaryContainer
                    else MaterialTheme.colorScheme.onErrorContainer,
                )
                Text(
                  text =
                    String.format(
                      Locale.US,
                      "%d/%d testes • %d threads • %.1f ms total",
                      report.passedCount,
                      report.results.size,
                      report.threads,
                      report.totalMs,
                    ),
                  style = MaterialTheme.typography.labelMedium,
                  color =
                    if (report.allPassed) MaterialTheme.colorScheme.onPrimaryContainer
                    else MaterialTheme.colorScheme.onErrorContainer,
                )
              }
              Icon(
                imageVector = if (report.allPassed) Icons.Default.CheckCircle else Icons.Default.Error,
                contentDescription = stringResource(R.string.cd_suite_status),
                tint =
                  if (report.allPassed) MaterialTheme.colorScheme.primary
                  else MaterialTheme.colorScheme.error,
                modifier = Modifier.size(28.dp),
              )
            }
          }
        }

        items(report.results, key = { it.id }) { item ->
          AnimatedVisibility(
            visible = true,
            enter = fadeIn(animationSpec = spring(stiffness = Spring.StiffnessMediumLow)),
          ) {
            KernelTestResultCard(item)
          }
        }
      } ?: item {
        if (!uiState.suiteRunning) {
          EmptySuitePlaceholder()
        }
      }
    }
  }
}

@Composable
private fun SuiteControlCard(
  selectedThreads: Int,
  running: Boolean,
  hasReport: Boolean,
  onSelectThreads: (Int) -> Unit,
  onRunSuite: () -> Unit,
  onCopyReport: () -> Unit,
) {
  Card(
    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer),
    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
  ) {
    Column(modifier = Modifier.fillMaxWidth().padding(16.dp)) {
      Text(
        text = stringResource(R.string.kernel_suite_title),
        style = MaterialTheme.typography.titleMedium,
      )
      Spacer(modifier = Modifier.height(4.dp))
      Text(
        text = stringResource(R.string.kernel_suite_desc),
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
      Spacer(modifier = Modifier.height(12.dp))
      Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        listOf(2, 4, 8).forEach { t ->
          FilterChip(
            selected = selectedThreads == t,
            onClick = { onSelectThreads(t) },
            label = {
              Text(
                text = if (t == 4) "4T (P-cores)" else "${t}T",
                style = MaterialTheme.typography.labelMedium,
              )
            },
            modifier = Modifier.minimumInteractiveComponentSize().testTag("suite_threads_$t"),
          )
        }
      }
      Spacer(modifier = Modifier.height(12.dp))
      Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(10.dp),
      ) {
        Button(
          onClick = onRunSuite,
          enabled = !running,
          modifier = Modifier.weight(1f).minimumInteractiveComponentSize().testTag("run_suite_button"),
        ) {
          if (running) {
            CircularProgressIndicator(
              modifier = Modifier.size(18.dp),
              strokeWidth = 2.dp,
              color = MaterialTheme.colorScheme.onPrimary,
            )
            Spacer(modifier = Modifier.width(8.dp))
            Text(stringResource(R.string.running_tests))
          } else {
            Icon(Icons.Default.PlayArrow, contentDescription = null)
            Spacer(modifier = Modifier.width(6.dp))
            Text(stringResource(R.string.run_kernel_suite))
          }
        }
        if (hasReport) {
          OutlinedButton(
            onClick = onCopyReport,
            modifier = Modifier.minimumInteractiveComponentSize().testTag("copy_report_button"),
          ) {
            Icon(
              Icons.Default.ContentCopy,
              contentDescription = stringResource(R.string.cd_copy_report),
              modifier = Modifier.size(18.dp),
            )
          }
        }
      }
    }
  }
}

@Composable
private fun KernelTestResultCard(item: KernelTestCaseResult) {
  Card(
    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer),
    border =
      BorderStroke(
        1.dp,
        if (item.passed) MaterialTheme.colorScheme.outlineVariant
        else MaterialTheme.colorScheme.error,
      ),
  ) {
    Column(modifier = Modifier.fillMaxWidth().padding(14.dp)) {
      Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
      ) {
        Row(
          modifier = Modifier.weight(1f),
          verticalAlignment = Alignment.CenterVertically,
        ) {
          Icon(
            imageVector = if (item.passed) Icons.Default.CheckCircle else Icons.Default.Error,
            contentDescription = if (item.passed) "PASS" else "FAIL",
            tint =
              if (item.passed) MaterialTheme.colorScheme.primary
              else MaterialTheme.colorScheme.error,
            modifier = Modifier.size(18.dp),
          )
          Spacer(modifier = Modifier.width(8.dp))
          Text(text = item.title, style = MaterialTheme.typography.titleSmall)
        }
        Surface(
          shape = MaterialTheme.shapes.extraSmall,
          color = MaterialTheme.colorScheme.surfaceContainerHigh,
        ) {
          Text(
            text = String.format(Locale.US, "%.2f ms", item.durationMs),
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.secondary,
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
          )
        }
      }
      Spacer(modifier = Modifier.height(6.dp))
      Text(
        text = item.detail,
        style = MaterialTheme.typography.labelMedium,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
    }
  }
}

@Composable
private fun EmptySuitePlaceholder() {
  Card(
    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow),
    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
  ) {
    Column(
      modifier = Modifier.fillMaxWidth().padding(28.dp),
      horizontalAlignment = Alignment.CenterHorizontally,
    ) {
      Icon(
        imageVector = Icons.Outlined.Science,
        contentDescription = null,
        tint = MaterialTheme.colorScheme.secondary,
        modifier = Modifier.size(40.dp),
      )
      Spacer(modifier = Modifier.height(12.dp))
      Text(
        text = stringResource(R.string.empty_suite_title),
        style = MaterialTheme.typography.titleSmall,
      )
      Spacer(modifier = Modifier.height(4.dp))
      Text(
        text = stringResource(R.string.empty_suite_hint),
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
    }
  }
}
