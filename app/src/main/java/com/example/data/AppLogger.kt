package com.example.data

import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Writes diagnostic logs to Downloads/VexEngineLogs on Android 10+.
 * On older Android versions it uses the app-specific Downloads directory.
 */
object AppLogger {
  private const val TAG = "VexEngine"
  private val lock = Any()
  private val formatter = SimpleDateFormat("yyyy-MM-dd HH:mm:ss.SSS", Locale.US)
  private var stream: OutputStream? = null
  private var destination = "unavailable"

  fun initialize(context: Context) {
    synchronized(lock) {
      if (stream != null) return
      try {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
          val values = ContentValues().apply {
            put(MediaStore.Downloads.DISPLAY_NAME, "vex-engine-${System.currentTimeMillis()}.log")
            put(MediaStore.Downloads.MIME_TYPE, "text/plain")
            put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/VexEngineLogs")
          }
          val uri = context.contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
            ?: throw IllegalStateException("MediaStore não retornou URI para o arquivo de log")
          stream = context.contentResolver.openOutputStream(uri, "w")
            ?: throw IllegalStateException("Não foi possível abrir o arquivo de log")
          destination = "Downloads/VexEngineLogs"
        } else {
          val dir = File(context.getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS), "VexEngineLogs")
          if (!dir.exists() && !dir.mkdirs()) throw IllegalStateException("Não foi possível criar $dir")
          val file = File(dir, "vex-engine-${System.currentTimeMillis()}.log")
          stream = FileOutputStream(file, true)
          destination = file.absolutePath
        }
        writeLocked("INFO", "Logger iniciado. Destino: $destination")
      } catch (error: Throwable) {
        android.util.Log.e(TAG, "Falha ao iniciar logger em Downloads", error)
        stream = null
        destination = "falha ao criar arquivo em Downloads: ${error.message}"
      }
    }
  }

  fun info(message: String) = write("INFO", message)

  fun error(message: String, error: Throwable? = null) {
    val detail = if (error == null) message else "$message: ${error.stackTraceToString()}"
    write("ERROR", detail)
    android.util.Log.e(TAG, message, error)
  }

  fun location(): String = synchronized(lock) { destination }

  private fun write(level: String, message: String) {
    synchronized(lock) {
      val line = "[${formatter.format(Date())}] [$level] $message\n"
      android.util.Log.println(if (level == "ERROR") android.util.Log.ERROR else android.util.Log.INFO, TAG, message)
      try {
        stream?.write(line.toByteArray(Charsets.UTF_8))
        stream?.flush()
      } catch (error: Throwable) {
        android.util.Log.e(TAG, "Falha ao gravar log", error)
      }
    }
  }

  private fun writeLocked(level: String, message: String) {
    val line = "[${formatter.format(Date())}] [$level] $message\n"
    stream?.write(line.toByteArray(Charsets.UTF_8))
    stream?.flush()
  }
}
