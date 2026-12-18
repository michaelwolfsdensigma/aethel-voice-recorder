package org.aethel.voicenote

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.ContentValues
import android.content.Intent
import android.content.pm.ServiceInfo
import android.media.MediaRecorder
import android.media.MediaScannerConnection
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.os.IBinder
import android.os.ParcelFileDescriptor
import android.os.SystemClock
import android.provider.MediaStore
import android.widget.Toast
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Records one voice note as aethel_YYYYMMDD_HHMMSS.m4a into the phone's shared
 * storage: Recordings/Aethel Inbox on Android 12+, Music/Aethel Inbox before.
 * Until recording stops the file is hidden (MediaStore "pending" on Android 10+,
 * a dot-named .part file before), so a sync app never grabs half a note.
 */
class RecordService : Service() {

    private var recorder: MediaRecorder? = null
    private var pfd: ParcelFileDescriptor? = null
    private var uri: Uri? = null
    private var partFile: File? = null      // Android 8–9 only
    private var finalFile: File? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_START -> start()
            ACTION_STOP -> finish(keep = true)
            ACTION_DISCARD -> finish(keep = false)
            else -> if (recorder == null) stopSelf()
        }
        return START_NOT_STICKY
    }

    private fun start() {
        if (recorder != null) return
        startedAt = SystemClock.elapsedRealtime()
        if (Build.VERSION.SDK_INT >= 29) {
            startForeground(NOTIF_ID, buildNotification(), ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE)
        } else {
            startForeground(NOTIF_ID, buildNotification())
        }
        try {
            val name = "aethel_" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date()) + ".m4a"
            val fd = if (Build.VERSION.SDK_INT >= 29) openMediaStore(name) else openLegacy(name)
            pfd = fd
            val rec = if (Build.VERSION.SDK_INT >= 31) MediaRecorder(this) else @Suppress("DEPRECATION") MediaRecorder()
            recorder = rec.apply {
                setAudioSource(MediaRecorder.AudioSource.MIC)
                setOutputFormat(MediaRecorder.OutputFormat.MPEG_4)
                setAudioEncoder(MediaRecorder.AudioEncoder.AAC)
                setAudioChannels(1)
                setAudioSamplingRate(44_100)
                setAudioEncodingBitRate(96_000)
                setMaxDuration(MAX_DURATION_MS)
                setOnInfoListener { _, what, _ ->
                    if (what == MediaRecorder.MEDIA_RECORDER_INFO_MAX_DURATION_REACHED) finish(keep = true)
                }
                setOutputFile(fd.fileDescriptor)
                prepare()
                start()
            }
            isRecording = true
            RecordWidget.refreshAll(this)
        } catch (e: Exception) {
            toast(getString(R.string.failed, e.message ?: e.javaClass.simpleName))
            cleanup(keep = false)
        }
    }

    private fun openMediaStore(name: String): ParcelFileDescriptor {
        val values = ContentValues().apply {
            put(MediaStore.Audio.Media.DISPLAY_NAME, name)
            put(MediaStore.Audio.Media.MIME_TYPE, "audio/mp4")
            put(MediaStore.Audio.Media.RELATIVE_PATH, inboxPath())
            put(MediaStore.Audio.Media.IS_PENDING, 1)
        }
        val collection = MediaStore.Audio.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
        val u = contentResolver.insert(collection, values) ?: error("storage refused the new file")
        uri = u
        return contentResolver.openFileDescriptor(u, "w") ?: error("could not open the new file")
    }

    @Suppress("DEPRECATION")
    private fun openLegacy(name: String): ParcelFileDescriptor {
        val dir = File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_MUSIC), "Aethel Inbox")
        if (!dir.isDirectory && !dir.mkdirs()) error("could not create ${dir.path}")
        val part = File(dir, ".$name.part")
        partFile = part
        finalFile = File(dir, name)
        return ParcelFileDescriptor.open(part,
            ParcelFileDescriptor.MODE_CREATE or ParcelFileDescriptor.MODE_TRUNCATE or ParcelFileDescriptor.MODE_WRITE_ONLY)
    }

    private fun finish(keep: Boolean) {
        val r = recorder
        if (r == null) { cleanup(keep = false); return }
        var ok = keep
        try {
            r.stop()
        } catch (e: RuntimeException) {
            // stop() throws when almost nothing was captured
            if (keep) toast(getString(R.string.too_short))
            ok = false
        }
        val seconds = (SystemClock.elapsedRealtime() - startedAt) / 1000
        cleanup(keep = ok)
        when {
            ok -> toast(getString(R.string.saved, "%d:%02d".format(seconds / 60, seconds % 60)))
            !keep -> toast(getString(R.string.discarded))
        }
    }

    private fun cleanup(keep: Boolean) {
        runCatching { recorder?.release() }
        recorder = null
        runCatching { pfd?.close() }
        pfd = null
        uri?.let { u ->
            runCatching {
                if (keep) {
                    contentResolver.update(u, ContentValues().apply {
                        put(MediaStore.Audio.Media.IS_PENDING, 0)
                    }, null, null)
                } else {
                    contentResolver.delete(u, null, null)
                }
            }
        }
        uri = null
        partFile?.let { part ->
            val dest = finalFile
            if (keep && dest != null && part.renameTo(dest)) {
                MediaScannerConnection.scanFile(this, arrayOf(dest.path), arrayOf("audio/mp4"), null)
            } else {
                part.delete()
            }
        }
        partFile = null
        finalFile = null
        isRecording = false
        RecordWidget.refreshAll(this)
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        if (recorder != null) finish(keep = true)
        isRecording = false
        RecordWidget.refreshAll(this)
        super.onDestroy()
    }

    private fun buildNotification(): Notification {
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(
            NotificationChannel(CHANNEL, getString(R.string.channel_name), NotificationManager.IMPORTANCE_LOW)
        )
        fun action(a: String, req: Int) = PendingIntent.getService(
            this, req, Intent(this, RecordService::class.java).setAction(a),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val builder = Notification.Builder(this, CHANNEL)
            .setSmallIcon(R.drawable.ic_notif)
            .setContentTitle(getString(R.string.notif_title))
            .setContentText(getString(R.string.notif_text))
            .setUsesChronometer(true)
            .setWhen(System.currentTimeMillis())
            .setOngoing(true)
            .addAction(Notification.Action.Builder(null, getString(R.string.action_stop), action(ACTION_STOP, 1)).build())
            .addAction(Notification.Action.Builder(null, getString(R.string.action_discard), action(ACTION_DISCARD, 2)).build())
        if (Build.VERSION.SDK_INT >= 31) builder.setForegroundServiceBehavior(Notification.FOREGROUND_SERVICE_IMMEDIATE)
        return builder.build()
    }

    private fun toast(msg: String) = Toast.makeText(applicationContext, msg, Toast.LENGTH_SHORT).show()

    companion object {
        const val ACTION_START = "org.aethel.voicenote.START"
        const val ACTION_STOP = "org.aethel.voicenote.STOP"
        const val ACTION_DISCARD = "org.aethel.voicenote.DISCARD"
        /** Where notes land in shared storage; Recordings/ only exists from Android 12. */
        fun inboxPath() = if (Build.VERSION.SDK_INT >= 31) "Recordings/Aethel Inbox/" else "Music/Aethel Inbox/"
        private const val CHANNEL = "recording"
        private const val NOTIF_ID = 7
        private const val MAX_DURATION_MS = 60 * 60 * 1000   // one hour safety stop

        @Volatile var isRecording = false
            private set
        @Volatile var startedAt = 0L
            private set
    }
}
