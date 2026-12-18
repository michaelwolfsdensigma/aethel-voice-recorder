package org.aethel.voicenote

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.widget.Toast

/**
 * Invisible trampoline behind both the launcher icon and the widget.
 * Tap once to start recording, tap again to save. Being a (briefly) visible
 * activity is what lets Android start a microphone foreground service.
 */
class RecordActivity : Activity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (RecordService.isRecording) {
            send(RecordService.ACTION_STOP)
            finish()
            return
        }
        val missing = listOf(Manifest.permission.RECORD_AUDIO, Manifest.permission.POST_NOTIFICATIONS)
            .filter { checkSelfPermission(it) != PackageManager.PERMISSION_GRANTED }
        if (missing.isEmpty()) {
            send(RecordService.ACTION_START)
            finish()
        } else {
            requestPermissions(missing.toTypedArray(), REQ_PERMS)
        }
    }

    override fun onRequestPermissionsResult(code: Int, perms: Array<out String>, results: IntArray) {
        super.onRequestPermissionsResult(code, perms, results)
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
            send(RecordService.ACTION_START)
        } else {
            Toast.makeText(this, R.string.need_mic, Toast.LENGTH_LONG).show()
        }
        finish()
    }

    private fun send(action: String) {
        val i = Intent(this, RecordService::class.java).setAction(action)
        if (action == RecordService.ACTION_START) startForegroundService(i) else startService(i)
    }

    companion object {
        private const val REQ_PERMS = 1
    }
}
