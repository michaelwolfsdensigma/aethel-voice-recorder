package org.aethel.voicenote

import android.app.PendingIntent
import android.appwidget.AppWidgetManager
import android.appwidget.AppWidgetProvider
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.view.View
import android.widget.RemoteViews

/** One-tap Home Screen button: tap to record, tap again to save. */
class RecordWidget : AppWidgetProvider() {

    override fun onUpdate(context: Context, manager: AppWidgetManager, ids: IntArray) {
        manager.updateAppWidget(ids, views(context))
    }

    companion object {
        fun refreshAll(context: Context) {
            val manager = AppWidgetManager.getInstance(context)
            val ids = manager.getAppWidgetIds(ComponentName(context, RecordWidget::class.java))
            if (ids.isNotEmpty()) manager.updateAppWidget(ids, views(context))
        }

        private fun views(context: Context): RemoteViews {
            val recording = RecordService.isRecording
            val tap = PendingIntent.getActivity(
                context, 0,
                Intent(context, RecordActivity::class.java)
                    .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_NO_ANIMATION),
                PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
            )
            return RemoteViews(context.packageName, R.layout.widget_record).apply {
                setOnClickPendingIntent(R.id.widget_root, tap)
                setImageViewResource(
                    R.id.widget_icon,
                    if (recording) R.drawable.ic_widget_recording else R.drawable.ic_widget_idle
                )
                setTextViewText(
                    R.id.widget_label,
                    context.getString(if (recording) R.string.widget_recording else R.string.widget_idle)
                )
                setChronometer(R.id.widget_timer, RecordService.startedAt, null, recording)
                setViewVisibility(R.id.widget_timer, if (recording) View.VISIBLE else View.GONE)
            }
        }
    }
}
