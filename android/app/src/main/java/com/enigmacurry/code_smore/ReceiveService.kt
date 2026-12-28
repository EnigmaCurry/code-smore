package com.enigmacurry.code_smore

import android.app.Application
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.IBinder
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat

class App : Application() {
    /** For as long as the process lives, whatever becomes of the screen. */
    val session by lazy { Session(this) }
}

/**
 * Does nothing itself: while it runs, with its notification, Android lets the app go on recording
 * when the screen is off or another app is in front.
 */
class ReceiveService : Service() {
    private val session get() = (application as App).session
    private var awake: PowerManager.WakeLock? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == STOP) session.stop()
        if (!session.live) { stopSelf(); return START_NOT_STICKY }
        try {
            ServiceCompat.startForeground(this, RECEIVING, receiving(), ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE)
        } catch (e: RuntimeException) {         // SecurityException, or not allowed from the background
            session.problem = "Receiving will stop when the screen goes off: ${e.message}"
            stopSelf()
            return START_NOT_STICKY
        }
        if (awake == null) awake = getSystemService(PowerManager::class.java).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "code-smore:receive").also {
            @Suppress("WakelockTimeout") it.acquire()       // until the user stops it
        }
        return START_NOT_STICKY
    }

    /** Swiped away from the recent apps. */
    override fun onTaskRemoved(rootIntent: Intent?) = session.stop()

    override fun onDestroy() {
        awake?.release()
        awake = null
    }

    private fun receiving(): Notification {
        val stop = PendingIntent.getService(this, 1, Intent(this, ReceiveService::class.java).setAction(STOP), PendingIntent.FLAG_IMMUTABLE)
        return builder(this).setContentTitle("Receiving").setContentText(session.source?.let(session::name))
            .setOngoing(true).setUsesChronometer(true).setWhen(System.currentTimeMillis())
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
            .addAction(0, "Stop", stop).build()
    }

    companion object {
        private const val STOP = "stop"
        private const val RECEIVING = 1
        private const val STOPPED = 2

        private fun builder(context: Context): NotificationCompat.Builder {
            // low: without a sound, which could go to a USB adapter and key the radio
            context.getSystemService(NotificationManager::class.java)
                .createNotificationChannel(NotificationChannel("receiving", "Receiving", NotificationManager.IMPORTANCE_LOW))
            val open = PendingIntent.getActivity(context, 0, Intent(context, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE)
            return NotificationCompat.Builder(context, "receiving").setSmallIcon(R.drawable.ic_fg).setContentIntent(open)
        }

        /** The app is in sight. */
        fun start(context: Context) {
            context.getSystemService(NotificationManager::class.java).cancel(STOPPED)
            context.startService(Intent(context, ReceiveService::class.java))
        }

        fun stop(context: Context) { context.stopService(Intent(context, ReceiveService::class.java)) }

        /** Receiving ended by itself while nobody was looking. */
        fun tell(context: Context, why: String) = context.getSystemService(NotificationManager::class.java)
            .notify(STOPPED, builder(context).setContentTitle("Stopped receiving").setContentText(why).setAutoCancel(true).build())
    }
}
