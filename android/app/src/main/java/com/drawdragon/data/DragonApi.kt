package com.drawdragon.data

import com.drawdragon.BuildConfig
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL

class DragonApi {
    suspend fun generate(image: ByteArray): ByteArray = withContext(Dispatchers.IO) {
        val boundary = "DrawDragon-${System.nanoTime()}"
        val prefix = (
            "--$boundary\r\n" +
                "Content-Disposition: form-data; name=\"image\"; filename=\"photo.jpg\"\r\n" +
                "Content-Type: image/jpeg\r\n\r\n"
            ).toByteArray()
        val suffix = "\r\n--$boundary--\r\n".toByteArray()
        val connection = URL("${BuildConfig.SERVER_URL.trimEnd('/')}/api/v1/dragons")
            .openConnection() as HttpURLConnection

        try {
            connection.requestMethod = "POST"
            connection.connectTimeout = 20_000
            connection.readTimeout = 300_000
            connection.doOutput = true
            connection.setRequestProperty("Content-Type", "multipart/form-data; boundary=$boundary")
            connection.setRequestProperty("Accept", "image/png, image/jpeg")
            if (BuildConfig.SERVER_API_KEY.isNotBlank()) {
                connection.setRequestProperty("X-API-Key", BuildConfig.SERVER_API_KEY)
            }
            connection.setFixedLengthStreamingMode((prefix.size + image.size + suffix.size).toLong())
            connection.outputStream.use { output ->
                output.write(prefix)
                output.write(image)
                output.write(suffix)
            }

            when (connection.responseCode) {
                HttpURLConnection.HTTP_OK -> connection.inputStream.use { it.readLimited() }
                HttpURLConnection.HTTP_UNAUTHORIZED ->
                    throw DragonApiException("Неверный код доступа к серверу")
                413 -> throw DragonApiException("Фотография слишком большая")
                429 -> throw DragonApiException("Слишком много генераций. Попробуй позже")
                502 -> throw DragonApiException("Нейросеть не смогла создать дракона")
                503 -> throw DragonApiException("Бесплатная генерация временно недоступна. Попробуй позже.")
                else -> throw DragonApiException("Сервер вернул ошибку ${connection.responseCode}")
            }
        } catch (error: IOException) {
            throw DragonApiException("Не удалось связаться с сервером", error)
        } finally {
            connection.disconnect()
        }
    }
}

class DragonApiException(message: String, cause: Throwable? = null) : Exception(message, cause)

private fun java.io.InputStream.readLimited(): ByteArray {
    val output = ByteArrayOutputStream()
    val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
    var total = 0
    while (true) {
        val count = read(buffer)
        if (count < 0) break
        total += count
        if (total > 25 * 1024 * 1024) throw IOException("Generated image is too large")
        output.write(buffer, 0, count)
    }
    return output.toByteArray()
}
