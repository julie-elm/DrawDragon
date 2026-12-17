# DrawDragon

Android-приложение, которое находит в очертаниях предметов драконов и дорисовывает их графитовым карандашом.

## Состав

- `android/` — Kotlin, Jetpack Compose и CameraX.
- `server/` — FastAPI и клиент FLUX 3 Image Klein.
- `references/pencil/` — необязательные карандашные референсы автора, до девяти изображений.
- `test_photos/` — фотографии для ручной проверки качества.

## Запуск сервера

Нужны Python 3.12+ и ключ Black Forest Labs API.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r server/requirements.txt
cp server/.env.example server/.env
```

В `server/.env` указать `BFL_API_KEY`. Для локальной разработки `DRAWDRAGON_API_KEY` можно оставить пустым; перед доступом из интернета его нужно задать и на сервере, и в приложении.

```bash
.venv/Scripts/python -m uvicorn server.app.main:app --reload --host 0.0.0.0 --port 8000 --env-file server/.env
```

Проверка: `GET http://localhost:8000/api/v1/health`.

Сервер нормализует изображение, удаляет EXIF-метаданные, ограничивает размер до 12 МБ и не сохраняет загруженные фотографии. По умолчанию действует лимит 20 запросов в час с одного IP и два одновременных запроса к генератору.

## Сборка Android

Нужны JDK 17+, Android SDK 35 и Gradle wrapper из каталога `android/`.

По умолчанию приложение обращается к `http://10.0.2.2:8000`, что подходит для эмулятора Android при запущенном на компьютере сервере. Для физического телефона в `android/local.properties` указать адрес компьютера в той же сети:

```properties
DRAWDRAGON_SERVER_URL=http://192.168.1.20:8000
DRAWDRAGON_API_KEY=тот_же_код_доступа
```

`android/local.properties` не попадает в Git. Для release-сборки следует использовать HTTPS: cleartext HTTP разрешён только в debug-манифесте.

```bash
cd android
./gradlew :app:assembleDebug
```

APK появится в `android/app/build/outputs/apk/debug/app-debug.apk`.

## Основной сценарий

1. Сделать снимок или выбрать изображение.
2. Нажать «Найти дракончика».
3. Переключаться между драконом и оригиналом.
4. Повторить генерацию, сохранить результат или поделиться им.

Реальная генерация требует интернет и сервер с действующим `BFL_API_KEY`. Общий код доступа в APK является лишь простой защитой приватного подарка, а не полноценной системой аутентификации.
