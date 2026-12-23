<div align="center">

# ✍️ GoodNotes Handwriting AI

**Генерация рукописного текста траекториями пера `(dx, dy, eos)` с веб-студией в реальном времени и нативным экспортом в редактируемые файлы GoodNotes 6 (`.goodnotes`).**

[English](../README.md) · [Русский](README.ru.md)

</div>

> [!NOTE]
> Модель генерирует настоящие векторные штрихи пера, а не растровую картинку. Файлы `.goodnotes` (Schema 24) открываются в GoodNotes 6 на iPad как обычные рукописные заметки — их можно стирать ластиком, выделять лассо и перекрашивать.

## Возможности

- **Настоящие траектории пера:** модель Alex Graves LSTM+MDN с расширенным алфавитом для немецкого (`ä, ö, ü, Ä, Ö, Ü, ß`) и английского языков, сглаживанием сплайнами Катмулла–Рома и привязкой к линейкам A4.
- **Веб-студия без тяжёлых фреймворков** (`web/server.py` на стандартной библиотеке Python):
  - режим **Прямой эфир (`live`)** — потоковая отрисовка штрихов через SSE с анимацией Apple Pencil;
  - режим **Качество (`hq`)** — генерация батча кандидатов с multi-bias и отбор лёгкой 2 МБ нейросетью BiGRU-CTC;
  - многостраничная вёрстка A4 и перегенерация любой отдельной строки по клику;
  - экспорт в нативный многостраничный `.goodnotes` и PNG.
- **Готовые компактные веса в комплекте** (`checkpoints/v10_compact/best_ema`, `checkpoints/v8_compact/best_raw`, `checkpoints/ctc_reranker/best.pt`): работают как на CPU, так и на GPU (~200–350 МБ VRAM).
- **Опциональная встроенная авторизация** (PBKDF2-SHA256 + подписанные `HttpOnly`-сессии + защита от перебора) и безопасный биндинг по умолчанию на `127.0.0.1:7860`.
- **Режим `--mock`** для мгновенной проверки интерфейса и экспорта без PyTorch и GPU.

## Быстрый старт

### Через Docker Compose (CPU)

```bash
git clone https://github.com/egore4606/goodnotes-handwriting-ai.git
cd goodnotes-handwriting-ai
cp .env.example .env
docker compose up -d --build
```

Откройте `http://127.0.0.1:7860` и проверьте статус:

```bash
curl http://127.0.0.1:7860/api/health
```

### Локально через Python (GPU / CPU)

```bash
git clone https://github.com/egore4606/goodnotes-handwriting-ai.git
cd goodnotes-handwriting-ai
python3 -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .\.venv\Scripts\Activate.ps1   # Windows PowerShell

pip install --upgrade pip
pip install -r requirements.txt
pip install -e external/inkbridge

# Выберите вариант PyTorch:
# CPU:
pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
# NVIDIA RTX 20/30/40/50 (CUDA 12.4):
# pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124
# NVIDIA GTX 10-й серии (Pascal sm_61):
# pip install "torch==2.5.1" --index-url https://download.pytorch.org/whl/cu124

python web/server.py --host 127.0.0.1 --port 7860 --device auto
```

На Windows также доступен скрипт `.\start_web_ui.ps1` (с флагами `-Lan` для доступа с iPad в локальной сети и `-Mock` для проверки без GPU).

## Приватность и безопасность

- В репозитории **нет** личных тетрадей, примеров почерка, транскриптов и `style_primes.json` — включены только чистые веса нейросетей и пустой векторный шаблон бумаги A4.
- При публикации за пределами `127.0.0.1` обязательно настройте `WEB_AUTH_USER` / `WEB_AUTH_PASS_HASH` или HTTPS reverse proxy с авторизацией.
- Подробная таблица переменных окружения и API-эндпоинтов находится в основном [README.md](../README.md), политика безопасности — в [SECURITY.md](../SECURITY.md).

## Проверка и тесты

```bash
python3 -m py_compile web/server.py scripts/fast_batch_sampler.py scripts/stroke_ctc.py tests/test_studio.py
python3 -m unittest discover -s tests -v
```

## Лицензия

[MIT](../LICENSE)
