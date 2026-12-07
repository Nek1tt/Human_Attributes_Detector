# Human Attributes Detector

Никита Абрамов

Сервис FastAPI принимает видео, находит людей, отслеживает их между кадрами и определяет девять внешних атрибутов. После обработки можно скачать MP4 с рамками и подписями. Покадровые данные сохраняются в JSONL.

## Быстрый запуск и проверка на CPU или GPU

Понадобятся Git, Python 3.12 и интернет для установки зависимостей и загрузки готовых весов (около 2,16 ГБ). Выберите один режим и выполняйте команды в одном окне PowerShell.

- **GPU** запускает основную модель MiniCPM + Transformer. Нужна видеокарта NVIDIA с поддержкой BF16 и драйвер, совместимый с CUDA 12.8. На GPU также можно запустить ResNet50.
- **CPU** запускает ResNet50 и подходит для компьютера без поддерживаемой видеокарты.

На Linux выполните шаг 1, затем используйте команды для выбранного режима и перейдите к проверке API. [Команды для Linux](#установка-и-запуск-в-linux).

### 1. Клонируйте ветку и войдите в папку проекта

```powershell
git clone --branch detector-remaster --recurse-submodules https://github.com/Nek1tt/Human_Attributes_Detector.git
cd Human_Attributes_Detector
```

Если репозиторий уже клонирован, из его папки выполните:

```powershell
git switch detector-remaster
git submodule update --init --recursive
```

Продолжайте из корня репозитория, где лежат `README.md` и `pyproject.toml`. В папке `SFSORT` должны появиться `SFSORT.py` и тестовое видео `Sample.mp4`.

### 2. Установите зависимости для выбранного режима

Выполните `python --version`. Команда должна показать `Python 3.12.x`. Если `python` не найден или показывает другую версию, убедитесь, что Python 3.12 доступен в `PATH`, затем откройте новый PowerShell.

**GPU (NVIDIA, CUDA 12.8)**

```powershell
nvidia-smi
python -m venv .venv-gpu-api
$hadPython = ".\.venv-gpu-api\Scripts\python.exe"
& $hadPython -m pip install -r requirements/api-gpu.txt
& $hadPython -c "import torch; print('CUDA:', torch.cuda.is_available(), 'BF16:', torch.cuda.is_bf16_supported())"
```

`nvidia-smi` должен показать видеокарту, а последняя команда — `CUDA: True BF16: True`.

**CPU (ResNet50)**

```powershell
python -m venv .venv
$hadPython = ".\.venv\Scripts\python.exe"
& $hadPython -m pip install -r requirements/api-cpu.txt
```

### 3. Скачайте готовые веса

```powershell
& $hadPython scripts/download_release_weights.py
```

Дождитесь окончания загрузки. Скрипт скачивает детектор и веса для обоих режимов в `models/` и проверяет контрольные суммы. При повторном запуске он использует уже проверенные файлы. [Готовые модели](#готовые-модели).

### 4. Запустите API

Для **GPU с MiniCPM + Transformer** выполните:

```powershell
$env:HAD_DEVICE = "cuda"
$env:HAD_ATTRIBUTE_CHECKPOINT = "models/original_transformer_peta.pt"
```

Для **CPU с ResNet50** выполните:

```powershell
$env:HAD_DEVICE = "cpu"
$env:HAD_ATTRIBUTE_CHECKPOINT = "models/original_resnet_peta.pt"
```

Для ResNet50 на GPU используйте GPU-окружение, `HAD_DEVICE=cuda` и `HAD_ATTRIBUTE_CHECKPOINT=models/original_resnet_peta.pt`.

В том же PowerShell запустите сервер:

```powershell
$env:HAD_SYNCHRONOUS_ATTRIBUTES = "true"
& $hadPython -m uvicorn silhouette_detector.app:create_app --factory --host 127.0.0.1 --port 8000
```

Оставьте терминал открытым. Когда в журнале появится `Application startup complete`, откройте страницу проверки. В ответе должно быть `"status": "ok"`, а в `runtime.device` — выбранное устройство (`cuda` или `cpu`). Значение `runtime.initialized` станет `true` после загрузки моделей при первой обработке видео. [Проверка API](http://127.0.0.1:8000/health).

### 5. Отправьте тестовое видео через Swagger

1. Откройте [Swagger UI](http://127.0.0.1:8000/docs).
2. Разверните `POST /api/v1/jobs` и нажмите **Try it out**.
3. В поле `file` выберите `SFSORT/Sample.mp4` из папки проекта и нажмите **Execute**.
4. В ответе с кодом `202` скопируйте значение `job_id`.
5. Разверните `GET /api/v1/jobs/{job_id}`, нажмите **Try it out**, вставьте `job_id` и нажмите **Execute**. Повторяйте запрос до `state: completed` и `progress: 1.0`. Первая задача включает загрузку моделей. Если появится `state: failed`, проверьте поле `error` и журнал сервера.

### 6. Проверьте результат

1. В `GET /api/v1/jobs/{job_id}/result` нажмите **Try it out**, вставьте тот же `job_id` и нажмите **Execute**. При коде `200` скачайте файл по ссылке **Download file** и откройте его в видеоплеере. На видео будут рамки вокруг людей, ID треков и подписи с определёнными атрибутами.
2. В корне проекта откройте `var/outputs/<job_id>.jsonl`, подставив скопированный ID. Каждая строка описывает обработанный кадр. В `people` находятся `track_id`, координаты рамки (`box`), уверенность детектора (`confidence`) и девять атрибутов (`attributes`). Там же хранится MP4 с тем же ID.
3. Чтобы остановить сервис, нажмите **Ctrl+C** в терминале с Uvicorn.

При ошибке загрузки модели проверьте, что шаг 3 завершился успешно. Если в журнале GPU-запуска есть ошибка `CUDAExecutionProvider`, проверьте драйвер, доступность библиотек CUDA 12.8 и cuDNN 9, а также установку `requirements/api-gpu.txt` в выбранное окружение. Если порт 8000 занят, укажите `--port 8001` при запуске и откройте `/health` и `/docs` на порту 8001.

### Установка и запуск в Linux

После клонирования выполните из корня проекта команды для одного режима.

**GPU (MiniCPM + Transformer)**

```bash
nvidia-smi
python3.12 -m venv .venv-gpu-api
.venv-gpu-api/bin/python -m pip install -r requirements/api-gpu.txt
.venv-gpu-api/bin/python -c "import torch; print('CUDA:', torch.cuda.is_available(), 'BF16:', torch.cuda.is_bf16_supported())"
.venv-gpu-api/bin/python scripts/download_release_weights.py
HAD_DEVICE=cuda HAD_ATTRIBUTE_CHECKPOINT=models/original_transformer_peta.pt HAD_SYNCHRONOUS_ATTRIBUTES=true \
  .venv-gpu-api/bin/python -m uvicorn silhouette_detector.app:create_app --factory --host 127.0.0.1 --port 8000
```

**CPU (ResNet50)**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements/api-cpu.txt
.venv/bin/python scripts/download_release_weights.py
HAD_DEVICE=cpu HAD_ATTRIBUTE_CHECKPOINT=models/original_resnet_peta.pt HAD_SYNCHRONOUS_ATTRIBUTES=true \
  .venv/bin/python -m uvicorn silhouette_detector.app:create_app --factory --host 127.0.0.1 --port 8000
```

Затем проверьте `/health` и обработайте видео через Swagger по шагам 5 и 6. Для подписей на видео нужен шрифт с кириллицей. Сервис ищет `DejaVuSans.ttf` в системных каталогах, а путь к другому TTF-файлу можно задать переменной `HAD_FONT_PATH`.

## Постановка задачи

Система обнаруживает людей на видео, отслеживает их между кадрами и определяет девять внешних атрибутов: пол, возрастную группу, головной убор, цвет и тип верхней и нижней одежды, наличие рюкзака и сумки. Код находится в [репозитории проекта](https://github.com/Nek1tt/Human_Attributes_Detector).

### Формат входных и выходных данных

На вход подаётся видеофайл. Система находит людей и вырезает их изображения для классификации. На выходе получаются MP4 с рамками и подписями и JSONL с временем, track_id, координатами, уверенностью детектора и девятью атрибутами. Для каждого атрибута предусмотрен класс «не определен».

### Метрики

Рассчитываются сумма CrossEntropyLoss по атрибутам и общая accuracy. Для каждого атрибута и класса считаются accuracy, precision, recall, macro F1 и support. Метрики, параметры и Git commit записываются в [MLflow](https://mlflow.org/docs/latest/). Графики loss, accuracy и macro F1 сохраняются в plots.

### Валидация

Изображения [PETA](https://mmlab.ie.cuhk.edu.hk/projects/PETA.html) разделяются по ID людей внутри поддатасетов: 60% групп для train, 20% для validation и 20% для test, seed 42. Один ID находится только в одной части. Лучшая модель сохраняется по validation accuracy. Тестовая часть используется после выбора лучшего варианта. Видеотесты проверяют путь от видео до MP4 и JSONL.

### Данные

Используются кропы людей и разметка PETA. Поддатасет i-LID исключён, поскольку для него требуется отдельное разрешение. Остаются 18 523 изображения: 11 060 train, 3887 validation, 3576 test. Официальный архив проверяется по SHA256, данные и эмбеддинги хранятся через [DVC](https://dvc.org/doc).

Сохранены девять атрибутов. Новые списки классов содержат 53 выхода, включая «не определен» у каждого атрибута. Возрастные группы и типы одежды взяты из PETA. Цвета верха и низа имеют по 11 значений. Типы верха: куртка, свитер, костюм, футболка, другая одежда. Типы низа: брюки, шорты, юбка, капри. Сумка включает сумку через плечо, пакет и чемодан. Пропущенные и противоречивые категориальные метки переводятся в «не определен».

Перед обучением Transformer сохраняются исходные MiniCPM-эмбеддинги формы 1 × 64 × 3584. Основные сложности данных: дисбаланс классов, перекрытия, низкое разрешение и похожая одежда.

## Моделирование

### Бейзлайн

Девять независимых [ResNet50](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html), по одной сети на атрибут. RGB-кроп приводится к 224 × 224 и нормализуется статистиками ImageNet. Каждая сеть имеет прежний классификатор 2048 → 1024 → 512 → число классов. Все девять сетей обучаются, архитектура исходного кода сохранена.

### Основная модель

[MiniCPM-o 2.6 INT4](https://huggingface.co/openbmb/MiniCPM-o-2_6-int4) извлекает визуальные признаки. Используются его исходные VPM и Resampler, возвращающие 64 токена по 3584 признака. Неиспользуемые языковые и аудиовеса не загружаются. Эмбеддинги совпадают с исходной функцией MiniCPM.

Исходный VisionAttrTransformer переводит признаки 3584 → 768, применяет шесть Transformer-слоёв с 12 головами внимания, CLS-токен, attention pooling и девять отдельных классификаторов. Архитектура и размеры промежуточных слоёв сохранены. Обучается классификатор на сохранённых эмбеддингах, оптимизатор AdamW. В [Lightning](https://lightning.ai/docs/pytorch/stable/) проводятся эксперименты с learning rate и взвешиванием ошибки. Конфигурация задаётся через [Hydra](https://hydra.cc/docs/intro/).

Обнаружение людей выполняет YOLO ONNX, сопровождение - [SFSORT](https://github.com/Applied-Deep-Learning-Lab/SFSORT). Атрибуты сохраняются по track_id и используются в следующих кадрах.

## Внедрение

FastAPI принимает видео и возвращает идентификатор задачи. После обработки можно скачать MP4. Покадровые атрибуты сохраняются рядом с видео в JSONL. На CPU используется ResNet50, на CUDA доступны обе модели.

На тестовой части PETA ResNet50 получил accuracy **0.7640** и macro F1 **0.5668**, MiniCPM + Transformer — **0.7894** и **0.6093**. Для сдачи доступны [описание проекта в PDF](docs/proposal.pdf), [условия экспериментов](docs/original-training.md) и [результаты по атрибутам](docs/original-results.md).

## Окружение для разработки и обучения

После клонирования по шагу 1 выполните команды из корня репозитория.
Поддерживаются Python 3.11 и 3.12. Для NVIDIA GPU используется CUDA 12.8.
Для полного GPU-профиля создайте отдельное окружение:

```powershell
python -m venv .venv-gpu
.\.venv-gpu\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
pre-commit install
pre-commit run -a
```

В Linux окружение активируется командой `source .venv-gpu/bin/activate` вместо
PowerShell-команды активации. Установка через `pip` одинакова.

Для CPU-инференса и проверок ResNet установите в новом окружении CPU-профиль:

```bash
python -m pip install -r requirements-cpu.txt
```

`requirements.txt` содержит GPU-зависимости для обеих моделей, обучения, API и
проверок. `requirements-cpu.txt` содержит CPU-зависимости ResNet и проверок.
Минимальные профили API в `requirements/api-cpu.txt` и `requirements/api-gpu.txt`
используются в Dockerfile. Каждый профиль также устанавливает сам пакет проекта.

Версии в requirements закреплены и выгружены из `uv.lock`; зависимости остаются
под управлением [uv](https://docs.astral.sh/uv/) и `pyproject.toml`.
После изменения зависимостей разработчик обновляет lockfile и выполняет:

```bash
uv lock
python scripts/export_requirements.py
python scripts/export_requirements.py --check
```

## Готовые модели

После установки зависимостей выполните из корня клона:

```bash
python scripts/download_release_weights.py
```

Из [публичного репозитория моделей на Hugging Face](https://huggingface.co/Nek1tt/human-attributes-detector-weights)
загружаются два классификатора, детектор `models/yolo.onnx` и восемь файлов
энкодера MiniCPM в `models/original-minicpm-visual/`. Общий размер около 2,16 ГБ.
Загрузчик проверяет размер и SHA-256 по [манифесту](docs/hf-weights.json).
Существующие файлы с другой контрольной суммой сохраняются, загрузка останавливается.
Экспорт классификаторов в ONNX выполняется командой `had export`.
[Происхождение YOLO](docs/detector.json) и [лицензия](licenses/yolo-agpl-3.0.txt).

## Train

В отдельном терминале запустить MLflow:

```bash
mlflow server --host 127.0.0.1 --port 8080 --workers 1 --backend-store-uri sqlite:///var/mlflow.db --default-artifact-root ./var/mlartifacts
```

Скачать PETA для обучения:

```bash
had download
```

Для обучения Transformer дополнительно подготовить эмбеддинги:

```bash
had original-download
had original-extract
```

Два варианта обучения каждой исходной архитектуры:

```bash
python scripts/train_original.py --skip-extraction
```

Для воспроизведения опубликованных метрик нужны прежние веса автора.
Скрипт принимает пути к ним через `--resnet-weights` и `--transformer-weights`.
Без них обучение стартует с ImageNet-весов ResNet50 и случайной инициализации Transformer.

По умолчанию выполняется до четырёх эпох на эксперимент. Меняются learning rate
и взвешивание ошибки. Сохраняется лучший checkpoint по validation accuracy.
Лучший Transformer дополнительно дообучается с меньшим learning rate.
Тестовая часть оценивается после выбора лучшего варианта каждой архитектуры.
Журналы и три графика каждого эксперимента сохраняются в `plots/original-*/`.

Один запуск ResNet с настройками по умолчанию:

```bash
had train
```

Один запуск Transformer:

```bash
had train model=original_transformer training.batch_size=32
```

[Lightning](https://lightning.ai/docs/pytorch/stable/) выполняет обучение и validation.
Ошибка — сумма CrossEntropy по девяти атрибутам, оптимизатор AdamW.
[Hydra](https://hydra.cc/docs/intro/) управляет данными, обработкой, моделью и обучением.

Данные и эмбеддинги версионируются через DVC. Обученные классификаторы сохраняются в models/.

## Production preparation

Веса лучших моделей:

- `models/original_resnet_peta.pt`;
- `models/original_transformer_peta.pt` и `models/original-minicpm-visual`.

Экспорт ResNet в ONNX и сравнение с PyTorch для batch 1 и 2:

```bash
had export
```

Вход `[batch, 3, 224, 224]`, выход `[batch, 53]`.
`had export model=original_transformer` экспортирует классификатор:
вход `embeddings` формы `[batch, 1, 64, 3584]`. Перед ним нужны исходные MiniCPM-эмбеддинги.

MLflow Serving принимает обычные кропы и включает извлечение признаков:

```bash
had package model=original_transformer
mlflow models serve -m var/serving-model --env-manager local --host 127.0.0.1 --port 5001
python scripts/request_prediction.py person.jpg
```

По умолчанию сервер использует CPU. Для CUDA перед запуском сервера задайте
`HAD_DEVICE=cuda`. Для повторной упаковки укажите новую папку
через `production.mlflow_model`.
Дополнительные команды `had tensorrt` и `had triton` требуют установленного NVIDIA ПО.

При установленных TensorRT и Triton для ResNet:

```bash
had export
had tensorrt production.max_batch_size=8
had triton
tritonserver --model-repository=var/triton-models
python scripts/request_triton.py person.jpg
```

## Infer

Предсказание ResNet на кропе и на первых десяти тестовых изображениях:

```bash
had infer inference.image=person.jpg
had infer inference.limit=10
```

MiniCPM + Transformer:

```bash
had infer model=original_transformer inference.device=cuda inference.image=person.jpg
```

Результат — `var/predictions.jsonl`, девять атрибутов на английском.
`inference.confidence_threshold` задаёт дополнительный порог для ответа `unknown`.

Оценка на тесте:

```bash
had evaluate inference.device=cuda inference.batch_size=8 inference.output=var/resnet-test.json
had evaluate model=original_transformer inference.device=cuda inference.output=var/transformer-test.json
```

Отчёт содержит accuracy, precision, recall, F1, support и confusion matrix каждого класса.

### Видео через API из терминала

Запустите сервер по шагам 1–4. Для видео используется `models/yolo.onnx`.
`HAD_DETECTOR_MODEL` позволяет указать другой совместимый ONNX-детектор.
API возвращает девять атрибутов на русском. Для локального запуска без ключа запросы выглядят так. Если задан `HAD_API_KEY`, добавьте к каждому запросу заголовок `X-API-Key`.

```bash
curl -X POST http://127.0.0.1:8000/api/v1/jobs -F "file=@person.mp4"
curl http://127.0.0.1:8000/api/v1/jobs/JOB_ID
curl -o result.mp4 http://127.0.0.1:8000/api/v1/jobs/JOB_ID/result
```

## Самостоятельные проверки

```bash
pre-commit run -a
python -m unittest discover -s tests -v
python scripts/check_project.py
```

Для общего скрипта нужен запущенный MLflow. CPU-окружение выполняет короткое
обучение исходных ResNet50, infer, ONNX и проверку MLflow-пакета.

Видеопайплайн:

```bash
python scripts/check_peta_video.py --video person.mp4 --yolo models/yolo.onnx --checkpoint models/original_transformer_peta.pt --device cuda
```

Для сравнения моделей на одном видео запустите из PowerShell в GPU-окружении:

```powershell
New-Item -ItemType Directory -Force var/benchmark | Out-Null
curl.exe -fL https://raw.githubusercontent.com/opencv/opencv/4.10.0/samples/data/vtest.avi -o var/benchmark/vtest.avi
foreach ($model in 'resnet', 'transformer') {
    python scripts/check_peta_video.py --video var/benchmark/vtest.avi --yolo models/yolo.onnx --checkpoint "models/original_${model}_peta.pt" --device cuda --output "var/benchmark/$model"
    if ($LASTEXITCODE -ne 0) { throw "Video check failed for $model" }
}
```

В каждом каталоге результата появится `benchmark.json`. Время в секундах включает чтение видео, детекцию на CPU, трекинг, классификацию и запись MP4 и JSONL. Загрузка моделей выполняется до запуска таймера. Пик памяти показывает объём видеопамяти, занятой тензорами PyTorch, включая веса модели. Каждый классификатор запускается в отдельном процессе.

Фактический прогон 20 ноября 2026 года на RTX 4060 Ti 16 ГБ, Windows 11,
Python 3.12.10, PyTorch 2.8.0+cu128:

| Классификатор         | Обработка, с | Пик PyTorch, МиБ |
| --------------------- | -----------: | ---------------: |
| Девять ResNet50       |       149.29 |          1394.41 |
| MiniCPM + Transformer |       145.91 |          1422.03 |

Один прогон каждой модели, без отдельного прогрева; видео 768×576, 795 кадров,
10 FPS, обработаны 398 кадров при целевых 5 FPS. В обоих результатах 2355 записей
о людях; классификация выполняется один раз на трек, а не на каждом кадре.
Пик измерен через `torch.cuda.max_memory_allocated` и не включает память
драйвера или ONNX Runtime. Счётчик сбрасывается перед загрузкой классификатора.
[Исходные JSON и среда замера](docs/benchmarks/rtx4060ti) также приложены к релизу.
