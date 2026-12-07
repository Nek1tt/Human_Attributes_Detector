# Human Attributes Detector

Никита Абрамов

Human Attributes Detector — сервис обработки видео. Он находит людей, отслеживает их между кадрами и определяет девять внешних атрибутов: пол, возрастную группу, головной убор, цвет и тип верхней и нижней одежды, наличие рюкзака и сумки. На выходе — MP4 с рамками и подписями и JSONL с результатами по кадрам.

## Архитектура

1. **FastAPI** принимает видео и ставит задачу в очередь. По `job_id` можно узнать статус и скачать результат.
2. **YOLO в ONNX Runtime** находит людей. **SFSORT** сопоставляет обнаружения между кадрами и присваивает каждому треку `track_id`.
3. **Классификатор** определяет атрибуты по изображению человека и сохраняет их для следующих кадров того же трека. На CPU работают девять сетей ResNet50, по одной на атрибут. На NVIDIA GPU доступны ResNet50 и основная модель MiniCPM + Transformer. MiniCPM извлекает 64 визуальных токена по 3584 признака, а Transformer с девятью выходными классификаторами предсказывает атрибуты.
4. **OpenCV** сохраняет видео с разметкой. В JSONL для каждого обработанного кадра записываются время, ID треков, координаты рамок, уверенность детектора и атрибуты с возможным значением «не определен».

На тестовой выборке PETA ResNet50 получил accuracy **0.7640** и macro F1 **0.5668**, MiniCPM + Transformer — **0.7894** и **0.6093**. [Данные и условия обучения](docs/original-training.md) · [Результаты по атрибутам](docs/original-results.md) · [Происхождение и лицензия YOLO](docs/detector.json).

## Замеры времени обработки

Замер от 20 ноября 2026 года на NVIDIA GeForce RTX 4060 Ti 16 ГБ. Обе модели обработали один и тот же ролик `vtest.avi`, 768×576, 795 кадров при 10 FPS. При целевых 5 FPS обработаны 398 кадров, в обоих результатах 2355 записей о людях.

| Классификатор         | Время обработки, с | Пик памяти тензоров PyTorch, МиБ |
| --------------------- | -----------------: | -------------------------------: |
| ResNet50              |             149.29 |                          1394.41 |
| MiniCPM + Transformer |             145.91 |                          1422.03 |

Один прогон каждой модели без прогрева. Замер включает чтение видео, детекцию на CPU, трекинг, классификацию на GPU и запись MP4 и JSONL. Модели загружались до замера времени. Память измерялась через `torch.cuda.max_memory_allocated` и включает веса классификатора и тензоры PyTorch. [Исходные JSON и конфигурация замера](docs/benchmarks/rtx4060ti).

## Установка и запуск

Сначала клонируйте ветку с подмодулем и войдите в корень проекта:

```bash
git clone --branch detector-remaster --recurse-submodules https://github.com/Nek1tt/Human_Attributes_Detector.git
cd Human_Attributes_Detector
```

Если клон уже есть, перейдите на ветку и получите подмодуль:

```bash
git switch detector-remaster
git submodule update --init --recursive
```

Выберите [Windows](#windows), [Linux](#linux) или [Docker](#docker). Для нативного запуска нужен Python 3.12. CPU использует ResNet50. Для MiniCPM + Transformer нужна видеокарта NVIDIA с поддержкой BF16 и драйвер, совместимый с CUDA 12.8.

### Откуда скачиваются веса

Готовые веса опубликованы на Hugging Face. Скрипт `scripts/download_release_weights.py` скачивает в `models/` детектор `yolo.onnx`, оба классификатора и визуальный энкодер MiniCPM (около 2,16 ГБ). Он проверяет размер и SHA-256 по манифесту и использует уже проверенные файлы при повторном запуске. [Файлы на Hugging Face](https://huggingface.co/Nek1tt/human-attributes-detector-weights/tree/main) · [Манифест](docs/hf-weights.json).

### Windows

1. Откройте PowerShell в корне проекта. Команда `python --version` должна показать `Python 3.12.x`.
2. Выберите **один** блок и выполните команды в этом же окне.

**CPU (ResNet50)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements/api-cpu.txt
$env:HAD_DEVICE = "cpu"
$env:HAD_ATTRIBUTE_CHECKPOINT = "models/original_resnet_peta.pt"
```

**GPU (MiniCPM + Transformer)**

```powershell
nvidia-smi
python -m venv .venv-gpu-api
.\.venv-gpu-api\Scripts\Activate.ps1
python -m pip install -r requirements/api-gpu.txt
python -c "import torch; print('CUDA:', torch.cuda.is_available(), 'BF16:', torch.cuda.is_bf16_supported())"
$env:HAD_DEVICE = "cuda"
$env:HAD_ATTRIBUTE_CHECKPOINT = "models/original_transformer_peta.pt"
```

Для GPU команда проверки должна вывести `CUDA: True BF16: True`. Чтобы использовать на GPU ResNet50, в том же окружении укажите `models/original_resnet_peta.pt` в `HAD_ATTRIBUTE_CHECKPOINT`.

3. В активированном окружении скачайте веса и запустите API.

```powershell
python scripts/download_release_weights.py
$env:HAD_SYNCHRONOUS_ATTRIBUTES = "true"
python -m uvicorn silhouette_detector.app:create_app --factory --host 127.0.0.1 --port 8000
```

4. Оставьте терминал открытым и перейдите к [проверке сервиса](#проверка-сервиса).

### Linux

1. Откройте Bash в корне проекта. Нужен Python 3.12 с модулем `venv`.
2. Выберите **один** блок и выполните команды.

**CPU (ResNet50)**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/api-cpu.txt
export HAD_DEVICE=cpu
export HAD_ATTRIBUTE_CHECKPOINT=models/original_resnet_peta.pt
```

**GPU (MiniCPM + Transformer)**

```bash
nvidia-smi
python3.12 -m venv .venv-gpu-api
source .venv-gpu-api/bin/activate
python -m pip install -r requirements/api-gpu.txt
python -c "import torch; print('CUDA:', torch.cuda.is_available(), 'BF16:', torch.cuda.is_bf16_supported())"
export HAD_DEVICE=cuda
export HAD_ATTRIBUTE_CHECKPOINT=models/original_transformer_peta.pt
```

Для GPU ожидается `CUDA: True BF16: True`. Чтобы запустить ResNet50 на GPU, укажите `models/original_resnet_peta.pt` в `HAD_ATTRIBUTE_CHECKPOINT`.

3. В активированном окружении скачайте веса и запустите API.

```bash
python scripts/download_release_weights.py
export HAD_SYNCHRONOUS_ATTRIBUTES=true
python -m uvicorn silhouette_detector.app:create_app --factory --host 127.0.0.1 --port 8000
```

Для подписей нужен шрифт с кириллицей. Сервис ищет `DejaVuSans.ttf` в системных каталогах. Если он установлен в другом месте, задайте путь к TTF-файлу через `HAD_FONT_PATH`.

4. Оставьте терминал открытым и перейдите к [проверке сервиса](#проверка-сервиса).

### Docker

Команды выполняются из корня проекта в PowerShell или Bash. Для CPU нужен Docker с Linux-контейнерами. Для GPU на Windows включите WSL 2 в Docker Desktop, а на Linux настройте NVIDIA Container Toolkit. [Docker Desktop и GPU](https://docs.docker.com/desktop/features/gpu/) · [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

1. Соберите образ для выбранного режима.
2. Запустите загрузчик. Веса сохранятся в Docker-томе `had-models` и будут доступны обоим образам.
3. Запустите контейнер с API. Команды ниже используют демонстрационный ключ и публикуют порт на `127.0.0.1`. Для своего запуска можно заменить ключ в `HAD_API_KEY` на значение длиной не менее 24 символов.

**CPU (ResNet50)**

```bash
docker build -t had-cpu .
docker run --rm --mount type=volume,source=had-models,target=/app/models had-cpu python scripts/download_release_weights.py
docker run -d --rm --name had-api -p 127.0.0.1:8000:8000 --mount type=volume,source=had-models,target=/app/models,readonly -e HAD_API_KEY=local-demo-key-for-had-service -e HAD_SYNCHRONOUS_ATTRIBUTES=true had-cpu
```

**GPU (MiniCPM + Transformer)**

```bash
docker build -f Dockerfile.gpu -t had-gpu .
docker run --rm --mount type=volume,source=had-models,target=/app/models had-gpu python3 scripts/download_release_weights.py
docker run -d --rm --name had-api --gpus all -p 127.0.0.1:8000:8000 --mount type=volume,source=had-models,target=/app/models,readonly -e HAD_API_KEY=local-demo-key-for-had-service -e HAD_SYNCHRONOUS_ATTRIBUTES=true -e HAD_ATTRIBUTE_CHECKPOINT=models/original_transformer_peta.pt had-gpu
```

4. Перейдите к [проверке сервиса](#проверка-сервиса). Для каждого запроса к `/api/v1/jobs` укажите в Swagger поле `X-API-Key` со значением из команды запуска. Журнал доступен через `docker logs had-api`.
5. После обработки скопируйте MP4 и JSONL на хост, затем остановите контейнер.

```bash
docker cp had-api:/app/var/outputs/. ./outputs
docker stop had-api
```

### Проверка сервиса

1. Откройте `/health`. В ответе ожидается `"status": "ok"`, а в `runtime.device` — `cpu` или `cuda`. Модели инициализируются при первой задаче. [Проверка API](http://127.0.0.1:8000/health).
2. В Swagger разверните `POST /api/v1/jobs` → **Try it out**, выберите `SFSORT/Sample.mp4` и нажмите **Execute**. Из ответа `202` скопируйте `job_id`. [Swagger UI](http://127.0.0.1:8000/docs).
3. В `GET /api/v1/jobs/{job_id}` нажмите **Try it out**, вставьте ID и повторяйте **Execute** до состояния `completed` и прогресса `1.0`. Если задача перешла в `failed`, посмотрите поле `error` и журнал сервера.
4. В `GET /api/v1/jobs/{job_id}/result` вставьте тот же ID и нажмите **Execute**. Скачайте MP4 по ссылке **Download file** и откройте его в плеере. На видео будут рамки, ID треков и подписи с определёнными атрибутами.
5. Откройте `<job_id>.jsonl` рядом с MP4. При нативном запуске файлы лежат в `var/outputs/`, при запуске Docker скопируйте их в `outputs/` по инструкции выше. Каждая строка описывает кадр, а в `people` находятся рамки, ID треков и девять атрибутов.
6. Нативный сервер останавливается по **Ctrl+C**. Для Docker используйте `docker stop had-api` после копирования результатов.

Если в журнале есть ошибка `CUDAExecutionProvider`, проверьте драйвер, доступность библиотек CUDA 12.8 и cuDNN 9, а при нативном запуске — установку `requirements/api-gpu.txt` в активном окружении.

## Разработка, обучение и экспорт

Для запуска API используются `requirements/api-cpu.txt` и `requirements/api-gpu.txt`. Для обучения и проверок создайте отдельное окружение, активируйте его и установите `requirements/dev-cpu.txt` для CPU или `requirements/dev-gpu.txt` для NVIDIA. Эти профили добавляют зависимости для обучения, экспорта и проверок. CPU-профиль разработки используется в CI.

- `uv.lock` фиксирует версии зависимостей. Команда `python scripts/export_requirements.py --check` сверяет с ним все четыре профиля.
- `.pre-commit-config.yaml` задаёт проверки форматирования и качества кода, которые запускаются в CI и доступны локально через `pre-commit run --all-files`.
- `.flake8` задаёт настройки Flake8, одного из линтеров в этих проверках.

### Обучение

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

### Экспорт и развёртывание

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

### Предсказания на изображениях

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

### Самостоятельные проверки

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

В каждом каталоге результата появится `benchmark.json`.

## Проверенные версии

| Проверка                                           | Среда                                                                                                                                           |
| -------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| Прогон обеих моделей и замеры                      | Windows 11 (сборка 26200), NVIDIA GeForce RTX 4060 Ti 16 ГБ, Python 3.12.10, PyTorch 2.8.0+cu128, CUDA 12.8, ONNX Runtime 1.26.0, OpenCV 4.14.0 |
| Сборка CPU-контейнера, запуск API и проверка ключа | Docker Engine 27.5.1, Debian Bookworm, Python 3.11.9, PyTorch 2.8.0+cpu, ONNX Runtime 1.32.0, OpenCV 4.14.0                                     |
| Конфигурация проверок CI                           | Ubuntu 24.04, Python 3.11.9, `requirements/dev-cpu.txt`                                                                                         |

Контейнеры собираются на базе Python 3.11.9 / Debian Bookworm для CPU и CUDA 12.8.1 / Ubuntu 24.04 для GPU. [Среда замера](docs/benchmarks/rtx4060ti/environment.json).
