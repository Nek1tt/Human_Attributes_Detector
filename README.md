# Human Attributes Detector

Никита Абрамов

Human Attributes Detector - сервис обработки видео. Он находит людей, отслеживает их между кадрами и определяет девять внешних атрибутов: пол, возрастную группу, головной убор, цвет и тип верхней и нижней одежды, наличие рюкзака и сумки. На выходе - MP4 с рамками и подписями и JSONL с результатами по кадрам.

## Архитектура

1. **FastAPI** принимает видео и ставит задачу в очередь. Статус и результат доступны по `job_id`.
2. **YOLO в ONNX Runtime** находит людей, **SFSORT** связывает обнаружения между кадрами и присваивает `track_id`.
3. **Классификатор** определяет атрибуты по кропу и сохраняет их для следующих кадров трека. На CPU работают девять ResNet50, по одной на атрибут. На NVIDIA GPU доступны ResNet50 и MiniCPM + Transformer. MiniCPM извлекает 64 токена по 3584 признака, Transformer использует девять классификационных голов.
4. **OpenCV** сохраняет MP4 с разметкой. JSONL содержит время кадра, ID треков, рамки, уверенность детектора и атрибуты.

На тесте PETA ResNet50 получил accuracy **0.7640** и macro F1 **0.5668**, MiniCPM + Transformer — **0.7894** и **0.6093**.

- [Условия обучения](docs/original-training.md)
- [Результаты по атрибутам](docs/original-results.md).

## Замеры времени обработки

Замер на NVIDIA GeForce RTX 4060 Ti 16 ГБ и AMD Ryzen 5 5600. Один ролик `vtest.avi` (768×576, 795 кадров при 10 FPS). При целевых 5 FPS обработано 398 кадров и получено по 2355 записей о людях.

| Классификатор         | Время обработки, с | Пик памяти тензоров PyTorch, МиБ |
| --------------------- | -----------------: | -------------------------------: |
| ResNet50              |             149.29 |                          1394.41 |
| MiniCPM + Transformer |             145.91 |                          1422.03 |

- [Исходные JSON и конфигурация замера](docs/benchmarks/rtx4060ti).

## Setup

```bash
git clone --branch detector-remaster --recurse-submodules https://github.com/Nek1tt/Human_Attributes_Detector.git
cd Human_Attributes_Detector
```

Для существующего клона обновите подмодуль из корня репозитория.

```bash
git switch detector-remaster
git submodule update --init --recursive
```

Для нативного запуска нужен Python 3.12. Для MiniCPM + Transformer нужна видеокарта NVIDIA с поддержкой BF16 и драйвером для CUDA 12.8. Видео-API можно запустить на [Windows](#windows), [Linux](#linux) или в [Docker](#docker).

### Окружение разработки

В PowerShell из корня проекта создайте окружение и установите CPU-профиль разработки.

```powershell
python -m venv .venv-dev
.\.venv-dev\Scripts\python.exe -m pip install -r requirements/dev-cpu.txt
```

В Bash выполните `python3.12 -m venv .venv-dev` и `.venv-dev/bin/python -m pip install -r requirements/dev-cpu.txt`. Для NVIDIA используйте `requirements/dev-gpu.txt` в отдельном окружении. Для команд `had` и `mlflow` активируйте выбранное окружение.

### Откуда скачиваются веса

`python scripts/download_release_weights.py` скачивает детектор, оба классификатора и визуальный энкодер MiniCPM в `models/` (около 2,16 ГБ). Скрипт проверяет размер и SHA-256 и переиспользует проверенные файлы. [Веса на Hugging Face](https://huggingface.co/Nek1tt/human-attributes-detector-weights/tree/main).

### Windows

Выберите CPU или GPU и выполните команды в PowerShell.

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

Запустите API в том же окне.

```powershell
python scripts/download_release_weights.py
$env:HAD_SYNCHRONOUS_ATTRIBUTES = "true"
python -m uvicorn silhouette_detector.app:create_app --factory --host 127.0.0.1 --port 8000
```

### Linux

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

Запустите API в том же окне.

```bash
python scripts/download_release_weights.py
export HAD_SYNCHRONOUS_ATTRIBUTES=true
python -m uvicorn silhouette_detector.app:create_app --factory --host 127.0.0.1 --port 8000
```

Для MiniCPM проверка должна вывести `CUDA: True BF16: True`. Для ResNet50 на GPU укажите `models/original_resnet_peta.pt` в `HAD_ATTRIBUTE_CHECKPOINT`. После запуска откройте [проверку сервиса](#проверка-сервиса).

### Docker

Выберите один образ. Веса сохраняются в томе `had-models`. В Swagger для запросов к `/api/v1/jobs` передайте `X-API-Key` со значением из команды запуска. Свой ключ в `HAD_API_KEY` должен содержать минимум 24 символа.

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

После [проверки сервиса](#проверка-сервиса) скопируйте результаты и остановите контейнер. Журнал доступен через `docker logs had-api`.

```bash
docker cp had-api:/app/var/outputs/. ./outputs
docker stop had-api
```

## Dependencies

[pyproject.toml](pyproject.toml) описывает зависимости, а `uv.lock` фиксирует версии. Профили `requirements/api-{cpu,gpu}.txt` предназначены для видео-API, `requirements/dev-{cpu,gpu}.txt` добавляют обучение, экспорт и проверки. В окружении разработки `python scripts/export_requirements.py --check` сверяет профили с lock-файлом.

## Code quality tools

[pre-commit](.pre-commit-config.yaml) запускает базовые хуки, Black, isort, Flake8 и Prettier. В PowerShell используйте Python из [окружения разработки](#окружение-разработки).

```powershell
.\.venv-dev\Scripts\python.exe -m pre_commit install
.\.venv-dev\Scripts\python.exe -m pre_commit run -a
```

## Train

Активируйте окружение разработки и запустите MLflow в отдельном терминале.

```bash
python -c "from pathlib import Path; Path('var').mkdir(exist_ok=True)"
mlflow server --host 127.0.0.1 --port 8080 --workers 1 --backend-store-uri sqlite:///var/mlflow.db --default-artifact-root ./var/mlartifacts
```

Для короткой проверки на CPU в другом терминале выполните `python scripts/check_project.py`. Скрипт проверяет обучение ResNet50, инференс, ONNX и упаковку MLflow.

Для обучения ResNet50 с настройками по умолчанию нужен NVIDIA GPU.

```bash
had download
had train
```

Для Transformer сначала подготовьте эмбеддинги.

```bash
had original-download
had original-extract
had train model=original_transformer training.batch_size=32
```

`python scripts/train_original.py --skip-extraction` запускает сравнение вариантов обеих моделей и дообучение Transformer. Лучшие чекпойнты выбираются по validation accuracy, затем оцениваются на тестовой выборке. Для повторения опубликованного обучения передайте прежние веса через `--resnet-weights` и `--transformer-weights`. По умолчанию ResNet50 инициализируется весами ImageNet, Transformer — случайно. [Параметры экспериментов](docs/original-training.md#эксперименты).

## Training framework

PyTorch Lightning управляет обучением, валидацией, чекпойнтами и early stopping. Используются AdamW и сумма CrossEntropy по девяти атрибутам.

## Data management

DVC версионирует [датасет PETA](data/peta.dvc) и [эмбеддинги MiniCPM](data/peta_embeddings.dvc). Обучение и пакетный инференс загружают данные через DVC. При пустом локальном хранилище код скачивает PETA из открытого источника и готовит разметку.

## Hydra

[Конфиги Hydra](configs/config.yaml) группируют параметры данных, препроцессинга, моделей, обучения, логирования, инференса и экспорта. Переопределения передаются через CLI, например `had train model=original_transformer training.batch_size=32`.

## Logging

MLflow пишет метрики, гиперпараметры и Git SHA. [Адрес сервера](configs/logging/mlflow.yaml) — `http://127.0.0.1:8080`. В `plots/` сохраняются журналы и графики loss, accuracy и macro F1. [Графики и результаты](docs/original-results.md#графики-и-полные-результаты).

## Production preparation

Чекпойнты сохраняются в `models/`. ResNet50 использует `original_resnet_peta.pt`, Transformer — `original_transformer_peta.pt` и каталог `original-minicpm-visual`. Для готовых чекпойнтов используйте [загрузчик весов](#откуда-скачиваются-веса).

### Model production packaging

```bash
had export
had tensorrt production.max_batch_size=8
```

`had export` сверяет логиты PyTorch и ONNX Runtime для батчей 1 и 2. Вход ResNet50 — изображения `[batch, 3, 224, 224]`, выход — `[batch, 53]`. Для `had export model=original_transformer` вход — готовые эмбеддинги MiniCPM `[batch, 1, 64, 3584]`. Команда `had tensorrt` собирает engine из ONNX через установленный NVIDIA `trtexec`.

## Infer

### Предсказания на изображениях

Для `had infer` по умолчанию нужен чекпойнт `models/original_resnet_peta.pt`. Если обучение ещё не создало его, скачайте [готовые веса](#откуда-скачиваются-веса) командой `python scripts/download_release_weights.py`. Для весов короткой CPU-проверки добавьте `inference.checkpoint=models/smoke_attributes.pt`.

Для примеров возьмите любой JPEG с кропом одного человека. Чтобы получить готовый кроп из PETA, выполните в окружении разработки:

```bash
had download
python -c "from pathlib import Path; from shutil import copyfile; copyfile(next(Path('data/peta/PETA dataset').rglob('*.jpg')), 'var/person.jpg')"
```

Без пути к изображению `had infer` использует тестовую часть PETA.

```bash
had infer inference.image=var/person.jpg
had infer inference.limit=10
```

Для проверки на MiniCPM + Transformer:

```bash
had infer model=original_transformer inference.device=cuda inference.image=var/person.jpg
```

Предсказания записываются в `var/predictions.jsonl`. Порог `inference.confidence_threshold` задаёт дополнительное условие для ответа `unknown`.

Оценка на тесте сохраняет accuracy, precision, recall, F1, support и матрицы ошибок.

```bash
had evaluate inference.device=cuda inference.batch_size=8 inference.output=var/resnet-test.json
had evaluate model=original_transformer inference.device=cuda inference.output=var/transformer-test.json
```

### Inference server

MLflow Serving принимает кропы и извлекает признаки. Упакуйте модель и запустите сервер.

```bash
had package model=original_transformer
mlflow models serve -m var/serving-model --env-manager local --host 127.0.0.1 --port 5001
```

Проверьте запуск по адресу [`/ping`](http://127.0.0.1:5001/ping). Из другого терминала выполните `python scripts/request_prediction.py var/person.jpg`. Скрипт отправляет POST-запрос на `/invocations`. По умолчанию сервер работает на CPU. Для CUDA задайте `HAD_DEVICE=cuda` перед запуском. Путь пакета задаётся через `production.mlflow_model`.

Для Triton экспортируйте ResNet50 в ONNX и подготовьте репозиторий моделей.

```bash
had export
had triton
```

На Windows с Docker Desktop в режиме Linux-контейнеров запустите сервер из корня проекта в PowerShell.

```powershell
$modelRepo = (Resolve-Path .\var\triton-models).Path
docker run --rm -p 127.0.0.1:8000:8000 --mount "type=bind,source=$modelRepo,target=/models,readonly" nvcr.io/nvidia/tritonserver:26.01-py3 tritonserver --model-repository=/models
```

В Linux с установленным `tritonserver` можно запустить сервер напрямую.

```bash
tritonserver --model-repository=var/triton-models
```

Этот пример использует ONNX Runtime на CPU. Когда модель `attributes` получит статус `READY`, из другого терминала выполните `python scripts/request_triton.py var/person.jpg`. Triton и видео-API по умолчанию используют порт 8000, поэтому запускайте их по очереди.

### Проверка сервиса

1. Откройте [`/health`](http://127.0.0.1:8000/health). Ожидается `"status": "ok"` и выбранное устройство в `runtime.device`.
2. В [Swagger](http://127.0.0.1:8000/docs) отправьте `SFSORT/Sample.mp4` через `POST /api/v1/jobs` и скопируйте `job_id` из ответа `202`.
3. В `GET /api/v1/jobs/{job_id}` дождитесь `completed`. При `failed` проверьте `error` и журнал сервера.
4. Скачайте MP4 через `GET /api/v1/jobs/{job_id}/result`. JSONL лежит рядом с видео в `var/outputs/` или в `outputs/` после копирования из Docker.
5. Остановите нативный сервер через **Ctrl+C** или контейнер через `docker stop had-api`.
