# Скажи мне, кто твой шлиф — классификация сортов руды

Решение **Задачи 3** хакатона Норникель: по микрофотографии аншлифа (полированного
шлифа руды) определить **технологический сорт** и выделить фазы на пиксельном уровне.

Три сорта:
- 🟢 **рядовая** — обычные (крупные) срастания сульфидов, легко обогащается;
- 🔴 **труднообогатимая** — тонкие срастания / сильное замещение сульфидов нерудной фазой;
- 🔵 **оталькованная** — тальк > 10% (правило ТЗ), ортогонально типу срастания.

Работает и на обычных снимках, и на **гигапиксельных панорамах** (до ~600 Мпикс)
потоково, в пределах 5-минутного лимита.

---

## Как устроено решение

**Обучаемые модели + классическое CV.**

| Компонент | Что делает | Тип |
|---|---|---|
| **Классификатор сорта** — EfficientNet-B0 (ImageNet-претрейн) | классифицирует сорт по тайлам 256px, softmax усредняется по снимку/панораме → сорт | обучаемая CNN (3 класса) |
| **Сегментатор талька** — U-Net | пиксельная маска талька (обучен на Roboflow-разметке) | обучаемая CNN |
| Сегментация сульфида | Otsu + white top-hat (ловит тонкие иглы) | CV |
| Магнетит (серая фаза) | ярусный порог яркости | CV |
| Панорама | потоковая нарезка плитами + глобальные перцентильные пороги + карта тайлов/зон | CV + рендер |

> **Экспериментально (в работе):** 4-й класс `background` («руды нет / матрица») в
> классификаторе сорта — чтобы на тёмных панорамах не красить пустую матрицу как
> оталькованную. Веса `grade_effb0_4cls.pt`.

Метрика сорта — **image-level macro-F1** (softmax тайлов → усреднение по снимку →
argmax). Лучший результат на валидации ≈ **0.87** (3 класса).

---

## Структура проекта

### `src/` — библиотека (импортируется как `src.*`)

| Путь | За что отвечает |
|---|---|
| `src/pipeline.py` | **End-to-end анализ одного снимка**: сорт (CNN) + маски фаз + метрики + текст-заключение. `analyze(bgr, name, model, talc_model)` |
| `src/panorama.py` | **Потоковый анализ гигапиксельных панорам**: плитки, глобальные пороги, карта зон сортов, background-гейт |
| `src/visual.py` | Рендер-хелперы: карта тайлов/зон (`render_zoned_map`: квадратный или сглаженный режим), легенда уверенности |
| `src/phases.py` | 3-фазовая карта (сульфид/тальк/матрица) — прообраз псевдо-меток |
| `src/preprocess/` | Чтение (кириллица через `imread_u`), flat-field, CLAHE, тайлинг (`iter_tiles`, `Stitcher`, `PanoramaTiler`) |
| `src/sulfide/` | CV-сегментация сульфида (яркий, Otsu + top-hat) |
| `src/magnetite/` | CV-сегментация магнетита (серая фаза замещения) |
| `src/talc/` | `segment.py` — CV-детектор талька (fallback); **`unet.py` — обучаемый сегментатор талька** (модель + `predict_talc_prob/mask`) |
| `src/intergrowth/` | Классификатор **сорта**: `dataset.py` (тайлы+метки, классы) и `train.py` (обучение, image-level F1) |
| `src/report/` | PDF/CSV отчёты (кириллица через TTF-шрифт) |

### `scripts/` — CLI-утилиты

| Группа | Скрипты |
|---|---|
| **Данные / EDA** | `eda.py` (индексация), `build_dataset.py` (тайлы сорта, дедуп+сплит без утечки), `build_background_tiles.py` (тайлы класса background), `make_rel_manifest.py` |
| **Тальк (разметка→модель)** | `import_roboflow_talc.py` (импорт Roboflow-масок), `train_talc_unet.py` (обучение U-Net талька), `build_talc_*_patches.py`, `make_talc_*.py`, `calibrate_talc.py` |
| **Инференс** | `analyze.py` (снимок/папка), `run_panorama.py` (панорама) |
| **Демо / QA** | `preprocess_demo.py`, `sulfide_demo.py`, `segment_demo.py`, `talc_heatmap.py`, `test_talc_gate.py`, `make_labeling_guide.py`, `make_qa_contact.py` |

### `outputs/` — артефакты (генерируются, не в git)

| Путь | Содержимое |
|---|---|
| `outputs/models/` | Веса и истории обучения (см. таблицу ниже) |
| `outputs/eda/` | `images_index.csv` — индекс датасета |
| `outputs/patches3/` | Тайлы классификатора сорта + `manifest.csv` (3 класса) / `manifest4.csv` (+background) |
| `outputs/talc_roboflow/` | Импортированная пиксельная разметка талька (images/masks/qa + manifest) |
| `outputs/talc_unet/` | История/QA обучения U-Net талька |
| `outputs/reports/` | PDF/CSV/маски результатов инференса |
| `outputs/feedback/` | Пул экспертной проверки (active learning) |

### Модели `outputs/models/`

| Файл | Роль | Статус |
|---|---|---|
| `grade_effb0.pt` | Классификатор сорта, 3 класса (ordinary/refractory/talcose) | **основной**, F1≈0.87 |
| `grade_effb0_4cls.pt` | То же + класс background (для панорам) | экспериментальный |
| `talc_unet.pt` | U-Net сегментации талька | интегрирован, Dice≈0.61 |
| `talc_effb0.pt`, `talc_roboflow_effb0.pt` | Патч-классификаторы талька | заменены U-Net |

### Прочее
- `app.py` — Streamlit-интерфейс (одиночный снимок + панорама).
- `configs/dataset.yaml` — пути к данным и классам.
- `../data/` — исходные снимки (`Фото руд по сортам. ч1/ч2`, `Панорамы`) и
  пиксельная разметка талька (`sdfsd.png-mask-semantic`, Roboflow-экспорт).

---

## Установка

Python 3.10+. Для **инференса и интерфейса**:

```bash
pip install -r requirements.txt
pip install torch torchvision            # CPU или CUDA-сборка под вашу систему
pip install streamlit streamlit-image-coordinates reportlab
```

> На Windows пути с кириллицей поддержаны (чтение через `np.fromfile`+`imdecode`).
> PDF-отчёты используют системный шрифт (Arial на Windows, DejaVuSans на Linux).

---

## Docker

Образ основан на `pytorch/pytorch` — внутри уже torch/torchvision+CUDA, поэтому
работает и инференс (CPU), и обучение (`--gpus all`). Веса моделей вложены в образ.

**Сборка:**
```bash
docker build -t nornick-ore .
```

**Веб-интерфейс (инференс, порт 8501):**
```bash
docker run --rm -p 8501:8501 nornick-ore
# открыть http://localhost:8501
```

**С GPU и своими данными** (для панорам/обучения):
```bash
docker run --rm --gpus all -p 8501:8501 \
    -v /путь/к/датасету:/app/data \
    -v $(pwd)/outputs:/app/outputs \
    nornick-ore
```

### 📁 Данные для обучения — куда класть (проверяющим)

Нужно скачать **два датасета** в папку данных (снаружи — любая ваша папка,
монтируется в контейнер как **`/app/data`**):
1. **датасет организаторов** (фото руд по сортам + панорамы) — с платформы хакатона;
2. **Roboflow-разметка талька** (для обучения U-Net) — по прямой ссылке.

Точные ссылки, команды скачивания и структура папок — в
[`data/README.md`](data/README.md). Путь можно переопределить переменной `NORNICK_DATA`.

**Запустить обучение внутри контейнера** (данные смонтированы в `/app/data`):
```bash
docker run --rm --gpus all \
    -v /путь/к/датасету:/app/data \
    -v $(pwd)/outputs:/app/outputs \
    nornick-ore bash -c "\
      python scripts/eda.py --config configs/dataset.yaml && \
      python scripts/build_dataset.py --config configs/dataset.yaml && \
      python -m src.intergrowth.train --manifest outputs/patches3/manifest.csv --epochs 20 --batch 96"
```
Результаты (индекс, тайлы, веса, отчёты) окажутся в примонтированной `outputs/`.

---

## Запуск (инференс)

Нужны веса `outputs/models/grade_effb0.pt` (сорт) и, опционально,
`outputs/models/talc_unet.pt` (тальк; иначе — CV-детектор).

**Интерфейс (рекомендуется):**
```bash
python -m streamlit run app.py
```
- вкладка **Одиночный снимок**: сорт, пиксельные маски фаз, метрики, выгрузка PDF/CSV;
- вкладка **Панорама**: потоковый обзор — квадратная карта 256px-тайлов с сеткой
  и подписями; **клик по карте** разворачивает тайл 256px (оригинал + сорт).

**CLI — один снимок или папка:**
```bash
python scripts/analyze.py --image "путь/к/шлифу.jpg"
python scripts/analyze.py --dir   "путь/к/папке" --out outputs/reports
# тальк-модель: --talc-weights outputs/models/talc_unet.pt (по умолчанию)
```

**CLI — панорама:**
```bash
python scripts/run_panorama.py "путь/к/панораме.jpg"
```
На выходе: `*_report.pdf`, `*_metrics.csv`, `*_grademap.jpg`, `*_preview.jpg`.

---

## Обучение

### Классификатор сорта
```bash
# 1. Индекс датасета (пути/классы — в configs/dataset.yaml)
python scripts/eda.py --config configs/dataset.yaml            # -> outputs/eda/images_index.csv

# 2. Нарезка тайлов (дедуп + сплит по образцам без утечки)
python scripts/build_dataset.py --config configs/dataset.yaml \
    --tile 256 --overlap 64 --sulf-min 0.12 --max-tiles 30     # -> outputs/patches3/ + manifest.csv

# 3. Обучение (3 класса)
python -m src.intergrowth.train \
    --manifest outputs/patches3/manifest.csv --epochs 20 --batch 96
#   -> outputs/models/grade_effb0.pt
```

Ключевое: веса классов (talcose мало), `label_smoothing=0.05`, аугментации
(RandomErasing, dropout 0.3), AdamW + CosineAnnealing, AMP. Чекпоинт — по лучшему
**image-level macro-F1**.

### Сегментатор талька (U-Net)
Сначала скачать пиксельную разметку талька (Roboflow) в `data/` — см.
[`data/README.md`](data/README.md):
```bash
cd data && curl -L "https://app.roboflow.com/ds/HDEyLxhMva?key=YdPG29CxZB" -o talc.zip \
    && unzip talc.zip -d sdfsd.png-mask-semantic && rm talc.zip && cd ..
```
Затем:
```bash
# 1. Импорт Roboflow-разметки (PNG Masks For Semantic Segmentation)
python scripts/import_roboflow_talc.py --src "data/sdfsd.png-mask-semantic"
#   -> outputs/talc_roboflow/ + manifest.csv

# 2. Обучение U-Net
python scripts/train_talc_unet.py --epochs 60 --crop 512 --batch 4
#   -> outputs/models/talc_unet.pt
```

### 4-й класс background (эксперимент, для панорам)
```bash
python scripts/build_background_tiles.py --per-slide 6 --pano-per 120  # -> manifest4.csv
python -m src.intergrowth.train --manifest outputs/patches3/manifest4.csv \
    --classes ordinary,refractory,talcose,background --epochs 18 --batch 64
#   -> outputs/models/grade_effb0_4cls.pt
```

---

## Про тальк (важно и честно)

Раньше пиксельной разметки талька не было (только грубые экспертные синие контуры),
и CV-детектор талька был ненадёжен. Теперь тальк **размечен пиксельно** (Roboflow,
13 снимков) и обучен **U-Net** (`talc_unet.pt`, val Dice ≈ 0.61), который в пайплайне
даёт маску талька вместо CV.

Ограничение остаётся честным: датасет крошечный (9 train-снимков), поэтому по
**доле площади** талька модель пока не попадает в требуемые ТЗ **±3%** (переоценивает
на тёмных зонах). Рычаги роста: больше размеченных снимков, претрейн-энкодер (smp),
калибровка порога. Итоговый **сорт** по-прежнему определяет классификатор снимка
(talcose F1 ≈ 0.87), а тальк-маска служит локализацией/визуализацией.

---

## Экспертное правило и ограничения

- Сорт даёт **CNN** (по виду тайла), а не подсчёт цветных пикселей.
- На панораме классифицируются **только рудоносные** тайлы; тёмная безрудная матрица
  сорта не получает. Экспериментальный класс `background` усиливает это на тёмных
  панорамах (иначе матрица ложно уходит в talcose).
- Основная путаница модели — рядовая ↔ труднообогатимая (близкие текстуры).

---

## Руководство: разбор случаев

- **Рядовая.** Крупные целые сульфидные зёрна → 🟩 (обычные срастания), уверенный `ordinary`.
- **Труднообогатимая.** Сульфид раздроблен/замещён → 🟥 (тонкие срастания), высокая `p_refractory`.
- **Оталькованная.** Высокая `p_talcose`; тальк-маска 🟦 из U-Net локализует тальк.
- **Смешанный снимок.** Разные тайлы 256px → разные классы → карта показывает **оба
  типа** пространственно.
- **Барренная панорама.** Мало сульфида → мало цветных зон на сером фоне (корректно:
  нет руды — нет сорта).

## Дополнительные возможности (доп. пожелания ТЗ)

- **Экспертная проверка (active learning).** В drill-down панорамы геолог отмечает
  верный сорт тайла → пул дообучения (`outputs/feedback/<класс>/` + `feedback.csv`).
- **Метаданные.** Масштаб/увеличение из имени файла; тип месторождения и условия
  съёмки — в UI и PDF.
- **Карта уверенности (heatmap).** В UI и PDF.
- **Экспорт в ГИС.** Выгрузка карты сортов панорамы в **GeoJSON** (полигон на тайл + сорт).
