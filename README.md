# Восстановление карты PM2.5 Ташкента и оптимизация размещения датчиков

Курсовой проект по курсу «Оптимизация и численные методы».

**Репозиторий:** <https://github.com/EdelWeiss228/tashkent-air>

**Главные документы:**
- `REPORT.md` — семестровый отчёт с методами, таблицами, графиками и выводами.
- `JOURNAL.md` — журнал всех шагов, гипотез, проверок и тупиковых веток.
- `web/` — интерактивный веб-интерфейс (карта поля и размещения датчиков).
- `proposal.tex` / `proposal.pdf` — исходное задание.

## Ключевые результаты

- Источник — IQAir (71 станция: 67 low-cost, 4 референсных Uzhydromet), данные
  собраны через `r.jina.ai` и собственный декодер turbo-stream.
- Рабочий снимок — средние PM2.5 за 9–15.12.2026, 67 станций после чистки
  (`min_days=4`, исключён `Country House`, объединён дубль `110-school`).
- Задача 1: RBF + Тихонов, LOO-CV даёт **s=5.75 км, λ=0.001, RMSE=4.92 мкг/м³**
  (IDW p=2: 5.65; baseline средним: 6.19; λ=0 при s=5.75: 356.25 — численно
  неустойчиво). SVD: cond(Φ)=1.89e17, rank@1e-12 = 57/67; QR против нормальных
  уравнений при λ=0 различается на 0.999999.
- Задача 2: жадный выбор + L-BFGS-B снижает Σσ² на сетке оптимизации
  126.39 → 21.60 → **21.05** (82.9% / 83.3%). Пять рекомендуемых точек — в
  разреженных зонах юго-востока, северо-востока, юга, запада (подробности в
  `REPORT.md`).
- Валидация: жадный выбор лучше 100% из 300 случайных наборов (H2b); наивное
  сокрытие станции — отрицательный результат и объяснение (H2); размещение
  устойчиво к локальным s, λ и составу декабрьской сети; параметры поля сезонно
  нестабильны (H1 — ограничение); absolute levels зависят от калибровки low-cost
  (H3).

## Где что лежит

Данные и вычисления — на удалённом сервере в `~/Projects/tashkent-air`
(локальная копия кода и результатов синхронизируется через `rsync`).

```
proposal.tex / proposal.pdf   — исходное предложение проекта
REPORT.md                     — семестровый отчёт
JOURNAL.md                    — журнал шагов 0–31 и воспроизводимые команды
src/
  iqair_stream.py             — декодер turbo-stream из ответов IQAir
  fetch_iqair.py              — загрузка станций IQAir (через r.jina.ai) + сборка CSV
  rbf.py                      — RBF, Тихонов (QR/норм. уравнения), LOO-CV, IDW, дисперсия
  run_field.py                — задача 1: SVD, LOO-CV, карта поля и неопределённости
  run_placement.py            — задача 2: жадный выбор + L-BFGS-B, кривая Σσ²(k)
  audit_data.py               — воспроизводимый аудит данных → data_audit.json
  validate_placement.py       — H2: валидация сокрытием станций
  validate_placement_baselines.py — H2b: 300 случайных baseline
  analyze_reference.py        — H3: референсные Uzhydromet vs low-cost
  sensitivity_checks.py       — H4/H5: выброс, дубль, граница домена
  sensitivity_placement.py    — H6: чувствительность размещения к s, λ, сети
  sensitivity_min_days.py     — H7: чувствительность к порогу min_days
  web_app.py                  — веб-сервер: /api/meta, /api/state, статика
web/static/
  index.html, style.css, app.js — интерфейс: карта Leaflet, слайдеры, график
  leaflet.js, leaflet.css, LEAFLET_LICENSE.txt — локальный Leaflet 1.9.4
data/
  raw/iqair/map.html          — сохранённая страница карты (71 станция)
  raw/iqair/raw/*.data.gz     — сырые .data-ответы станций
  raw/iqair/stations/*.json   — разобранные детали и история (hourly/daily/monthly)
  processed/
    stations.csv              — координаты и метаданные станций
    hourly.csv, daily.csv, monthly.csv — PM2.5 и другие загрязнители
    snapshot_<tag>.csv        — снимок, использованный в задаче 1
results/                      — JSON с числами всех расчётов и проверок
figures/                      — графики (поле, дисперсия, размещение, валидация)
```

## Веб-интерфейс

Интерактивная страница на `http://<host>:8000/` строит карту поля PM2.5 и
размещения новых датчиков в реальном времени (сервер на стандартной библиотеке
Python + numpy/scipy, Leaflet 1.9.4 лежит локально в `web/static/`):

- слайдер количества новых точек `k = 1…15` — карта и график Σσ²(k) обновляются
  сразу (жадный выбор кэшируется до 15 шагов по паре `s, λ`, изменение `k`
  отдаётся за ~20–70 мс);
- масштаб ядра `s` (1–100 км) и регуляризация `λ` (10⁻⁸…1) с кнопкой возврата
  к оптимуму LOO-CV (`s=5.75`, `λ=0.001`);
- переключатель уточнения координат L-BFGS-B: жадный результат показывается
  сразу, уточнённый догружается в фоне и заменяет точки (для `k=5`:
  21.60 → 21.05, −2.54%; для `k=10`: 9.50 → 8.51);
- слои карты «Поле PM2.5» / «Дисперсия σ²» / «Скрыть», легенда, маркеры
  существующих станций и нумерованные новые датчики с ближайшей станцией;
- показатели LOO RMSE, Σσ² до/после, снижение %, кривая Σσ²(k) и список
  координат с переходом к точке по клику.

Запуск:

```bash
.venv/bin/python src/web_app.py --host 0.0.0.0 --port 8000
# локально для проверки:
.venv/bin/python src/web_app.py --host 127.0.0.1 --port 8000
```

API: `GET /api/meta`, `GET /api/state?k=5&s=5.75&lam=0.001&refine=0|1`,
`GET /api/health`. Фоновый слой карты — OpenStreetMap (нужен интернет у
браузера); сама карта поля, маркеры и интерфейс работают и без него.

Фоновый запуск на сервере и доступ через SSH-туннель, если порт 8000 закрыт
внешним firewall/ACL:

```bash
nohup .venv/bin/python -u src/web_app.py --host 0.0.0.0 --port 8000 \
  > web.log 2>&1 < /dev/null & echo $! > web.pid
# на локальной машине:
ssh -N -L 8000:127.0.0.1:8000 <user>@<server>
# затем открыть http://127.0.0.1:8000/
```

## Запуск на сервере

```bash
ssh <user>@<server>
cd ~/Projects/tashkent-air
export PATH="$HOME/.local/bin:$PATH"

# 0. Загрузка станций (докачивает отсутствующие, resume)
.venv/bin/python -u src/fetch_iqair.py --workers 5 --delay 1.0

# 1. Аудит данных
.venv/bin/python src/audit_data.py

# 2. Задача 1: восстановление поля (основной снимок 9–15.12.2026)
.venv/bin/python src/run_field.py --source daily --start 2026-12-09 --end 2026-12-15 --min-days 4
#    или месячный снимок:
# .venv/bin/python src/run_field.py --source monthly

# 3. Задача 2: размещение новых датчиков
.venv/bin/python src/run_placement.py --k 10 --grid 60 --cand-step 2 --refine-k 5

# 4. Валидация и проверки чувствительности
.venv/bin/python src/validate_placement.py
.venv/bin/python src/validate_placement_baselines.py
.venv/bin/python src/analyze_reference.py
.venv/bin/python src/sensitivity_checks.py
.venv/bin/python src/sensitivity_placement.py
.venv/bin/python src/sensitivity_min_days.py

# 5. Веб-интерфейс (порт 8000, тёплый кэш жадного выбора считается при старте)
.venv/bin/python src/web_app.py --host 0.0.0.0 --port 8000
```

Недельные и месячные снимки для H1 пересчитываются командами из `JOURNAL.md`
(раздел «Команды для воспроизведения на сервере»). Важно: `run_field.py` сохраняет
`field_latest.json`; после серии H1 основной снимок нужно пересчитать последним.

Локально нужен только код и документы; результаты забираются с сервера:

```bash
rsync -az -e "ssh -o BatchMode=yes" \
  <user>@<server>:Projects/tashkent-air/{data/processed,results,figures} ./
```

## Данные

Бесплатная публичная ретроспектива IQAir по станции: 48 часов почасово,
31 день посуточно, 11 месяцев помесячно (на 16.12.2026 — февраль–декабрь 2026,
январь у большинства станций пуст). Единицы — PM2.5 в мкг/м³
(`pm25.concentration`).
