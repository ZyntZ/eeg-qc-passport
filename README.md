# EEG QC Passport (v0.6.0)

> **Language:** **English** | **[Документация на русском языке (README_RU.md)](README_RU.md)**

A lightweight, read-only quality control (QC) engine for university EEG teaching labs, resting-state recordings, and introductory neurofeedback / BCI sessions, paired with an automated passport for the classic eyes-closed / eyes-open Berger alpha reactivity test (8-13 Hz).

In undergraduate physiology and BCI classrooms, students frequently spend a third of a 90-minute lab session recording 50/60 Hz mains hum, dry occipital electrodes, loose ear references, gel salt-bridges, or jaw EMG without noticing until spectral analysis at the end. Conversely, healthy participants with a low-voltage desynchronized resting EEG phenotype (~15-20% of adults) show clean electrode contact yet no prominent eyes-closed alpha peak, causing students to repeatedly re-apply working electrodes or get mislabeled as neurofeedback "non-responders".

---

## Core Features (`qc_engine.py`)

1. **3-Second Pre-Recording Traffic Light (`check_live_window`)**
   Evaluates a short 2-4 s live buffer before trial onset, outputs per-channel `PASS / WARN / FAIL` status, and returns plain-language fix hints (`check O1 contact / add gel`, `remove excess gel bridge between Fp1-Fp2`, `check ear reference A1/A2`, `move power adapter away - 50 Hz hum`, `ask participant to relax jaw - high-frequency EMG`).
2. **Strict Separation of Technical Signal Quality vs. Physiological Alpha Reactivity**
   Technical recording validity (`PASS / PASS_WITH_WARNINGS / BLOCK`) is evaluated independently of 8-13 Hz alpha modulation:
   - If technical contact is clean but eyes-closed / eyes-open 8-13 Hz power ratio is near 1.0, the recording passes technical QC with a clear note explaining normal low-alpha / desynchronized resting EEG variants (Zhirmunskaya, 1991; Bazanova & Vernon, 2014).
   - If technical defects fail critical channels, spectral / neurofeedback metrics are blocked instead of plotting noise.
3. **Fast Per-Amplifier Threshold Auto-Calibration (`calibrate_b.py`)**
   Derives device-specific RMS, step, and drift bounds from 10-15 clean reference recordings of a given amplifier (EDF/BDF/LSL), eliminating the massive false-rejection spike that occurs when fixed thresholds from one headset are applied to another ADC / reference montage.
4. **Tracked Technical & Physiological Indicators (`v0.6.0`):**
   - *Technical:* open / flat channel, ADC saturation / clipping, 50/60 Hz line-noise ratio, step jumps, linear baseline drift, local electrolyte salt-bridge (`r > 0.995` with near-zero difference variance between adjacent sites, invisible to built-in kOhm impedance meters), global reference crosstalk, and electrode impedance (when reported by hardware).
   - *Physiological (flagged separately and excluded prior to Welch PSD):* frontal eye-blink artifacts (EOG, 0.5-10 Hz) and high-frequency cranial / jaw muscle tension (EMG, 30-45 Hz).
5. **Read-Only Raw Data Philosophy (`render_html_passport`)**
   Following the principle *"EEG is better left alone"* (Delorme, 2023), raw `.edf` files are never overwritten or destructively filtered; every self-contained offline HTML passport records the rule-set hash and exact `SHA-256` checksums of the original EDF files.

---

## Reproducible Benchmarks on Public Datasets

### Study 1 - Clinical 64-Channel EEG (`PhysioNet EEGMMIDB v1.0.0`)
109 healthy subjects, 218 EDF files (BCI2000, 64 channels, 160 Hz, eyes-open `R01` and eyes-closed `R02` runs; ODC-By 1.0). Device profile calibrated on the first split (`n = 54` by subject-ID MD5 hash) and evaluated on a strict unseen holdout split (`n = 55`) plus 90 controlled defect injections across 6 artifact classes ([`results/calibration.json`](results/calibration.json), [`results/study_summary.json`](results/study_summary.json)):

| Holdout Evaluation Mode (`n = 55`) | Specificity (Clean Runs Passed) | False Rejection Rate (FPR) | Sensitivity Across 6 Defect Types (90 Tests) |
|---|---:|---:|---:|
| Consumer dry-headset defaults (uncalibrated) | 43.6% | 56.4% | 100.0% |
| Fixed generic lab thresholds | 69.1% | 30.9% | 100.0% |
| **Auto-calibrated device profile (`v0.6.0`)** | **96.4%** | **3.6%** | **100.0%** |

![Holdout n=55 specificity and 6-defect sensitivity](results/fig1_calibration_holdout.png)

![Technical quality vs physiological alpha response across 109 subjects](results/fig3_physio_vs_tech.png)

Across all 109 subjects after calibration:
- Median eyes-closed / eyes-open 8-13 Hz power ratio in occipital channels: **x3.52** (`O1`) and **x3.46** (`O2`) vs. **x1.42-1.71** in frontal channels.
- Clear occipital Berger alpha response (`>= x1.78`) observed in **83.5%** of healthy subjects (91 / 109).
- **16.5%** of healthy subjects (18 / 109, e.g. `S005`, `S051`) have technically clean signals without a strong alpha peak and are preserved as valid recordings rather than rejected as hardware failures.

### Study 2 - Consumer 14-Channel Headset (`UCI EEG Eye State`, Emotiv EPOC)
14 channels, 128 Hz, 14,980 samples/epochs with ground-truth camera eye-state labels (`CC0-1.0`, [`results/study_consumer_summary.json`](results/study_consumer_summary.json)):
- Occipital `O1/O2` 8-13 Hz EC/EO ratio is **x1.05-1.08** (max **x1.17** across channels vs. **x3.52** on clinical wet EEG), demonstrating why teaching and neurofeedback tasks require device-class baseline validation.
- Rule-based frontal blink detection (`AF3`, `AF4`, `F7`) matches camera ground-truth open-eye intervals in **80-88%** of events without ML training.
- Large DC offset (`~4000 uV`) is automatically caught prior to calibration.

![Clinical EEG vs consumer headset baseline](results/fig4_clinical_vs_consumer.png)

---

## Quickstart & Full Reproduction (~2 sec unit check)

```bash
pip install -r requirements.txt

# 1. Fast self-check & unit tests (no dataset download required, ~2 s)
python3 qc_engine.py
pytest -v test_qc.py

# 2. Reproduce both studies from scratch (~300 MB open data, no API keys)
bash fetch_all.sh
python3 run_study.py
python3 calibrate_b.py
python3 run_study_consumer.py
python3 make_passports.py
python3 make_figures.py
```

Note: Classroom UI hints and sample HTML reports (`results/passport_*.html`) are localized in Russian for undergraduate physiology labs; core engine code (`qc_engine.py`), test suite (`test_qc.py`), and JSON result schemas (`results/*.json`) use English identifiers.

---

## Current Scope & Limitations
- The `100.0%` sensitivity score across 90 tests reflects controlled artifact injections; real classroom hair/motion/dry-contact variability is scheduled for prospective validation on university `Encephalan` EDF recordings and a `100+` student classroom pilot with blind dual-expert labeling.
- The `1000 uV` saturation bound is a conservative fallback until read from the specific amplifier's ADC specification.
- Designed strictly for educational laboratories and research / neurofeedback pre-screening (not a diagnostic medical device).

## License & Credits
MIT License ([`LICENSE`](LICENSE)).
Author: **Anna Sokolova** (Academy of Biology and Medicine, Southern Federal University, Rostov-on-Don).
Scientific advisor: **Dr. Dmitry M. Lazurenko** (Research Center for Neurotechnologies, Southern Federal University).

---

<details>
<summary><b>Полная документация на русском языке (развернуть или открыть <a href="README_RU.md">README_RU.md</a>)</b></summary>

<br>

# EEG QC Passport (v0.6.0)

Локальный инструмент автоматического контроля качества учебных и лабораторных ЭЭГ-записей и стандартной пробы закрытия/открытия глаз (реакция Бергера, 8–13 Гц).

Проект решает типовую проблему нейрофизиологического практикума: студент не всегда успевает распознать оторванный электрод, соляной мостик или проблему референта до начала записи, а отсутствие альфа-пика на спектре ошибочно принимается за поломку прибора или ошибку студента.

---

## Что делает движок

1. **Онлайн-проверка при постановке электродов (`check_live_window`)** — по короткому окну 2–4 с показывает светофор по каналам (`PASS / WARN / FAIL`) и выдаёт конкретные подсказки на русском языке до старта записи («поправьте контакт O1», «проверьте референтный электрод», «отодвиньте блок питания — наводка 50 Гц», «попросите испытуемого расслабить челюсть — ЭМГ»).
2. **Разделение технического качества сигнала и физиологической реакции** — вердикт по качеству записи (`PASS / PASS_WITH_WARNINGS / BLOCK`) выносится независимо от выраженности альфа-ритма. При чистом сигнале без прироста 8–13 Гц выдаётся формулировка *«реакция не обнаружена»* с пояснением об индивидуальном низкоамплитудном / десинхронизированном типе ЭЭГ (по классификации Е. А. Жирмунской). При техническом браке физиологический расчёт блокируется.
3. **Автокалибровка порогов под профиль прибора (`calibrate_b.py`)** — устраняет избыточную отбраковку при переносе правил между гарнитурами и клиническими энцефалографами с разной схемой референта, АЦП и входным сопротивлением.
4. **Контролируемые технические и физиологические признаки (v0.6.0):**
   - технические: обрыв контакта (плоский канал), насыщение усилителя, сетевая наводка 50/60 Гц, ступеньки потенциала, линейный дрейф базовой линии, локальный соляной мостик (`r > 0.995`), глобальная перекрёстная помеха референта (`crosstalk`), подэлектродный импеданс (при передаче прибором в кОм);
   - физиологические (выделяются отдельно и вырезаются перед расчётом спектра): глазодвигательные артефакты морганий (ЭОГ, 0,5–10 Гц) и высокочастотная мышечная активность (ЭМГ, 30–45 Гц).
5. **Самодостаточный HTML-паспорт записи (`render_html_passport`)** — отчёт на русском языке без внешних сетевых зависимостей с версией правил, хэшем параметров и контрольными суммами `SHA-256` исходных EDF-файлов (исходные файлы никогда не перезаписываются).

---

## Результаты вычислительной проверки на открытых данных

### Исследование 1 — PhysioNet EEG Motor Movement/Imagery Dataset v1.0.0
109 здоровых испытуемых, 218 EDF-файлов (клиническая система BCI2000, 64 канала, 160 Гц, пробы с открытыми и закрытыми глазами R01/R02; лицензия ODC-By 1.0). Калибровка профиля выполнена на первой половине выборки (`n = 54` по MD5-хэшу ID), проверка — на независимой отложенной выборке (`holdout n = 55`):

| Режим проверки на holdout (`n = 55`) | Специфичность (допуск чистых записей) | Ложная отбраковка (FPR) | Чувствительность к 6 типам брака (90 тестов) |
|---|---:|---:|---:|
| Дефолты сухой гарнитуры без калибровки | 43,6% | 56,4% | 100,0% |
| Фиксированный лабораторный порог | 69,1% | 30,9% | 100,0% |
| **Адаптивный профиль прибора (v0.6.0)** | **96,4%** | **3,6%** | **100,0%** |

![Отложенная выборка holdout n=55 и детекция 6 типов брака](results/fig1_calibration_holdout.png)

![Разделение технического качества и физиологического альфа-ответа у 109 испытуемых](results/fig3_physio_vs_tech.png)


По всем 109 испытуемым после калибровки:
- медианный прирост мощности 8–13 Гц при закрытии глаз в затылочных отведениях: **×3,52** (`O1`) и **×3,46** (`O2`) против **×1,42–1,71** во фронтальных каналах;
- выраженная затылочная реакция (`≥ ×1,78`) наблюдается у **83,5%** испытуемых (91 чел.);
- у **16,5%** здоровых испытуемых (18 чел., напр. `S005`, `S051`) при технически чистой записи альфа-реакция не выражена — движок корректно относит такие записи к технически годным со статусом *«реакция не обнаружена»*.

### Исследование 2 — UCI EEG Eye State (потребительская гарнитура Emotiv EPOC)
14 каналов, 128 Гц, 14 980 эпох с синхронной видеометкой положения век (`CC0-1.0`):
- отношение мощности 8–13 Гц ГЗ/ГО в `O1/O2` составляет **×1,05–1,08** (максимум по всем каналам **×1,17** против **×3,52** на клинической системе), что показывает необходимость предварительной валидации учебного упражнения под конкретный класс гарнитуры;
- детектор морганий во фронтальных каналах (`AF3`, `AF4`, `F7`) без машинного обучения совпадает с видеометкой открытых глаз в **80–88%** событий;
- постоянное смещение `~4000 мкВ` автоматически блокируется проверкой профиля прибора до калибровки.

![Клинический ЭЭГ против потребительской гарнитуры](results/fig4_clinical_vs_consumer.png)


---

## Быстрый старт и воспроизведение с нуля

```bash
pip install -r requirements.txt

# 1. Быстрая проверка движка и автотесты (без загрузки датасетов, ~2 с)
python3 qc_engine.py
pytest -v test_qc.py

# 2. Полное воспроизведение обоих исследований (~300 МБ открытых данных, без ключей API)
bash fetch_all.sh
python3 run_study.py
python3 calibrate_b.py
python3 run_study_consumer.py
python3 make_passports.py
python3 make_figures.py
```

Готовые таблицы, сводки JSON, графики `fig1..fig5` и примеры HTML-паспортов (`passport_S001_alpha.html`, `passport_S005_desync.html`, `passport_S001_broken_setup.html`) сохраняются в каталоге `results/`.

---

## Ограничения текущей версии
- Порог насыщения `1000 мкВ` при автокалибровке задан как консервативная инженерная граница клиппинга (на чистых записях реальный предел АЦП напрямую не наблюдается) и уточняется по паспорту конкретного усилителя.
- На очных студенческих записях со слепой разметкой двух независимых нейрофизиологов планируется отдельная пилотная валидация (целевые ориентиры пилота: чувствительность `≥ 90%`, специфичность `≥ 95%`).
- Программа предназначена для учебного практикума и исследовательского предконтроля данных; медицинским изделием не является и клинических диагнозов не ставит.

## Лицензия и авторство
Код распространяется под лицензией MIT (`LICENSE`). Автор: Анна Соколова (АБиМ ЮФУ). Научный консультант проекта: Д. М. Лазуренко, старший научный сотрудник АБиМ им. Д. И. Ивановского ЮФУ.

</details>
