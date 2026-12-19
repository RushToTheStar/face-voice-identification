# Експериментальний стенд: ідентифікація користувачів за неповними бімодальними біометричними даними

[English](README.md) | **Українська**

Ідентифікація користувачів за обличчям і голосом, коли дані неповні. Модальності — обличчя й голос; неповнота — відсутність однієї модальності, зменшене зображення обличчя (12 і 8 пікселів) і коротке мовлення (2 с і 1 с).

Нижче описано відтворення експериментів на відкритому наборі VoxCeleb1 на одній машині. Стенд — набір незалежних програм, що обмінюються файлами: дорогі кроки (відео, кадри, вектори ознак) виконуються один раз, досліди повторюються на готових векторах. Усі програми за призначенням перелічено в розділі 8.

Частина дослідів використовує власні записи людей, що брали участь у досліді. Цих записів у репозиторії немає; відповідні програми (`own_eval.py`, `call_*.py`, `combo_person.py`, `voiceclone/`) можна застосувати до своїх записів. Записи розкладаються по теці на людину в `data/own/<ім'я>/`; їхні вектори ознак: `.venv/bin/python own_eval.py --root data/own --models data/VoxCeleb/models --voice-enc resnet293-LM --out results/own_resnet293-LM`.

## 1. Машина й середовище

- Ubuntu 24.04 (або WSL2), Python 3.12, `ffmpeg`, `git`.
- GPU NVIDIA з CUDA 12.6 (перевірено на 12 ГБ). Без GPU працюють прототип і досліди на готових векторах; вектори ознак і породження зображень на процесорі займуть набагато більше часу.
- Кілька сотень гігабайтів на диску (відео, кадри, вектори, моделі).

Усі команди виконуються з кореня репозиторію. Середовища розділено, бо частина пакетів між собою конфліктує:

```bash
python3.12 -m venv .venv       && .venv/bin/pip install -r requirements/main.txt        # основне: усі кроки, крім позначених
python3.12 -m venv .venv_mp    && .venv_mp/bin/pip install -r requirements/mediapipe.txt  # ключові точки обличчя
python3.12 -m venv .venv_holos && .venv_holos/bin/pip install -r requirements/holos.txt   # синтез мовлення HolosTTS
git clone https://github.com/foivospar/Arc2Face third_party/Arc2Face                      # породження зображень
```

Інші файли в `requirements/`: `client.txt` — окрема машина лише для клієнта прототипу; `styletts2_target.txt` і `text_target.txt` — бібліотеки для `voiceclone/` (ставляться через `pip install --target` і підключаються через `PYTHONPATH`).

Перевірка встановлення на синтетичних даних (без моделей і VoxCeleb):

```bash
for f in splits metrics fusion bimodal train_id voice_embed voice2face svhf_baseline synth_eval face_degrade face_embed vox_pick asr_challenge; do
  .venv/bin/python $f.py --selftest; done
```

Далі в командах: `PY=.venv/bin/python; V=data/VoxCeleb; E=$V/emb; M=$V/models`.

## 2. Моделі

| Каталог у `$M` | Модель | Як отримати |
|---|---|---|
| `insightface/models/antelopev2` | SCRFD + ArcFace | завантажує insightface під час першого запуску `face_embed.py` |
| `ecapa` | ECAPA-TDNN | завантажує `voice_embed.py` (`speechbrain/spkrec-ecapa-voxceleb`) |
| `wespeaker/resnet293-LM` | ResNet-293 (ONNX) | файл `.onnx` моделі ResNet-293-LM з https://huggingface.co/Wespeaker |
| `arc2face`, `sd15`, `insightface/.../arcface.onnx` | Arc2Face, частини Stable Diffusion 1.5 | `$PY arc2face_synth.py --download --models $M` |

Whisper-small і WavLM-base-plus завантажуються автоматично з Hugging Face.

Для досліду з тривимірною формою обличчя потрібні FLAME 2020 і вкладення ключових точок MediaPipe — лише після реєстрації на https://flame.is.tue.mpg.de (некомерційна ліцензія), а також модель ключових точок MediaPipe:

```
data/flame/flame_data/FLAME2020/generic_model.pkl
data/flame/flame_data/embedding/mediapipe_landmark_embedding.npz
data/flame/face_landmarker.task   # https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

## 3. Дані VoxCeleb1

VoxCeleb1 видається за запитом (https://www.robots.ox.ac.uk/~vgg/data/voxceleb/). Потрібні звук і розмітка:

```
data/VoxCeleb/vox1_dev_wav/wav/<id>/<youtube_id>/<utt>.wav
data/VoxCeleb/vox1_test_wav/wav/...
data/VoxCeleb/vox1_dev_txt.zip, vox1_test_txt.zip
data/VoxCeleb/vox1_meta.csv
```

Склад осіб зафіксовано в `selection*.csv` (50 осіб для ідентифікації, 40 тестових, три додаткові навчальні частини — разом 1 194 навчальні особи), поділи — у `splits.csv` і `splits_test.csv`. VoxCeleb1 містить лише звук, тому відео повторно завантажуються з YouTube, а `vox_pick.py` відновлює час кожного висловлювання за взаємною кореляцією звуку й вирізає кадри обличчя з цього проміжку. Частина відео з часом стає недоступною, тож осіб може вийти дещо менше, ніж у переліку.

```bash
for s in "dev selection.csv utterances.csv tracks.csv vox1_dev_txt.zip" \
         "test selection_test.csv utterances_test.csv tracks_test.csv vox1_test_txt.zip" \
         "extra selection_extra.csv utterances_extra.csv tracks_extra.csv vox1_dev_txt.zip" \
         "extra2 selection_extra2.csv utterances_extra2.csv tracks_extra2.csv vox1_dev_txt.zip" \
         "extra3 selection_extra3.csv utterances_extra3.csv tracks_extra3.csv vox1_dev_txt.zip"; do
  set -- $s
  $PY vox_pick.py download --selection $2 --videos $V/vox1_videos/$1 --sleep 1
  $PY vox_pick.py txt      --selection $2 --zip $V/$5 --out $3 --tracks $4
  $PY vox_pick.py frames   --utterances $3 --tracks $4 --videos $V/vox1_videos/$1 --out $V/vox1_frames/$1 --fps 1
done
```

## 4. Вектори ознак

```bash
# обличчя: ArcFace і кут повороту голови для кожного кадру; копії, зменшені до 12 і 8 пікселів
for s in dev test extra extra2 extra3; do
  $PY face_embed.py --frames $V/vox1_frames/$s --out $E/face_$s --root $M/insightface --device cuda --max-per-utt 3
done
for s in dev test; do $PY face_degrade.py --emb $E/face_$s --frames $V/vox1_frames/$s --root $M/insightface --px 12 8 --device cuda; done

# голос, ECAPA-TDNN: повні висловлювання й середні фрагменти 2 с і 1 с
$PY voice_embed.py --utterances utterances.csv      --out $E/voice_dev.npz  --cache $M/ecapa --device cuda
$PY voice_embed.py --utterances utterances_test.csv --out $E/voice_test.npz --cache $M/ecapa --device cuda
for s in extra extra2 extra3; do $PY voice_embed.py --utterances utterances_$s.csv --out $E/voice_$s.npz --cache $M/ecapa --device cuda; done
for k in 2 1; do for s in dev test; do
  u=$([ $s = dev ] && echo utterances.csv || echo utterances_test.csv)
  $PY voice_embed.py --utterances $u --out $E/voice_${s}_${k}s.npz --cache $M/ecapa --device cuda --crop-sec $k
done; done

# голос, ResNet-293 (основна мережа ознак голосу)
W=$E/ws_resnet293-LM; RN=$M/wespeaker/resnet293-LM
for c in 0 2 1; do suf=$([ $c = 0 ] && echo "" || echo "_${c}s")
  $PY voice_embed_ws.py --model $RN --utterances utterances_test.csv --out $W/voice_test$suf.npz --crop-sec $c; done
$PY voice_embed_ws.py --model $RN --utterances utterances.csv --out $W/voice_dev.npz --fast
for s in extra extra2 extra3; do $PY voice_embed_ws.py --model $RN --utterances utterances_$s.csv --out $W/voice_$s.npz --fast; done
```

Кроки цього й попереднього розділів відновлюються після переривання: готове пропускається.

## 5. Досліди

Результати записуються в `results/`.

**Голос і тривимірна форма обличчя (1 216 осіб)**

```bash
.venv_mp/bin/python flame_vox.py lmk --workers 8    # ключові точки MediaPipe
$PY flame_vox.py fit --workers 8                    # підгонка FLAME
$PY flame_vox.py eval                               # регресія, перестановкові критерії, контроль умов зйомки -> results/flame_vox.json
.venv_mp/bin/python flame_viz.py frames && $PY flame_viz.py video   # наочний показ
```

**Відображення «голос → обличчя»**

```bash
D="--voice $E/voice_dev.npz,$E/voice_extra.npz,$E/voice_extra2.npz,$E/voice_extra3.npz --face $E/face_dev,$E/face_extra,$E/face_extra2,$E/face_extra3 --voice-test $E/voice_test.npz --face-test $E/face_test"
$PY voice2face.py --mode open $D --save-all-preds --out results/v2f7/n1194     # однобічна модель; обсяг навчання — менше частин у --voice/--face
$PY gender_baseline.py $D --out results/gender_baseline                          # базовий рівень «лише стать»
$PY svhf_baseline.py   $D --out results/svhf                                     # відтворення підходу SVHF
$PY v2f_improve.py --mode std --model two --tau 0.2 --fusion --out results/v2f_imp/two_tau02   # двогілкова модель, 7 поділів
$PY v2f_improve.py --mode cv  --model two --tau 0.2 --seeds 0 --out results/v2f_imp/two_tau02  # перехресна перевірка на 1 234 особах
for m in std cv; do for e in r293 ecapa; do $PY v2f_ext.py train --mode $m --enc $e; done; done
$PY v2f_ext.py report                                                            # ансамбль 7 і 14 моделей, фрагменти 2 с і 1 с
$PY combo_eval.py                                                                # двовимірний + тривимірний шлях + стать (після досліду з тривимірною формою)
# зображення облич з голосу (GPU)
for s in 0 1 2 3 4 5 6; do
  $PY synth_eval.py --pred results/v2f7/n1194_pred_s$s.npz --face $E/face_test --frames $V/vox1_frames/test \
      --meta $V/vox1_meta.csv --models $M --out $V/synth/seeds7/n1194/s$s --num 2 --seed $s --voice-only
done
$PY synth_agg.py --root $V/synth/seeds7 --out results/synth7_summary
$PY galign.py                                                                    # узгодження статі перед породженням
$PY face_gender.py --out results/face_gender_ga.json
```

**Ідентифікація за повними й неповними даними**

```bash
for h in arcface cosface; do
  $PY train_id.py --modality face  --face $E/face_test       --splits splits_test.csv --scheme B --head $h --out results/idtest_face_B_$h
  $PY train_id.py --modality voice --voice $E/voice_test.npz --splits splits_test.csv --scheme B --head $h --out results/idtest_voice_B_$h
done
$PY train_id.py --modality face --face $E/face_dev --splits splits.csv --scheme B --no-early-stop --epochs 200 --out results/curves_face
VS="full=$W/voice_test.npz 2s=$W/voice_test_2s.npz 1s=$W/voice_test_1s.npz"
for k in 1 3 0; do                                   # 1 або 3 зразки реєстрації, 0 — усі
  $PY fusion.py --face $E/face_test --voice $VS --face-probe lr12=$E/face_test_lr12 lr8=$E/face_test_lr8 \
      --splits splits_test.csv --scheme B --enrol-k $k --out results/fusion_resnet293_k$k
done
$PY voice_short.py embed --encoder ecapa --utterances utterances_test.csv --out $E/vshort_ecapa/win_test.npz
$PY voice_short.py embed --encoder ecapa --utterances utterances.csv --cohort 300 --out $E/vshort_ecapa/cohort.npz
$PY voice_short.py eval  --dir $E/vshort_ecapa --gallery $E/voice_test.npz --out results/vshort_ecapa
$PY yaw_lowres.py --face $E/face_test --splits splits_test.csv --enrol-k 1 --out results/yaw_lowres_test_k1
$PY signif.py --out results/signif
```

**Калібрування, атаки й правило рішення**

Копії голосів створюються HolosTTS. Для цього потрібні власні українські речення: `list8.tsv` (через табуляцію: ім'я, шлях, текст, IPA) для копій тестових осіб і `data/tts/metadata.csv` (через `|`: ім'я, шлях, текст) для навчання детектора синтезованого мовлення.

```bash
# калібрування оцінок: 20 тестових осіб x 4 фрагменти
$PY make_rehearsal.py --utterances utterances_test.csv --videos $V/vox1_videos/test --out $V/calib_vox --people 20 --clips 4
$PY own_eval.py --root $V/calib_vox --models $M --voice-enc resnet293-LM --out results/calib_resnet293-LM
$PY calib_llr.py --emb results/calib_resnet293-LM_emb.npz --out results/llr_calib_resnet293-LM.json
# детектор синтезованого мовлення
.venv_holos/bin/python cm_make_spoof.py --out data/cm
$PY cm_train.py --data data/cm --out results/cm_wavlm
$PY cm_model.py fit --cache results/cm_wavlm_feat.npz --list data/cm/list.csv --res results/cm_wavlm.json --out results/cm_model.npz
# копії голосу, атаки з викраденою модальністю, адаптивний порушник; правила рішення
.venv_holos/bin/python text_dep.py gen --out data/text_dep
$PY text_dep.py eval --data data/text_dep --encoders ecapa,$RN --out results/text_dep
$PY attack_eval.py emb && $PY attack_eval.py run --out results/attack
$PY attack_adapt.py run --out results/attack_adapt
$PY hybrid_eval.py --trials results/attack_trials.npz --out results/hybrid
$PY hybrid_lr8.py  --trials results/attack_trials.npz --out results/hybrid_lr8.json
```

Перевірка детектора на копіях інших систем синтезу використовує дані поза VoxCeleb (`data/tts/`, `data/synth_voices/`); якщо їх немає, ці тестові групи пропускаються.

**Швидкодія**

```bash
$PY bench_encoders.py --clip <відео з обличчям і мовленням> --models $M --device cuda --label gpu --out results/bench.csv
$PY bench_arc2face.py --models $M --label gpu --out results/arc2face_bench.csv
```

## 6. Прототип у реальному часі

Працює на тій самій машині з камерою й мікрофоном; GPU не обов'язковий (`--device cpu`). У `calib/` лежать калібрування для ECAPA-TDNN, отримані на VoxCeleb1, тож прототип можна запустити й без розділів 3–5: потрібні лише моделі `insightface` і `ecapa`.

```bash
C="--local --models $M --device cuda --calib calib/rehearsal_thr.json --llr-calib calib/llr_calib.json"
$PY live_client.py $C --enroll ІМ\'Я     # реєстрація: 8 с дивитися в камеру й говорити
$PY live_client.py $C                    # робота
```

Клавіші у вікні: `f` / `v` — вимкнути обличчя / голос, `1`–`3` — обличчя повне / 12 / 8 пікселів, `4`/`5` — голос 2 с / 1 с, `q` — вихід. `--script 15` запускає автоматичний сценарій з 8 етапів по 15 с (повні дані, без голосу, без обличчя, зменшене обличчя, короткий голос).

Обчислення можна винести на іншу машину: `live_server.py` на машині з GPU і `live_client.py --server http://<адреса>:8765` на машині з камерою.

## 7. Сторонній код і дані

- `voiceclone/ft/styletts2_ft.patch` — зміни до файлів `meldataset.py` і `train_finetune.py` репозиторію StyleTTS 2 (https://github.com/yl4579/StyleTTS2) для донавчання на українському мовленні; накладається командою `git apply` у копії репозиторію StyleTTS 2.
- `selection*.csv`, `splits*.csv` містять ідентифікатори осіб і відеозаписів з розмітки VoxCeleb (https://www.robots.ox.ac.uk/~vgg/data/voxceleb/); самі відео, звук і вектори ознак не поширюються.
- Моделі (ArcFace, ECAPA-TDNN, ResNet-293, Arc2Face, FLAME, Whisper, WavLM, StyleTTS 2, kNN-VC, HolosTTS) завантажуються з їхніх джерел і використовуються на умовах їхніх ліцензій.

## 8. Програми

### Дані

| Програма | Призначення |
|---|---|
| `vox_pick.py` | добір осіб VoxCeleb1, повторне завантаження відео, відновлення часу висловлювань за взаємною кореляцією звуку, виділення кадрів обличчя |
| `make_extra.py` | добір додаткових навчальних осіб для відображення «голос → обличчя» |
| `make_rest.py` | перелік решти висловлювань VoxCeleb1 для навчання відображення |
| `vox2_fetch.py` | завантаження частин VoxCeleb2 з дзеркал Hugging Face частинами (частина dev потребує HF_TOKEN) |
| `vox_data.py` | спільне завантаження векторів ознак з кількох тек або npz-файлів |
| `make_rehearsal.py` | вирізання фрагментів для калібрування з тестових відео VoxCeleb |

### Вектори ознак

| Програма | Призначення |
|---|---|
| `voice_embed.py` | вектори ознак голосу ECAPA-TDNN (192 виміри) |
| `voice_embed_ws.py` | вектори ознак голосу моделями WeSpeaker (ResNet-293) на тих самих коротких вікнах |
| `face_embed.py` | виявлення обличчя, вектор ознак ArcFace (512 вимірів), кути повороту голови |
| `face_degrade.py` | зменшення обличчя до 12 і 8 пікселів |

### Протокол оцінювання

| Програма | Призначення |
|---|---|
| `splits.py` | поділ на вибірки за відеозаписами |
| `metrics.py` | частка правильних ідентифікацій, рівень рівних помилок, вибір з двох |
| `signif.py` | значущість різниць: повторні вибірки за особами, знаковий критерій |

### Ідентифікація

| Програма | Призначення |
|---|---|
| `train_id.py` | ідентифікація за однією модальністю, донавчання класифікаційної частини (ArcFace, CosFace) |
| `fusion.py` | сценарії неповних даних, нормування й об'єднання оцінок |
| `voice_short.py` | короткий мовний сигнал, накопичення оцінок вікон по 1 с |
| `yaw_lowres.py` | вплив повороту голови за зменшеної роздільності |
| `text_dep.py` | вплив однакового тексту на схожість голосів |
| `voice_gender.py` | визначення статі за голосом (логістична регресія на векторах ознак) для обох мереж ознак голосу |

### Голос і тривимірна форма обличчя

| Програма | Призначення |
|---|---|
| `face_stage.py` | добір кадрів і ключові точки обличчя |
| `flame_ams.py` | підгонка моделі FLAME і антропометричні індекси |
| `voice_stage.py` | вектори ознак голосу для пошукового досліду (28 осіб) |
| `regress_stage.py` | регресія «голос → індекси» на 28 особах |
| `flame_vox.py` | голос → форма FLAME на 1 216 особах з контролем умов зйомки |
| `flame_viz.py` | наочний показ результатів |
| `flame_extra.py` | класичні ознаки голосу (лінійне передбачення, мел-кепстральні коефіцієнти) для досліду з тривимірною формою |

### Голос → обличчя

| Програма | Призначення |
|---|---|
| `voice2face.py` | навчання відображення вектора голосу в простір ArcFace, вплив обсягу навчання |
| `v2f_improve.py` | двогілкова модель, стать окремим доданком, вибір температури |
| `v2f_ext.py` | ансамбль моделей, короткі проби, власні записи |
| `arc2face_synth.py` | породження зображень обличчя Arc2Face |
| `synth_eval.py` | схожість породжених облич із зареєстрованим користувачем і сторонніми особами |
| `synth_agg.py` | зведення результатів породжених зображень за повторами |
| `synth_gender.py` | стать породжених облич |
| `galign.py` | узгодження статі перед породженням |
| `face_gender.py` | визначення статі обличчя окремою мережею |
| `combo_eval.py` | поєднання двовимірного й тривимірного шляхів і статі |
| `combo_person.py` | те саме на записі однієї особи |
| `gender_baseline.py` | базовий рівень «лише стать» |
| `svhf_baseline.py` | відтворення підходу SVHF (Nagrani et al.) на тих самих векторах ознак |

### Правило рішення й атаки

| Програма | Призначення |
|---|---|
| `calib_llr.py` | калібрування оцінок у логарифм відношення правдоподібності |
| `own_eval.py` | власні записи, відкрита ідентифікація |
| `call_eval.py` | перенесення між каналами запису |
| `call_single.py` | перенесення в межах одного дзвінка: реєстрація за першою половиною, проби з другої |
| `call_speakers.py` | хто й коли говорить у груповому дзвінку (кластеризація мовців) |
| `attack_eval.py` | атаки з викраденою модальністю |
| `attack_adapt.py` | цілеспрямований порушник («двійник»), який обирає зареєстрованого користувача з найсхожішим обличчям |
| `hybrid_eval.py` | правила рішення, вибір межі c |
| `hybrid_lr8.py` | перебір межі c і мінімальної оцінки обличчя на погіршених даних (обличчя 8 пікселів + 1 с) |

### Перевірка живості й виявлення синтезу

| Програма | Призначення |
|---|---|
| `cm_make_spoof.py` | синтезоване мовлення (HolosTTS) для навчання детектора |
| `cm_train.py` | навчання детектора синтезованого мовлення (ознаки WavLM) |
| `cm_model.py` | детектор синтезованого мовлення в прототипі |
| `cm_eval.py` | перевірка детектора на копіях інших систем синтезу (AASIST для порівняння) |
| `asr_challenge.py` | перевірка живості випадковими цифрами (Whisper) |
| `face_turn.py` | перевірка живості поворотами голови |
| `voiceclone/digit_challenge.py` | перевірка випадковими цифрами проти копій голосу офлайн: цифри, детектор, поріг голосу |
| `voiceclone/live_digits_score.py` | оцінювання перевірки цифрами в записаних живих сеансах |

### Клонування голосу

| Програма | Призначення |
|---|---|
| `clone_eval.py` | оцінювання копій голосу відносно реєстрації |
| `clone_attack.py` | копія голосу з усіх зразкових записів разом |
| `voiceclone/prep_audio.py` | підготовка записів для клонування |
| `voiceclone/clone2_refs.py` | набори зразків зростаючого обсягу (10 с … 45 хв) |
| `voiceclone/clone2_holos.py` | клонування HolosTTS |
| `voiceclone/clone2_st2.py` | клонування StyleTTS 2 |
| `voiceclone/clone2_knnvc.py` | перетворення голосу kNN-VC |
| `voiceclone/speech_rate.py` | темп мовлення (складів за секунду) |
| `voiceclone/audio_quality.py` | спектральні показники синтезованого й справжнього мовлення |
| `voiceclone/ft/ft_prep_text.py` | підготовка текстів для донавчання StyleTTS 2 |
| `voiceclone/ft/ft_setup.py` | підготовка донавчання з української багатоголосої моделі StyleTTS 2 |
| `voiceclone/ft/ft_monotonic_align.py` | монотонне вирівнювання StyleTTS 2 на чистому Python (без збирання Cython) |
| `voiceclone/ft/styletts2_ft.patch` | виправлення StyleTTS 2 (`meldataset.py`, `train_finetune.py`) для донавчання на українському мовленні |
| `voiceclone/ft/config_ft.yml` | налаштування донавчання |
| `voiceclone/shim/librosa/__init__.py` | порожня заглушка для невикористаного імпорту librosa |

### Прототип реального часу

| Програма | Призначення |
|---|---|
| `bimodal.py` | спільне ядро: ознаки, оцінки, правила рішення |
| `live_server.py` | сервер обчислень |
| `live_client.py` | клієнт із камерою й мікрофоном |
| `live_record.py` | запис і програвання сеансів |
| `live_summary.py` | зведення журналів живих сеансів (медіана й 95-й процентиль часу) |
| `live_attack_summary.py` | підсумок атак у живому сеансі |

### Швидкодія

| Програма | Призначення |
|---|---|
| `bench_encoders.py` | час оброблення кадру: виявлення обличчя, мережі ознак обличчя й голосу |
| `bench_voice_enc.py` | затримка мереж ознак голосу на фрагментах 1/2/4 с |
| `bench_arc2face.py` | час породження зображення Arc2Face |
