# Experimental testbed: user identification from incomplete bimodal biometric data

**English** | [Українська](README.uk.md)

User identification from face and voice when the data are incomplete. The modalities are face and voice; incompleteness means a missing modality, a downscaled face image (12 and 8 pixels) and short speech (2 s and 1 s).

Below is how to reproduce the experiments on the public VoxCeleb1 dataset on a single machine. The testbed is a set of independent programs that exchange files: expensive steps (videos, frames, embeddings) run once, and experiments are repeated on the ready embeddings. All programs are listed by purpose in Section 8.

Some experiments use recordings of people who took part in the study. These recordings are not in the repository; the corresponding programs (`own_eval.py`, `call_*.py`, `combo_person.py`, `voiceclone/`) can be applied to your own recordings. Put the recordings in one folder per person, `data/own/<name>/`; their embeddings: `.venv/bin/python own_eval.py --root data/own --models data/VoxCeleb/models --voice-enc resnet293-LM --out results/own_resnet293-LM`.

## 1. Machine and environment

- Ubuntu 24.04 (or WSL2), Python 3.12, `ffmpeg`, `git`.
- NVIDIA GPU with CUDA 12.6 (tested on 12 GB). Without a GPU the prototype and the experiments on ready embeddings work; embeddings and image generation on a CPU take much longer.
- A few hundred gigabytes of disk space (videos, frames, embeddings, models).

All commands are run from the repository root. Environments are separate because some packages conflict:

```bash
python3.12 -m venv .venv       && .venv/bin/pip install -r requirements/main.txt        # main: all steps except the marked ones
python3.12 -m venv .venv_mp    && .venv_mp/bin/pip install -r requirements/mediapipe.txt  # face landmarks
python3.12 -m venv .venv_holos && .venv_holos/bin/pip install -r requirements/holos.txt   # HolosTTS speech synthesis
git clone https://github.com/foivospar/Arc2Face third_party/Arc2Face                      # image generation
```

Other files in `requirements/`: `client.txt` — a separate machine running only the prototype client; `styletts2_target.txt` and `text_target.txt` — libraries for `voiceclone/` (installed with `pip install --target` and added via `PYTHONPATH`).

Installation check on synthetic data (no models or VoxCeleb needed):

```bash
for f in splits metrics fusion bimodal train_id voice_embed voice2face svhf_baseline synth_eval face_degrade face_embed vox_pick asr_challenge; do
  .venv/bin/python $f.py --selftest; done
```

In the commands below: `PY=.venv/bin/python; V=data/VoxCeleb; E=$V/emb; M=$V/models`.

## 2. Models

| Directory in `$M` | Model | How to obtain |
|---|---|---|
| `insightface/models/antelopev2` | SCRFD + ArcFace | downloaded by insightface on the first run of `face_embed.py` |
| `ecapa` | ECAPA-TDNN | downloaded by `voice_embed.py` (`speechbrain/spkrec-ecapa-voxceleb`) |
| `wespeaker/resnet293-LM` | ResNet-293 (ONNX) | the `.onnx` file of ResNet-293-LM from https://huggingface.co/Wespeaker |
| `arc2face`, `sd15`, `insightface/.../arcface.onnx` | Arc2Face, parts of Stable Diffusion 1.5 | `$PY arc2face_synth.py --download --models $M` |

Whisper-small and WavLM-base-plus are downloaded automatically from Hugging Face.

The voice and 3D face shape experiment needs FLAME 2020 and the MediaPipe landmark embedding — available only after registration at https://flame.is.tue.mpg.de (non-commercial licence) — and the MediaPipe landmark model:

```
data/flame/flame_data/FLAME2020/generic_model.pkl
data/flame/flame_data/embedding/mediapipe_landmark_embedding.npz
data/flame/face_landmarker.task   # https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

## 3. VoxCeleb1 data

VoxCeleb1 is provided on request (https://www.robots.ox.ac.uk/~vgg/data/voxceleb/). Audio and annotations are needed:

```
data/VoxCeleb/vox1_dev_wav/wav/<id>/<youtube_id>/<utt>.wav
data/VoxCeleb/vox1_test_wav/wav/...
data/VoxCeleb/vox1_dev_txt.zip, vox1_test_txt.zip
data/VoxCeleb/vox1_meta.csv
```

The identities used are fixed in `selection*.csv` (50 identities for identification, 40 test identities, three extra training parts — 1,194 training identities in total); the splits are in `splits.csv` and `splits_test.csv`. VoxCeleb1 contains audio only, so the videos are downloaded again from YouTube, and `vox_pick.py` recovers the time of each utterance by audio cross-correlation and cuts face frames from that interval. Some videos become unavailable over time, so you may end up with slightly fewer identities than listed.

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

## 4. Embeddings

```bash
# face: ArcFace and head yaw for every frame; copies downscaled to 12 and 8 pixels
for s in dev test extra extra2 extra3; do
  $PY face_embed.py --frames $V/vox1_frames/$s --out $E/face_$s --root $M/insightface --device cuda --max-per-utt 3
done
for s in dev test; do $PY face_degrade.py --emb $E/face_$s --frames $V/vox1_frames/$s --root $M/insightface --px 12 8 --device cuda; done

# voice, ECAPA-TDNN: full utterances and middle 2 s and 1 s segments
$PY voice_embed.py --utterances utterances.csv      --out $E/voice_dev.npz  --cache $M/ecapa --device cuda
$PY voice_embed.py --utterances utterances_test.csv --out $E/voice_test.npz --cache $M/ecapa --device cuda
for s in extra extra2 extra3; do $PY voice_embed.py --utterances utterances_$s.csv --out $E/voice_$s.npz --cache $M/ecapa --device cuda; done
for k in 2 1; do for s in dev test; do
  u=$([ $s = dev ] && echo utterances.csv || echo utterances_test.csv)
  $PY voice_embed.py --utterances $u --out $E/voice_${s}_${k}s.npz --cache $M/ecapa --device cuda --crop-sec $k
done; done

# voice, ResNet-293 (the main voice feature network)
W=$E/ws_resnet293-LM; RN=$M/wespeaker/resnet293-LM
for c in 0 2 1; do suf=$([ $c = 0 ] && echo "" || echo "_${c}s")
  $PY voice_embed_ws.py --model $RN --utterances utterances_test.csv --out $W/voice_test$suf.npz --crop-sec $c; done
$PY voice_embed_ws.py --model $RN --utterances utterances.csv --out $W/voice_dev.npz --fast
for s in extra extra2 extra3; do $PY voice_embed_ws.py --model $RN --utterances utterances_$s.csv --out $W/voice_$s.npz --fast; done
```

The steps of this and the previous section resume after interruption: finished work is skipped.

## 5. Experiments

Results are written to `results/`.

**Voice and 3D face shape (1,216 identities)**

```bash
.venv_mp/bin/python flame_vox.py lmk --workers 8    # MediaPipe landmarks
$PY flame_vox.py fit --workers 8                    # FLAME fitting
$PY flame_vox.py eval                               # regression, permutation tests, control of capture conditions -> results/flame_vox.json
.venv_mp/bin/python flame_viz.py frames && $PY flame_viz.py video   # visualisation
```

**Voice → face mapping**

```bash
D="--voice $E/voice_dev.npz,$E/voice_extra.npz,$E/voice_extra2.npz,$E/voice_extra3.npz --face $E/face_dev,$E/face_extra,$E/face_extra2,$E/face_extra3 --voice-test $E/voice_test.npz --face-test $E/face_test"
$PY voice2face.py --mode open $D --save-all-preds --out results/v2f7/n1194     # one-way model; training size = fewer parts in --voice/--face
$PY gender_baseline.py $D --out results/gender_baseline                          # gender-only baseline
$PY svhf_baseline.py   $D --out results/svhf                                     # reproduction of the SVHF approach
$PY v2f_improve.py --mode std --model two --tau 0.2 --fusion --out results/v2f_imp/two_tau02   # two-tower model, 7 splits
$PY v2f_improve.py --mode cv  --model two --tau 0.2 --seeds 0 --out results/v2f_imp/two_tau02  # cross-validation on 1,234 identities
for m in std cv; do for e in r293 ecapa; do $PY v2f_ext.py train --mode $m --enc $e; done; done
$PY v2f_ext.py report                                                            # ensembles of 7 and 14 models, 2 s and 1 s segments
$PY combo_eval.py                                                                # 2D + 3D route + gender (after the 3D shape experiment)
# face images from voice (GPU)
for s in 0 1 2 3 4 5 6; do
  $PY synth_eval.py --pred results/v2f7/n1194_pred_s$s.npz --face $E/face_test --frames $V/vox1_frames/test \
      --meta $V/vox1_meta.csv --models $M --out $V/synth/seeds7/n1194/s$s --num 2 --seed $s --voice-only
done
$PY synth_agg.py --root $V/synth/seeds7 --out results/synth7_summary
$PY galign.py                                                                    # gender alignment before generation
$PY face_gender.py --out results/face_gender_ga.json
```

**Identification from complete and incomplete data**

```bash
for h in arcface cosface; do
  $PY train_id.py --modality face  --face $E/face_test       --splits splits_test.csv --scheme B --head $h --out results/idtest_face_B_$h
  $PY train_id.py --modality voice --voice $E/voice_test.npz --splits splits_test.csv --scheme B --head $h --out results/idtest_voice_B_$h
done
$PY train_id.py --modality face --face $E/face_dev --splits splits.csv --scheme B --no-early-stop --epochs 200 --out results/curves_face
VS="full=$W/voice_test.npz 2s=$W/voice_test_2s.npz 1s=$W/voice_test_1s.npz"
for k in 1 3 0; do                                   # 1 or 3 enrolment samples, 0 = all
  $PY fusion.py --face $E/face_test --voice $VS --face-probe lr12=$E/face_test_lr12 lr8=$E/face_test_lr8 \
      --splits splits_test.csv --scheme B --enrol-k $k --out results/fusion_resnet293_k$k
done
$PY voice_short.py embed --encoder ecapa --utterances utterances_test.csv --out $E/vshort_ecapa/win_test.npz
$PY voice_short.py embed --encoder ecapa --utterances utterances.csv --cohort 300 --out $E/vshort_ecapa/cohort.npz
$PY voice_short.py eval  --dir $E/vshort_ecapa --gallery $E/voice_test.npz --out results/vshort_ecapa
$PY yaw_lowres.py --face $E/face_test --splits splits_test.csv --enrol-k 1 --out results/yaw_lowres_test_k1
$PY signif.py --out results/signif
```

**Calibration, attacks and the decision rule**

Voice copies are created with HolosTTS. This needs your own Ukrainian sentences: `list8.tsv` (tab-separated: name, path, text, IPA) for copies of test identities and `data/tts/metadata.csv` (`|`-separated: name, path, text) for training the synthetic speech detector.

```bash
# score calibration: 20 test identities x 4 clips
$PY make_rehearsal.py --utterances utterances_test.csv --videos $V/vox1_videos/test --out $V/calib_vox --people 20 --clips 4
$PY own_eval.py --root $V/calib_vox --models $M --voice-enc resnet293-LM --out results/calib_resnet293-LM
$PY calib_llr.py --emb results/calib_resnet293-LM_emb.npz --out results/llr_calib_resnet293-LM.json
# synthetic speech detector
.venv_holos/bin/python cm_make_spoof.py --out data/cm
$PY cm_train.py --data data/cm --out results/cm_wavlm
$PY cm_model.py fit --cache results/cm_wavlm_feat.npz --list data/cm/list.csv --res results/cm_wavlm.json --out results/cm_model.npz
# voice copies, stolen-modality attacks, adaptive impostor; decision rules
.venv_holos/bin/python text_dep.py gen --out data/text_dep
$PY text_dep.py eval --data data/text_dep --encoders ecapa,$RN --out results/text_dep
$PY attack_eval.py emb && $PY attack_eval.py run --out results/attack
$PY attack_adapt.py run --out results/attack_adapt
$PY hybrid_eval.py --trials results/attack_trials.npz --out results/hybrid
$PY hybrid_lr8.py  --trials results/attack_trials.npz --out results/hybrid_lr8.json
```

Testing the detector on copies from other synthesis systems uses data outside VoxCeleb (`data/tts/`, `data/synth_voices/`); if it is missing, these test groups are skipped.

**Speed**

```bash
$PY bench_encoders.py --clip <video with a face and speech> --models $M --device cuda --label gpu --out results/bench.csv
$PY bench_arc2face.py --models $M --label gpu --out results/arc2face_bench.csv
```

## 6. Real-time prototype

Runs on the same machine with a camera and a microphone; a GPU is optional (`--device cpu`). `calib/` holds calibrations for ECAPA-TDNN obtained on VoxCeleb1, so the prototype can be run without Sections 3–5: only the `insightface` and `ecapa` models are needed.

```bash
C="--local --models $M --device cuda --calib calib/rehearsal_thr.json --llr-calib calib/llr_calib.json"
$PY live_client.py $C --enroll NAME     # enrolment: look at the camera and speak for 8 s
$PY live_client.py $C                    # operation
```

Keys in the window: `f` / `v` — turn the face / voice off, `1`–`3` — full / 12 / 8-pixel face, `4`/`5` — 2 s / 1 s voice, `q` — quit. `--script 15` runs an automatic scenario of 8 stages of 15 s each (complete data, no voice, no face, downscaled face, short voice).

Computation can be moved to another machine: `live_server.py` on the GPU machine and `live_client.py --server http://<address>:8765` on the machine with the camera.

## 7. Third-party code and data

- `voiceclone/ft/styletts2_ft.patch` — changes to `meldataset.py` and `train_finetune.py` of the StyleTTS 2 repository (https://github.com/yl4579/StyleTTS2) for fine-tuning on Ukrainian speech; apply it with `git apply` inside a StyleTTS 2 checkout.
- `selection*.csv`, `splits*.csv` contain identity and video IDs from the VoxCeleb annotations (https://www.robots.ox.ac.uk/~vgg/data/voxceleb/); the videos, audio and embeddings themselves are not distributed.
- Models (ArcFace, ECAPA-TDNN, ResNet-293, Arc2Face, FLAME, Whisper, WavLM, StyleTTS 2, kNN-VC, HolosTTS) are downloaded from their sources and used under their licences.

## 8. Programs

### Data

| Program | Purpose |
|---|---|
| `vox_pick.py` | selection of VoxCeleb1 identities, re-download of videos, recovery of utterance times by audio cross-correlation, extraction of face frames |
| `make_extra.py` | selection of extra training identities for the voice → face mapping |
| `make_rest.py` | list of the remaining VoxCeleb1 utterances for training the mapping |
| `vox2_fetch.py` | download of VoxCeleb2 parts from Hugging Face mirrors by range requests (the dev part needs HF_TOKEN) |
| `vox_data.py` | shared loading of embeddings from several directories or npz files |
| `make_rehearsal.py` | calibration clips cut from VoxCeleb test videos |

### Embeddings

| Program | Purpose |
|---|---|
| `voice_embed.py` | ECAPA-TDNN voice embeddings (192-d) |
| `voice_embed_ws.py` | WeSpeaker voice embeddings (ResNet-293) on the same short windows |
| `face_embed.py` | face detection, ArcFace embedding (512-d), head pose angles |
| `face_degrade.py` | face downscaled to 12 and 8 pixels |

### Evaluation protocol

| Program | Purpose |
|---|---|
| `splits.py` | train/test splits by video |
| `metrics.py` | identification rate, equal error rate, two-alternative choice |
| `signif.py` | significance of differences: bootstrap over identities, sign test |

### Identification

| Program | Purpose |
|---|---|
| `train_id.py` | single-modality identification, fine-tuning of the classification head (ArcFace, CosFace) |
| `fusion.py` | incomplete-data scenarios, score normalisation and fusion |
| `voice_short.py` | short speech: accumulation of 1 s window scores |
| `yaw_lowres.py` | effect of head yaw at low resolution |
| `text_dep.py` | effect of identical text on voice similarity |
| `voice_gender.py` | gender from voice (logistic regression on embeddings) for both voice networks |

### Voice and 3D face shape

| Program | Purpose |
|---|---|
| `face_stage.py` | frame selection and face landmarks |
| `flame_ams.py` | FLAME fitting and anthropometric indices |
| `voice_stage.py` | voice embeddings for the pilot study (28 people) |
| `regress_stage.py` | voice → indices regression on 28 people |
| `flame_vox.py` | voice → FLAME shape on 1,216 identities with control of capture conditions |
| `flame_viz.py` | visualisation of the results |
| `flame_extra.py` | classical voice features (linear prediction, MFCC) for the 3D shape experiment |

### Voice → face

| Program | Purpose |
|---|---|
| `voice2face.py` | training of the mapping of the voice embedding into the ArcFace space; effect of training size |
| `v2f_improve.py` | two-tower model, gender as a separate score term, temperature choice |
| `v2f_ext.py` | model ensembles, short probes, own recordings |
| `arc2face_synth.py` | face image generation with Arc2Face |
| `synth_eval.py` | similarity of generated faces to the enrolled user and to other people |
| `synth_agg.py` | aggregation of generated-image results over repetitions |
| `synth_gender.py` | gender of generated faces |
| `galign.py` | gender alignment before generation |
| `face_gender.py` | face gender by a separate network |
| `combo_eval.py` | 2D and 3D routes combined with gender |
| `combo_person.py` | the same on the recording of one person |
| `gender_baseline.py` | gender-only baseline |
| `svhf_baseline.py` | reproduction of the SVHF approach (Nagrani et al.) on the same embeddings |

### Decision rule and attacks

| Program | Purpose |
|---|---|
| `calib_llr.py` | calibration of scores into log-likelihood ratios |
| `own_eval.py` | own recordings, open-set identification |
| `call_eval.py` | transfer between recording channels |
| `call_single.py` | channel transfer within one call: enrolment on the first half, probes from the second |
| `call_speakers.py` | who speaks when in a group call (speaker clustering) |
| `attack_eval.py` | stolen-modality attacks |
| `attack_adapt.py` | targeted impostor ("doppelganger") who picks the enrolled user with the most similar face |
| `hybrid_eval.py` | decision rules, choice of the cap c |
| `hybrid_lr8.py` | sweep of the cap c and minimum face score on degraded data (8 px face + 1 s speech) |

### Liveness and synthetic speech detection

| Program | Purpose |
|---|---|
| `cm_make_spoof.py` | synthetic speech (HolosTTS) for training the detector |
| `cm_train.py` | training of the synthetic speech detector (WavLM features) |
| `cm_model.py` | the synthetic speech detector used in the prototype |
| `cm_eval.py` | detector tests on copies from other synthesis systems (AASIST for comparison) |
| `asr_challenge.py` | random-digit liveness check (Whisper) |
| `face_turn.py` | head-turn liveness check |
| `voiceclone/digit_challenge.py` | random-digit challenge against voice copies, offline: digits, detector, voice threshold |
| `voiceclone/live_digits_score.py` | scoring of the digit challenge in recorded live sessions |

### Voice cloning

| Program | Purpose |
|---|---|
| `clone_eval.py` | scoring of voice copies against the enrolment |
| `clone_attack.py` | voice copy from all reference recordings joined |
| `voiceclone/prep_audio.py` | preparation of recordings for cloning |
| `voiceclone/clone2_refs.py` | reference sets of growing size (10 s … 45 min) |
| `voiceclone/clone2_holos.py` | cloning with HolosTTS |
| `voiceclone/clone2_st2.py` | cloning with StyleTTS 2 |
| `voiceclone/clone2_knnvc.py` | kNN-VC voice conversion |
| `voiceclone/speech_rate.py` | speech rate (syllables per second) |
| `voiceclone/audio_quality.py` | spectral measures of synthetic vs real speech |
| `voiceclone/ft/ft_prep_text.py` | texts for StyleTTS 2 fine-tuning |
| `voiceclone/ft/ft_setup.py` | fine-tuning setup from the Ukrainian multi-speaker StyleTTS 2 checkpoint |
| `voiceclone/ft/ft_monotonic_align.py` | pure-Python monotonic alignment for StyleTTS 2 (no Cython build) |
| `voiceclone/ft/styletts2_ft.patch` | patch to StyleTTS 2 (`meldataset.py`, `train_finetune.py`) for fine-tuning on Ukrainian speech |
| `voiceclone/ft/config_ft.yml` | fine-tuning configuration |
| `voiceclone/shim/librosa/__init__.py` | empty stub for an unused librosa import |

### Real-time prototype

| Program | Purpose |
|---|---|
| `bimodal.py` | shared core: features, scores, decision rules |
| `live_server.py` | computation server |
| `live_client.py` | client with camera and microphone |
| `live_record.py` | recording and replay of sessions |
| `live_summary.py` | summary of live-session logs (median and 95th-percentile times) |
| `live_attack_summary.py` | summary of attacks in a live session |

### Speed

| Program | Purpose |
|---|---|
| `bench_encoders.py` | per-frame time of face detection and face/voice feature networks |
| `bench_voice_enc.py` | latency of voice feature networks on 1/2/4 s segments |
| `bench_arc2face.py` | Arc2Face image generation time |
