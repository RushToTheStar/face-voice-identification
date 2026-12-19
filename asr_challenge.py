#!/usr/bin/env python3
import argparse, re
import numpy as np

WORDS = {"нуль": 0, "ноль": 0, "один": 1, "одна": 1, "одне": 1, "раз": 1, "два": 2, "дві": 2, "три": 3, "чотири": 4, "чотирі": 4,
         "пять": 5, "шість": 6, "сім": 7, "вісім": 8, "вісем": 8, "девять": 9,
         "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9}
NAMES = ["нуль", "один", "два", "три", "чотири", "п'ять", "шість", "сім", "вісім", "дев'ять"]


def digits(text):
    t = re.sub(r"[’'`ʼ\"]", "", text.lower())
    out = []
    for tok in re.findall(r"\d|[^\W\d_]+", t):
        if tok.isdigit():
            out.append(int(tok))
        elif tok in WORDS:
            out.append(WORDS[tok])
    return out


def passed(prompt, text, allow_miss=0):
    """the prompt digits appear in the recognised text in order (other words / digits in between are allowed);
    allow_miss = how many prompt digits may be missing."""
    got = digits(text); best = 0
    # longest common subsequence of prompt and got
    L = [[0] * (len(got) + 1) for _ in range(len(prompt) + 1)]
    for i, p in enumerate(prompt):
        for j, g in enumerate(got):
            L[i + 1][j + 1] = L[i][j] + 1 if p == g else max(L[i][j + 1], L[i + 1][j])
    best = L[-1][-1]
    return best >= len(prompt) - allow_miss


def new_prompt(rng, n=4):
    return [int(x) for x in rng.integers(1, 10, n)]


class ASR:
    def __init__(self, model="openai/whisper-small", device="cuda", cache="data/VoxCeleb/models/hf"):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.torch, self.device = torch, device
        self.proc = WhisperProcessor.from_pretrained(model, cache_dir=cache)
        self.m = WhisperForConditionalGeneration.from_pretrained(model, cache_dir=cache).to(device).eval()
        if device == "cuda":
            self.m = self.m.half()

    def text(self, wav, lang="uk"):
        x = self.proc(np.asarray(wav, np.float32), sampling_rate=16000, return_tensors="pt").input_features.to(self.device)
        if self.device == "cuda":
            x = x.half()
        with self.torch.no_grad():
            ids = self.m.generate(x, language=lang, task="transcribe", max_new_tokens=40)
        return self.proc.batch_decode(ids, skip_special_tokens=True)[0].strip()


def selftest():
    assert digits("Три, сім, два, дев'ять.") == [3, 7, 2, 9]
    assert digits("3729") == [3, 7, 2, 9] and digits("3 7 2 9") == [3, 7, 2, 9]
    assert digits("п’ять шість ОДИН вісім") == [5, 6, 1, 8]
    assert passed([3, 7, 2, 9], "ну, три сім два дев'ять") and not passed([3, 7, 2, 9], "три два сім дев'ять")
    assert not passed([3, 7, 2, 9], "добрий день, мене звати") and passed([3, 7, 2, 9], "три сім дев'ять", allow_miss=1)
    p = new_prompt(np.random.default_rng(0)); assert len(p) == 4 and all(1 <= d <= 9 for d in p)
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true"); ap.add_argument("--wav", nargs="*"); ap.add_argument("--lang", default="uk")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        import time, bimodal as B
        asr = ASR()
        for w in a.wav:
            x = B.read_audio(w); t = time.time(); s = asr.text(x[-16000 * 6:], a.lang)
            print(f"{w}: '{s}' -> {digits(s)} ({1000 * (time.time() - t):.0f} ms)")
