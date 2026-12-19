import argparse, csv, random, re, unicodedata
from ukrainian_word_stress import Stressifier, StressSymbol, OnAmbiguity
from ipa_uk import ipa

ACUTE = "́"
def normalize(s):
    s = s.replace("–", "—").replace("“", "«").replace("”", "»").replace("„", "«")
    s = s.replace("’", "'").replace("ʼ", "'").replace("`", "'")
    s = re.sub(r"[*~_#<>\[\]{}|]", "", s)
    s = re.sub(r"(^|\s)[-—]+(\s|$)", r"\1— ", s)
    return re.sub(r"\s+", " ", s).strip()
def one_stress(s):
    def fix(m):
        w = m.group(0); k = w.find(ACUTE)
        return w if k < 0 else w[:k + 1] + w[k + 1:].replace(ACUTE, "")
    return re.sub(r"[^\s—,.!?…:;«»()\"]+", fix, s)

ap = argparse.ArgumentParser()
ap.add_argument("--prep", required=True); ap.add_argument("--sentences", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--n-ood", type=int, default=2000)
a = ap.parse_args()
st = Stressifier(on_ambiguity=OnAmbiguity.First)   # this version always uses the combining acute
conv = lambda t: unicodedata.normalize("NFC", ipa(one_stress(st(normalize(t))))).replace("|", " ")
rows = list(csv.DictReader(open(f"{a.prep}/manifest.tsv", encoding="utf-8"), delimiter="\t"))
lines = [f"{r['path']}|{conv(r['text'])}|0" for r in rows if r["text"]]
random.Random(0).shuffle(lines)
open(f"{a.out}/val_list.txt", "w", encoding="utf-8").write("\n".join(lines[:20]) + "\n")
open(f"{a.out}/train_list.txt", "w", encoding="utf-8").write("\n".join(lines[20:]) + "\n")
used = {r["text"] for r in rows}
sents = [s.strip() for s in open(a.sentences, encoding="utf-8") if s.strip() and s.strip() not in used
         and not re.search(r"[ыэъёЫЭЪЁ]", s)]
random.Random(1).shuffle(sents)
open(f"{a.out}/OOD_texts.txt", "w", encoding="utf-8").write("\n".join(conv(s) for s in sents[:a.n_ood]) + "\n")
print("train", len(lines) - 20, "val", 20, "ood", min(a.n_ood, len(sents))); print(lines[0])
