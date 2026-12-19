import glob, os, sys, yaml, torch
W = "ft"; R = "st2train"
snap = glob.glob(os.path.expanduser("~") + "/.cache/huggingface/hub/models--patriotyk--styletts2_ukrainian_multispeaker_istftnet/snapshots/*")[0]
hf = yaml.safe_load(open(f"{snap}/config.yml", encoding="utf-8"))
w = torch.load(f"{snap}/pytorch_model.bin", map_location="cpu", weights_only=True); w = w.get("net", w)
os.makedirs(f"{W}/ckpt/ASR", exist_ok=True); os.makedirs(f"{W}/ckpt/PLBERT", exist_ok=True)
torch.save({"net": w}, f"{W}/ckpt/base.pth")
asr = yaml.safe_load(open(f"{R}/Utils/ASR/config.yml")); asr["model_params"].update(hf["asr_params"])
yaml.safe_dump(asr, open(f"{W}/ckpt/ASR/config.yml", "w"))
strip = lambda sd: {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
torch.save({"model": strip(w["text_aligner"])}, f"{W}/ckpt/ASR/epoch_00001.pth")
pb = yaml.safe_load(open(f"{R}/Utils/PLBERT/config.yml")); pb["model_params"].update(hf["plbert_params"])
yaml.safe_dump(pb, open(f"{W}/ckpt/PLBERT/config.yml", "w"))
bert = strip(w["bert"]); net = {"module.encoder." + k: v for k, v in bert.items()}
net.setdefault("module.encoder.embeddings.position_ids", torch.arange(512)[None])
torch.save({"net": net}, f"{W}/ckpt/PLBERT/step_1.t7")

c = yaml.safe_load(open(f"{R}/Configs/config_ft.yml", encoding="utf-8"))
mp = hf["model_params"]; mp["dropout"] = 0.2; mp["slm"] = c["model_params"]["slm"]
mp["diffusion"]["dist"]["estimate_sigma_data"] = False
c["model_params"] = mp
c.update(log_dir=f"{W}/out", epochs=int(os.environ.get("EPOCHS", 40)), batch_size=int(os.environ.get("BS", 4)),
         max_len=int(os.environ.get("MAXLEN", 300)), save_freq=5,
         pretrained_model=f"{W}/ckpt/base.pth", second_stage_load_pretrained=True, load_only_params=True,
         F0_path=f"{R}/Utils/JDC/bst.t7", ASR_config=f"{W}/ckpt/ASR/config.yml",
         ASR_path=f"{W}/ckpt/ASR/epoch_00001.pth", PLBERT_dir=f"{W}/ckpt/PLBERT/")
c["data_params"].update(train_data=f"{W}/data/train_list.txt", val_data=f"{W}/data/val_list.txt",
                        root_path="data/target_speaker/prep_24k", OOD_data=f"{W}/data/OOD_texts.txt")
c["loss_params"].update(diff_epoch=int(os.environ.get("DIFF", 10)), joint_epoch=int(os.environ.get("JOINT", 20)))
yaml.safe_dump(c, open(f"{W}/config_ft.yml", "w", encoding="utf-8"), allow_unicode=True)
print("vocab", len(mp["vocab"]), "n_token", mp["n_token"], "keys", list(w))
