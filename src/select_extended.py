import glob, torch
for f in sorted(glob.glob("./src/checkpoints/best_*.ckpt")):
    ck = torch.load(f, map_location="cpu", weights_only=False)
    cb = ck.get("callbacks", {})
    mc = next((v for k, v in cb.items() if "ModelCheckpoint" in str(k)), {})
    print(f, "score=", mc.get("best_model_score"), "epoch=", ck.get("epoch"))
    # also confirm what it monitored:
    print("   monitor key:", next((str(k) for k in cb if "ModelCheckpoint" in str(k)), None))