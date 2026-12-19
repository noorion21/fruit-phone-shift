"""Privacy clean-up before anything is committed: apply the EXIF rotation, then re-save the pixels only
(removes GPS, time, device). Usage: python scripts/clean_photos.py raw_photos/orange data/phone_test/orange
"""
import glob, os, sys
from PIL import Image, ImageOps

src, dst = sys.argv[1], sys.argv[2]; os.makedirs(dst, exist_ok=True)
label = os.path.basename(os.path.normpath(dst))
for p in sorted(glob.glob(os.path.join(src, "*"))):
    if not p.lower().endswith((".jpg", ".jpeg", ".png", ".heic")):
        continue
    if p.lower().endswith(".heic"):
        import pillow_heif; pillow_heif.register_heif_opener()   # pip install pillow-heif
    im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    clean = Image.frombytes("RGB", im.size, im.tobytes())        # pixels only, no metadata
    out = os.path.join(dst, f"{label}_{os.path.splitext(os.path.basename(p))[0].replace('IMG_', '')}.jpg")
    clean.save(out, quality=95); assert len(Image.open(out).getexif()) == 0
    print(p, "->", out)
