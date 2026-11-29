# dataset_tools/prepare_fmld.py
import os, glob, csv, json, random, argparse, collections
import xml.etree.ElementTree as ET
from PIL import Image

KELAS = ["incorrectly_masked_face", "masked_face", "unmasked_face"]  # urutan alfabet, sama dengan tf.keras
IMG = 160
MARGIN = 0.10
VAL_FRAC = 0.20
SEED = 42

def baca_daftar(path_txt):
    with open(path_txt) as f:
        return [l.strip() for l in f if l.strip()]

def crop_wajah(img, xmin, ymin, xmax, ymax):
    w, h = xmax - xmin, ymax - ymin
    side = max(w, h) * (1 + MARGIN)
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    box = (int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))
    return img.crop(box).resize((IMG, IMG), Image.BILINEAR)

def main(a):
    # 1. Kumpulkan daftar gambar per split
    daftar = {"train": [], "test": []}
    for rel in baca_daftar(os.path.join(a.list_dir, "MAFA_training.txt")):
        daftar["train"].append((rel, a.mafa_dir))
    for rel in baca_daftar(os.path.join(a.list_dir, "Wider_training.txt")):
        daftar["train"].append((rel, a.wider_dir))
    for rel in baca_daftar(os.path.join(a.list_dir, "MAFA_testing.txt")):
        daftar["test"].append((rel, a.mafa_dir))
    for rel in baca_daftar(os.path.join(a.list_dir, "Wider_testing.txt")):
        daftar["test"].append((rel, a.wider_dir))

    # 2. Bagi train menjadi train dan val berdasarkan gambar sumber (bukan crop)
    stems_train = sorted({os.path.splitext(os.path.basename(r))[0] for r, _ in daftar["train"]})
    random.Random(SEED).shuffle(stems_train)
    n_val = int(len(stems_train) * VAL_FRAC)
    val_stems = set(stems_train[:n_val])

    # 3. Proses setiap gambar
    manifest, stat = [], collections.Counter()
    for split_asli, items in daftar.items():
        for rel, base in items:
            stem = os.path.splitext(os.path.basename(rel))[0]
            split = "val" if (split_asli == "train" and stem in val_stems) else split_asli
            xml_path = os.path.join(a.ann_dir, split_asli, stem + ".xml")
            img_path = os.path.join(base, rel)
            if not os.path.exists(xml_path) or not os.path.exists(img_path):
                raise FileNotFoundError(f"Hilang: {xml_path} atau {img_path}")

            root = ET.parse(xml_path).getroot()
            objs = list(root.iter("object"))
            if not objs:
                stat["gambar_tanpa_objek"] += 1
                continue
            img = None
            for idx, o in enumerate(objs):
                if o.findtext("difficult", "0") != "0":
                    stat["dibuang_difficult"] += 1
                    continue
                nama = o.findtext("name")
                if nama not in KELAS:
                    stat["dibuang_kelas_lain"] += 1
                    continue
                bb = o.find("bndbox")
                if bb is None:
                    raise ValueError(f"Tidak ada bndbox di {xml_path}. Periksa format XML.")
                xmin, ymin, xmax, ymax = (float(bb.findtext(k)) for k in ["xmin", "ymin", "xmax", "ymax"])
                if xmax <= xmin or ymax <= ymin:
                    stat["bbox_tidak_valid"] += 1
                    continue
                if img is None:
                    img = Image.open(img_path).convert("RGB")
                crop = crop_wajah(img, xmin, ymin, xmax, ymax)
                rel_out = os.path.join(split, nama, f"{stem}_{idx}.jpg")
                os.makedirs(os.path.join(a.out_dir, os.path.dirname(rel_out)), exist_ok=True)
                crop.save(os.path.join(a.out_dir, rel_out), quality=95)
                manifest.append({"path": rel_out, "label": nama, "split": split, "source": stem})
                stat[f"{split}_{nama}"] += 1

    # 4. Simpan manifest dan urutan kelas
    with open(os.path.join(a.out_dir, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "split", "source"])
        w.writeheader(); w.writerows(manifest)
    with open(os.path.join(a.out_dir, "class_names.json"), "w") as f:
        json.dump(KELAS, f)

    # 5. Laporan untuk dibandingkan dengan README
    print("RINGKASAN:")
    for k, v in sorted(stat.items()):
        print(f"  {k}: {v}")
    print("Total crop:", len(manifest))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ann_dir", required=True)
    p.add_argument("--list_dir", required=True)
    p.add_argument("--mafa_dir", required=True)
    p.add_argument("--wider_dir", required=True)
    p.add_argument("--out_dir", required=True)
    main(p.parse_args())