"""Uji tambahan: SSIM, PSNR kanal biru, simpan-buka PNG, ketahanan, LSB tak seragam, entropi, gambar."""
from experiment import *
import io, csv
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import FancyBboxPatch

rng = np.random.default_rng(SEED)
C = covers()
def msg(n): return "".join(chr(A+i) for i in rng.integers(0, 26, n))
def lsb(img): return img[:, :, 2].reshape(-1) & 1
def ber(img, B, sent): return float((lsb(img)[32:B] != sent[32:B]).mean())
def codec(a, fmt, **kw):
    f = io.BytesIO(); Image.fromarray(a).save(f, fmt, **kw); f.seek(0)
    return np.array(Image.open(f).convert("RGB"))

def write(name, rows):
    with open(f"results/{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)

ss, rob, non = [], [], []
png_ok = 0
for name, img in C.items():
    for r in [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0]:
        n = int(r*65504//8); p = msg(n); s, B = embed(img, vig(p, "UNIMAL"))
        png_ok += vig(extract(codec(s, "PNG")), "UNIMAL", -1) == p
        d = s[:, :, 2].astype(float)-img[:, :, 2]
        ss.append(dict(citra=name, rate=r, ssim=ssim(img, s, channel_axis=2, data_range=255),
                       psnr_biru=10*np.log10(255**2/(d**2).mean())))
        if r == 0.25:
            sent = lsb(s)
            h, w = s.shape[:2]
            small = Image.fromarray(s).resize((w*9//10, h*9//10), Image.BICUBIC).resize((w, h), Image.BICUBIC)
            for label, t in [("PNG", codec(s, "PNG")), ("JPEG 95", codec(s, "JPEG", quality=95)),
                             ("JPEG 75", codec(s, "JPEG", quality=75)), ("Ubah ukuran 90%", np.array(small))]:
                rob.append(dict(citra=name, perlakuan=label, ber=ber(t, B, sent)))
    # LSB penutup dibuat seluruhnya 0 (distribusi tidak seragam)
    z = img.copy(); z[:, :, 2] &= 254
    for r in [0.25, 1.0]:
        s, B = embed(z, vig(msg(int(r*65504//8)), "UNIMAL"))
        mse = ((s.astype(float)-z)**2).mean()
        non.append(dict(citra=name, rate=r, selisih_relatif=mse/(B/(6*65536))-1))
write("ssim_psnr_biru", ss); write("ketahanan", rob); write("lsb_tak_seragam", non)

# entropi huruf ciphertext
def H(t):
    h = np.bincount(np.frombuffer(t.encode(), np.uint8)-A, minlength=26)/len(t); h = h[h > 0]
    return float(-(h*np.log2(h)).sum())
lines = open("corpus_id.txt", encoding="utf-8").read().split("\n\n")
test = norm(" ".join(lines[1::2]))
print("PNG", png_ok, "/ 70")
print("entropi plain", H(test), "UNIMAL", H(vig(test, "UNIMAL")), "TI", H(vig(test, "TI")), "acak32", H(vig(test, msg(32))))
for r in [0.01,0.05,0.10,0.25,0.50,0.75,1.0]:
    x = [v for v in ss if v["rate"] == r]
    print(r, np.mean([v["ssim"] for v in x]), np.std([v["ssim"] for v in x], ddof=1), min(v["ssim"] for v in x), np.mean([v["psnr_biru"] for v in x]), np.std([v["psnr_biru"] for v in x], ddof=1))
for l in ["PNG","JPEG 95","JPEG 75","Ubah ukuran 90%"]:
    x = [v["ber"] for v in rob if v["perlakuan"] == l]; print(l, np.mean(x), np.std(x, ddof=1))
for r in [0.25, 1.0]:
    x = [v["selisih_relatif"] for v in non if v["rate"] == r]; print("nonseragam", r, np.mean(x), np.std(x, ddof=1))

# ---------- gambar ----------
koma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
main = list(csv.DictReader(open("results/hasil_utama.csv")))
RT = [0.01,0.05,0.10,0.25,0.50,0.75,1.0]
x = [np.mean([float(m["bit"]) for m in main if float(m["rate"]) == r])/65536 for r in RT]
y = [[float(m["psnr"]) for m in main if float(m["rate"]) == r] for r in RT]
plt.figure(figsize=(6, 3.4)); plt.errorbar(x, [np.mean(v) for v in y], [np.std(v, ddof=1) for v in y], marker="o", capsize=3)
plt.xlabel("Muatan (bpp)"); plt.ylabel("PSNR (dB)"); plt.gca().xaxis.set_major_formatter(koma)
plt.grid(alpha=.3); plt.tight_layout(); plt.savefig("results/gambar_psnr.png", dpi=200); plt.close()

img = C["astronaut"]; s, _ = embed(img, vig(msg(2047), "UNIMAL"))
fig, ax = plt.subplots(2, 2, figsize=(6, 5.6))
for a, im, t in [(ax[0,0], img, "Citra penutup"), (ax[0,1], s, "Citra stego (25%)")]:
    a.imshow(im); a.set_title(t, fontsize=10); a.axis("off")
ax[1,0].imshow(np.abs(s[:,:,2].astype(int)-img[:,:,2])*255, cmap="gray", vmin=0, vmax=255); ax[1,0].set_title("Peta selisih biru (×255)", fontsize=10); ax[1,0].axis("off")
for im, l in [(img, "penutup"), (s, "stego")]:
    ax[1,1].step(range(100, 140), np.bincount(im[:,:,2].ravel(), minlength=256)[100:140], label=l, where="mid")
ax[1,1].set_title("Histogram biru (nilai 100–139)", fontsize=10); ax[1,1].legend(fontsize=8); ax[1,1].tick_params(labelsize=8)
plt.tight_layout(); plt.savefig("results/gambar_citra.png", dpi=200); plt.close()

fig, ax = plt.subplots(figsize=(10, 4)); ax.set_xlim(0, 10); ax.set_ylim(0, 4); ax.axis("off")
def row(y, title, labels):
    ax.text(0.05, y+0.95, title, weight="bold", fontsize=11)
    step = 10/len(labels)
    for i, l in enumerate(labels):
        ax.add_patch(FancyBboxPatch((i*step+0.08, y), step-0.35, 0.75, boxstyle="round,pad=0.03", fc="#eef2f8", ec="#333"))
        ax.text(i*step+0.08+(step-0.35)/2, y+0.375, l, ha="center", va="center", fontsize=8.5)
        if i: ax.annotate("", (i*step+0.06, y+0.375), (i*step-0.26, y+0.375), arrowprops=dict(arrowstyle="->"))
row(2.4, "Penyisipan", ["Masukan:\ncitra penutup,\npesan, kunci", "Normalisasi\nA–Z", "Enkripsi\nVigenere (1)", "ASCII 8 bit +\nheader 32 bit", "Sisip LSB biru\n(x, y)", "Keluaran:\ncitra stego\n(PNG)"])
row(0.5, "Ekstraksi", ["Masukan:\ncitra stego,\nkunci", "Baca header\ndan validasi L", "Baca L bit\nLSB biru", "Bit ke huruf\n(ASCII)", "Dekripsi\nVigenere (2)", "Keluaran:\npesan\nternormalisasi"])
plt.tight_layout(); plt.savefig("results/gambar_alur.png", dpi=200)
