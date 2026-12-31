"""Tabel 7: PSNR skema penelitian ini pada bpp yang sama dengan studi pembanding."""
import csv
from experiment import *
rng = np.random.default_rng(SEED)
C = covers()
lines = open("corpus_id.txt", encoding="utf-8").read().split("\n\n")
test = norm(" ".join(lines[1::2]))
# (studi, ukuran, jumlah piksel, jumlah bit studi, PSNR studi)
studi = [("Prayogo et al.", "512x512", 512*512, 8000, "71.02-71.06"),
         ("Prayogo et al.", "512x512", 512*512, 40000, "64.05-64.12"),
         ("Haris et al. (Lena)", "256x256", 256*256, 8320, "64.87"),
         ("Haris et al. (Baboon, Peppers)", "512x512", 512*512, 8320, "70.79-70.81"),
         ("Haris et al. (Cameraman)", "1024x768", 1024*768, 8320, "75.63")]
rows = []
for nama, ukuran, piksel, bit, psnr_studi in studi:
    bpp = bit/piksel
    huruf = int(round(bpp*65536 - 32))//8   # termasuk header 32 bit
    hasil = []
    for img in C.values():
        o = int(rng.integers(len(test)))
        p = ((test[o:]+test[:o])*(huruf//len(test)+1))[:huruf]
        s, _ = embed(img, vig(p, "UNIMAL"))
        assert vig(extract(s), "UNIMAL", -1) == p
        hasil.append(10*np.log10(255**2/((s.astype(float)-img)**2).mean()))
    rows.append(dict(studi=nama, ukuran=ukuran, bpp=round(bpp, 3), huruf=huruf, psnr_studi=psnr_studi,
                     psnr_rerata=round(float(np.mean(hasil)), 2), psnr_sb=round(float(np.std(hasil, ddof=1)), 2)))
with open("results/tabel7.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
