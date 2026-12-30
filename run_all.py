from experiment import *

rng = np.random.default_rng(SEED)
# Korpus bahasa Indonesia: blok baris bergantian dipakai untuk model frekuensi dan data uji
lines = open("corpus_id.txt", encoding="utf-8").read().split("\n\n")
ref = norm(" ".join(lines[0::2])); test = norm(" ".join(lines[1::2]))
freq = np.bincount(np.frombuffer(ref.encode(), np.uint8)-A, minlength=26)/len(ref)
print("korpus:", len(ref), len(test))

def rand_letters(n): return "".join(chr(A+i) for i in rng.integers(0, 26, n))
def message(kind, n):
    if kind == "frasa": src = norm("KRIPTOGRAFI DAN STEGANOGRAFI")
    elif kind == "teks": 
        o = int(rng.integers(0, len(test))); src = test[o:]+test[:o]
    else: return rand_letters(n)
    return (src*(n//len(src)+1))[:n]
keys = {"UNIMAL": "UNIMAL", "pendek": "TI", "acak32": rand_letters(32)}

def write(name, rows):
    with open(f"results/{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)

C = covers(); main = []; clean = []
for name, img in C.items():
    b = img[:, :, 2]
    clean.append(dict(citra=name, chi=chi_p(b), rs=rs(b), spa=spa(b), struktur=int(structural(img)),
                      lsb1=float((b & 1).mean())))
    for r in RATES:
        n = int(r*65504//8)
        for kname, key in keys.items():
            for kind in ["frasa", "teks", "acak"]:
                p = message(kind, n); s, B = embed(img, vig(p, key))
                assert vig(extract(s), key, -1) == p
                diff = s.astype(float)-img
                mse = float((diff**2).mean()); sb = s[:, :, 2]
                main.append(dict(citra=name, rate=r, huruf=n, bit=B, kunci=kname, pesan=kind,
                    mse=mse, mse_teori=B/(6*65536), psnr=10*np.log10(255**2/mse),
                    chi_penuh=chi_p(sb), chi_segmen=chi_p(sb.reshape(-1)[:B]),
                    rs=rs(sb), spa=spa(sb), struktur=int(structural(s))))
write("hasil_utama", main); write("citra_penutup", clean)

# ---------- kriptanalisis ciphertext-only ----------
def ioc(x):
    h = np.bincount(x, minlength=26); n = len(x); return (h*(h-1)).sum()/(n*(n-1))
def crack(c, maxm=40):
    x = np.frombuffer(c.encode(), np.uint8).astype(int)-A
    ms = [m for m in range(1, maxm+1) if len(x)//m >= 2]
    sc = {m: np.mean([ioc(x[i::m]) for i in range(m)]) for m in ms}
    best = max(sc.values())
    m = min(m for m in ms if sc[m] >= 0.9*best)
    key = ""
    for i in range(m):
        col = x[i::m]
        ll = [np.log(freq[(col-k) % 26]+1e-6).sum() for k in range(26)]
        key += chr(A+int(np.argmax(ll)))
    return key

cr = []
for klen in [2, 6, 12, 32]:
    for n in [50, 100, 200, 500, 1000, 4000]:
        ok = []; acc = []
        for t in range(200):
            key = rand_letters(klen)
            o = int(rng.integers(0, len(test)-n)); p = test[o:o+n]
            c = vig(p, key); q = vig(c, crack(c), -1)
            ok.append(q == p); acc.append(np.mean([a == b for a, b in zip(p, q)]))
        cr.append(dict(panjang_kunci=klen, panjang_cipher=n, sukses=np.mean(ok), akurasi=np.mean(acc)))
write("kriptanalisis", cr)

# ---------- gambar ----------
rt = np.array(RATES)*100
def agg(col): return np.array([[x[col] for x in main if x["rate"] == r] for r in RATES])
p = agg("psnr")
plt.figure(figsize=(6, 3.4)); plt.errorbar(rt, p.mean(1), p.std(1, ddof=1), marker="o", capsize=3)
plt.xlabel("Payload (% kapasitas)"); plt.ylabel("PSNR (dB)"); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig("results/gambar_psnr.png", dpi=200); plt.close()
plt.figure(figsize=(6, 3.4))
for col, lab in [("rs", "RS"), ("spa", "SPA")]:
    v = agg(col); k = 5 if col == "rs" else 7  # RS tidak stabil di atas 50%
    plt.errorbar(rt[:k], v.mean(1)[:k]*100, v.std(1, ddof=1)[:k]*100, marker="o", capsize=3, label=lab)
plt.plot(rt, rt, "k--", label="Ideal"); plt.xlabel("Payload sebenarnya (%)"); plt.ylabel("Estimasi (%)"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig("results/gambar_steganalisis.png", dpi=200); plt.close()
C1 = C["astronaut"]; S1, _ = embed(C1, vig(message("teks", 8188), "UNIMAL"))
fig, ax = plt.subplots(1, 2, figsize=(6, 3.1))
for a_, im, t in zip(ax, [C1, S1], ["Citra penutup", "Citra stego (100%)"]): a_.imshow(im); a_.set_title(t, fontsize=10); a_.axis("off")
plt.tight_layout(); plt.savefig("results/gambar_citra.png", dpi=200)

# ---------- ringkasan ----------
ms = lambda v: f"{np.nanmean(v):.6g}±{np.nanstd(v, ddof=1):.4g}"
for r in RATES:
    x = [m for m in main if m["rate"] == r]; g = lambda c: np.array([m[c] for m in x], float)
    print(r, x[0]["huruf"], x[0]["bit"], "mse", ms(g("mse")), "teori", g("mse_teori")[0], "psnr", ms(g("psnr")),
      "dev%", ms((g("mse")/g("mse_teori")-1)*100), "rs", ms(g("rs")), "spa", ms(g("spa")),
      "chiP>.95 penuh", (g("chi_penuh")>.95).mean(), "seg", (g("chi_segmen")>.95).mean(), ms(g("chi_segmen")), "str", g("struktur").mean())
for c in clean: print(c)
for col in ["rs","spa","chi","struktur"]: print(col, ms([c[col] for c in clean]))
for k in keys: print(k, ms([m["psnr"] for m in main if m["kunci"]==k and m["rate"]==1]))
for k in ["frasa","teks","acak"]: print(k, ms([m["mse"] for m in main if m["pesan"]==k and m["rate"]==1]))
for c in cr: print(c)
# AUC detektor RS/SPA terhadap citra bersih
for col in ["rs","spa"]:
    neg = np.array([c[col] for c in clean])
    for r in RATES:
        pos = np.array([m[col] for m in main if m["rate"]==r])
        print("auc", col, r, np.mean((pos[:,None]>neg)+0.5*(pos[:,None]==neg)))

# Kontrol: bit seragam vs bit ASCII huruf kapital (penyisipan 50% dan 100%)
for r in [0.5, 1.0]:
    u=[]; one=[]
    for name,img in C.items():
        n=int(r*65536); blue=img[:,:,2].reshape(-1).copy(); blue[:n]=(blue[:n]&254)|rng.integers(0,2,n).astype(np.uint8)
        u.append(chi_p(blue[:n]))
        one.append(np.unpackbits(np.frombuffer(vig(message("teks",int(r*65504//8)),"UNIMAL").encode(),np.uint8)).mean())
    print("kontrol",r,"chi seragam",np.mean(u),np.median(u),sum(x>.95 for x in u),"frak1",np.mean(one))
