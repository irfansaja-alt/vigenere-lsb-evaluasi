"""Eksperimen Vigenere + LSB sekuensial (kanal biru): distorsi, steganalisis, kriptanalisis."""
import os, re, csv
import numpy as np
from scipy.stats import chi2
from skimage import data
from sklearn.datasets import load_sample_image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20261225
A = ord("A")
RATES = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 1.00]

def crop(a, n=256):
    h, w = a.shape[:2]; y, x = (h-n)//2, (w-n)//2
    return np.ascontiguousarray(a[y:y+n, x:x+n, :3])

def covers():
    d = {n: getattr(data, n)() for n in ["astronaut","chelsea","coffee","rocket","hubble_deep_field","immunohistochemistry","retina"]}
    d["motorcycle"] = data.stereo_motorcycle()[0]
    d["china"] = load_sample_image("china.jpg"); d["flower"] = load_sample_image("flower.jpg")
    return {k: crop(v) for k, v in d.items()}

def norm(s): return re.sub("[^A-Z]", "", s.upper())
def vig(s, k, sign=1):
    p = np.frombuffer(s.encode(), np.uint8).astype(int) - A
    key = np.frombuffer(k.encode(), np.uint8).astype(int) - A
    return ((p + sign*np.resize(key, p.size)) % 26 + A).astype(np.uint8).tobytes().decode()

def embed(img, c):
    pay = np.unpackbits(np.frombuffer(c.encode(), np.uint8))
    head = np.unpackbits(np.array([pay.size], ">u4").view(np.uint8))
    b = np.concatenate([head, pay]); s = img.copy(); blue = s[:, :, 2].reshape(-1).copy()
    assert b.size <= blue.size
    blue[:b.size] = (blue[:b.size] & 254) | b; s[:, :, 2] = blue.reshape(s.shape[:2])
    return s, b.size

def extract(s):
    l = s[:, :, 2].reshape(-1) & 1
    n = int(np.packbits(l[:32]).view(">u4")[0])
    return np.packbits(l[32:32+n]).tobytes().decode()

# ---------- steganalisis ----------
def chi_p(ch):
    """Westfeld-Pfitzmann: p mendekati 1 = pasangan nilai tersamakan."""
    h = np.bincount(ch.reshape(-1), minlength=256).astype(float)
    o, e = h[0::2], (h[0::2]+h[1::2])/2
    m = e >= 5
    if m.sum() < 2: return 0.0
    return float(chi2.sf(((o[m]-e[m])**2/e[m]).sum(), m.sum()-1))

def rs(ch):
    ch = ch.astype(int); g = ch[:, :ch.shape[1]//4*4].reshape(-1, 4)
    mask = np.array([0, 1, 1, 0])
    f = lambda x: np.abs(np.diff(x, axis=1)).sum(1)
    def counts(x, sgn):
        y = x.copy()
        for i in np.nonzero(mask)[0]:
            y[:, i] = (x[:, i] ^ 1) if sgn > 0 else (((x[:, i]+1) ^ 1) - 1)
        d = f(y) - f(x); return (d > 0).mean() - (d < 0).mean()
    d0, dm0 = counts(g, 1), counts(g, -1)
    d1, dm1 = counts(g ^ 1, 1), counts(g ^ 1, -1)
    r = np.roots([2*(d1+d0), dm0-dm1-d1-3*d0, d0-dm0])
    r = r.real  # akar kompleks: gunakan bagian real
    if r.size == 0: return np.nan
    z = r[np.argmin(np.abs(r))]
    return float(z/(z-0.5))

def spa(ch):
    ch = ch.astype(int)
    u = ch[:, 0::2].reshape(-1); v = ch[:, 1::2].reshape(-1)
    X = np.sum(((v % 2 == 0) & (u < v)) | ((v % 2 == 1) & (u > v)))
    Y = np.sum(((v % 2 == 0) & (u > v)) | ((v % 2 == 1) & (u < v)))
    k = np.sum((u >> 1) == (v >> 1)); P = u.size
    if k == 0: return np.nan
    a, b, c = k/2, 2*X - P, Y - X
    r = np.roots([a, b, c]); 
    return float(r.real[np.argmin(np.abs(r.real))])

def structural(s):
    """Detektor khusus: setiap byte setelah header harus huruf A-Z."""
    l = s[:, :, 2].reshape(-1) & 1
    n = int(np.packbits(l[:32]).view(">u4")[0])
    if n == 0 or n % 8 or n > l.size-32: return False
    by = np.packbits(l[32:32+n])
    return bool(((by >= A) & (by <= A+25)).all())
