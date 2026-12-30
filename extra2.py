"""Uji tambahan: pengodean 5 bit (A-Z) dan alfabet ASCII tercetak 95 karakter."""
import re, csv
from experiment import *
rng=np.random.default_rng(SEED)
C=covers()
lines=open("corpus_id.txt",encoding="utf-8").read().split("\n\n")
raw=lambda ls: "".join(c for c in re.sub(r"\s+"," "," ".join(ls)) if 32<=ord(c)<=126)
ref,test=raw(lines[0::2]),raw(lines[1::2])
def put(img,bits):
    head=np.unpackbits(np.array([bits.size],">u4").view(np.uint8))
    b=np.concatenate([head,bits]); s=img.copy(); blue=s[:,:,2].reshape(-1).copy()
    blue[:b.size]=(blue[:b.size]&254)|b; s[:,:,2]=blue.reshape(s.shape[:2]); return s
def get(s):
    l=s[:,:,2].reshape(-1)&1; n=int(np.packbits(l[:32]).view(">u4")[0]); return l[32:32+n]
psnr=lambda a,b: 10*np.log10(255**2/((a.astype(float)-b)**2).mean())
rows=[]
for r in RATES:
    n=int(r*65504//8); acc={k:[] for k in ["psnr8","psnr5","spa8","spa5"]}; c0=np.array([spa(i[:,:,2]) for i in C.values()])
    for img in C.values():
        p=norm(test); o=int(rng.integers(len(p))); p=((p[o:]+p[:o])*(n//len(p)+1))[:n]
        c=vig(p,"UNIMAL"); v=np.frombuffer(c.encode(),np.uint8)
        b8=np.unpackbits(v); b5=np.unpackbits((v-A)[:,None],axis=1)[:,3:].reshape(-1)
        for bits,t in ((b8,"8"),(b5,"5")):
            s=put(img,bits); assert np.array_equal(get(s),bits)
            acc["psnr"+t].append(psnr(s,img)); acc["spa"+t].append(spa(s[:,:,2]))
        d=(get(s).reshape(-1,5)*[16,8,4,2,1]).sum(1)
        assert vig((d+A).astype(np.uint8).tobytes().decode(),"UNIMAL",-1)==p
    auc={"auc"+t:float(np.mean((np.array(acc["spa"+t])[:,None]>c0)+0.5*(np.array(acc["spa"+t])[:,None]==c0))) for t in "85"}
    rows.append(dict(rate=r,huruf=n,**{k:round(float(np.mean(x)),4) for k,x in acc.items()},**auc))
# ASCII 95
def v95(x,k,s=1): return (x+s*np.resize(k,x.size))%95
num=lambda t: np.frombuffer(t.encode(),np.uint8).astype(int)-32
ok=0
for img in C.values():
    for klen in (2,6,12):
        o=int(rng.integers(len(test)-500)); p=test[o:o+500]; k=rng.integers(0,95,klen)
        s=put(img,np.unpackbits((v95(num(p),k)+32).astype(np.uint8)))
        d=np.packbits(get(s)).astype(int)-32
        ok+=(v95(d,k,-1)+32).astype(np.uint8).tobytes().decode()==p
freq=np.bincount(num(ref),minlength=95)+0.5; lf=np.log(freq/freq.sum())
def ioc(x):
    h=np.bincount(x,minlength=95); n=len(x); return (h*(h-1)).sum()/(n*(n-1))
cr=[]
for klen in (2,6,12):
    for n in (200,500,1000):
        hit=0
        for _ in range(200):
            o=int(rng.integers(len(test)-n)); x=v95(num(test[o:o+n]),rng.integers(0,95,klen))
            sc={m:np.mean([ioc(x[i::m]) for i in range(m)]) for m in range(1,41) if n//m>=2}
            best=max(sc.values()); m=min(m for m in sc if sc[m]>=0.9*best)
            key=np.array([np.argmax([lf[(x[i::m]-j)%95].sum() for j in range(95)]) for i in range(m)])
            hit+=np.array_equal(v95(x,key,-1),num(test[o:o+n]))
        cr.append(dict(panjang_kunci=klen,karakter=n,sukses=hit/200))
for name,d in (("lima_bit",rows),("ascii95_kriptanalisis",cr)):
    with open(f"results/{name}.csv","w",newline="") as f:
        w=csv.DictWriter(f,d[0].keys()); w.writeheader(); w.writerows(d); 
    print(name,*d,sep="\n")
print("ascii95 pulih",ok,"/30", len(ref), len(test))
