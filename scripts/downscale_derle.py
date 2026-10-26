# -*- coding: utf-8 -*-
"""気温減率で高解像度化しデーレの温帯高地を出す（2026-07-24）.

1°GCMは標高を均すので、2000m級の高地の温帯気候が消える。
0.5°地形へ内挿し、標高差×気温減率(6.5°C/km)で補正して再分類する。
これは物理(乾燥/湿潤断熱減率の中間)であり、標準的なダウンスケーリング。
降水の地形性増加は含まない(温度効果に絞る)ので図に明記。
"""
import sys, json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from scipy.ndimage import zoom
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from shukkai_climate.emulator_v11 import classify_koppen
from shukkai_climate.evaluation import MODEL_CODES
from shukkai_climate.runtime import japanese_font_properties
FONT,_=japanese_font_properties(); FIG=ROOT/"outputs/atlas/figures"
CC={"RF":"#005a32","MO":"#238b45","SV":"#78c679","HD":"#d7301f","CD":"#ef6548","HS":"#fdae61",
"CS":"#fee08b","MS":"#f6e84c","MW":"#3db7b3","SW":"#4f93c3","TC":"#8c6bb1","BC":"#54278f",
"TU":"#bdbdbd","IC":"#f7f7f7","AL":"#7f4f24"}
CL={"RF":"熱帯雨林","MO":"熱帯モンスーン","SV":"サバナ","HD":"高温砂漠","CD":"冷涼砂漠","HS":"高温ステップ",
"CS":"冷涼ステップ","MS":"夏乾燥温帯","MW":"温暖湿潤/海洋性","SW":"冷涼湿潤","TC":"冷涼大陸",
"BC":"亜寒帯林","TU":"ツンドラ","IC":"氷雪","AL":"高山"}
LAPSE=6.5/1000.0  # C/m

clim=np.load(ROOT/"outputs/gcm_shukkai_runs/climate_gcm_canon8.npz")
tm=np.asarray(clim["Tm"]); pm=np.asarray(clim["Pm"])*(365.2422/float(clim["days_per_year"]))
land1=np.asarray(clim["land"]).astype(bool); elev1=np.asarray(clim["elev"],dtype=float)
lat1=np.asarray(clim["lat"]); lon1=np.asarray(clim["lon"])
# 0.5度地形
g=np.load(ROOT/"data/processed/shukkai_geography_05deg_ai.npz")
elev05=np.asarray(g["elev"],dtype=float); land05=np.asarray(g["land"]).astype(bool)
lat05=np.asarray(g["lat"]); lon05=np.asarray(g["lon"])
# 1度T/Pを0.5度へ内挿(最近傍で十分)
def to05(a):  # a:(...,180,360)->(...,360,720)
    zoom_f=(a.shape[-2:][0]*0+2, 2) if a.ndim==2 else None
    if a.ndim==2: return zoom(a,(360/a.shape[0],720/a.shape[1]),order=1)
    return np.stack([zoom(a[k],(360/a.shape[1],720/a.shape[2]),order=1) for k in range(a.shape[0])])
tm05=to05(tm); pm05=to05(pm); elev1_05=to05(elev1)  # 1度標高を0.5度へ内挿(元の平滑標高)
# 減率補正: 実0.5度標高 と 内挿した1度標高 の差ぶん
dT=-LAPSE*(elev05-elev1_05)
tm05c=tm05+dT[None,:,:]
cfg=json.loads((ROOT/"config/v11_earth.json").read_text(encoding="utf-8"))["classifier"]
kw=dict(c_boundary_c=float(cfg["c_boundary_c"]),highland_min_m=float(cfg["highland_min_m"]),
    tropical_monthly=True,dry_threshold_scale=float(cfg["dry_threshold_scale"]),desert_fraction=float(cfg["desert_fraction"]))
K05=classify_koppen(tm05c,pm05,elev05,land05,lat05,**kw)

# デーレ切り出し
box=(-88,-50,5,29)
def crop(a,lo,la,ln):
    ji=(ln>=box[0])&(ln<=box[1]); ii=(la>=box[2])&(la<=box[3]); return a[np.ix_(ii,ji)],ln[ji],la[ii]
# 温帯(C系)率の変化を測る
Cset=[MODEL_CODES.index(c) for c in ("MS","MW","SW")]
cx,cy,slp,sh=-70,17,14,10
la05b=np.broadcast_to(lat05[:,None],land05.shape); lo05b=np.broadcast_to(lon05[None,:],land05.shape)
derle05=land05&(((lo05b-cx)/slp)**2+((la05b-cy)/sh)**2<=1)
w05=np.cos(np.radians(lat05))[:,None]*np.ones(land05.shape)
temperate=np.isin(K05,Cset)
frac=float(w05[derle05&temperate].sum()/w05[derle05].sum()*100)
print(f"ダウンスケール後 デーレの温帯(C)率: {frac:.1f}%")

fig,axes=plt.subplots(1,2,figsize=(13,6.2))
present=[MODEL_CODES[c] for c in range(len(MODEL_CODES)) if (K05[land05]==c).any()]
cmap=ListedColormap([CC[c] for c in MODEL_CODES])
for ax,(field,ln,la,title) in zip(axes,[
    crop(np.where(land05,elev05,np.nan),None,lat05,lon05)+("標高（0.5°）",),
    crop(np.where(land05,K05,np.nan),None,lat05,lon05)+("気候区分（減率補正・0.5°）",)]):
    if "標高" in title:
        im=ax.imshow(field,cmap="terrain",extent=[ln.min(),ln.max(),la.min(),la.max()],aspect="auto",interpolation="nearest")
        fig.colorbar(im,ax=ax,fraction=0.04,label="m")
    else:
        ax.imshow(field,cmap=cmap,vmin=0,vmax=len(MODEL_CODES)-1,extent=[ln.min(),ln.max(),la.min(),la.max()],aspect="auto",interpolation="nearest")
    ax.set_title(title,fontproperties=FONT,fontsize=12); ax.tick_params(labelsize=8)
handles=[plt.Rectangle((0,0),1,1,fc=CC[c]) for c in present]
fig.legend(handles,[f"{c} {CL[c]}" for c in present],loc="lower center",ncol=min(len(present),8),prop=FONT,fontsize=8,bbox_to_anchor=(0.5,-0.06))
fig.suptitle(f"デーレ: 気温減率で高解像度化すると高地に温帯が出る（温帯率 {frac:.0f}%）",fontproperties=FONT,fontsize=13)
fig.savefig(FIG/"p23_derle_downscaled.png",dpi=125,bbox_inches="tight")
print("saved")
