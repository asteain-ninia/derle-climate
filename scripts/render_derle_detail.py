# -*- coding: utf-8 -*-
"""デーレの気候を緯度別・季節保持で画像化（2026-07-24）.

ユーザー: デーレは縦長。ルティア〜アフィン・アシャンまで様々な機構を含むので
年統計では気候を推定できない。→ 空間分解＋季節を保った図を出す。
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shukkai_climate.emulator_v11 import classify_koppen
from shukkai_climate.evaluation import MODEL_CODES
from shukkai_climate.runtime import japanese_font_properties
import json
FONT, _ = japanese_font_properties()
FIG = ROOT / "outputs" / "atlas" / "figures"

CLASS_COLORS = {"RF":"#005a32","MO":"#238b45","SV":"#78c679","HD":"#d7301f","CD":"#ef6548",
 "HS":"#fdae61","CS":"#fee08b","MS":"#f6e84c","MW":"#3db7b3","SW":"#4f93c3",
 "TC":"#8c6bb1","BC":"#54278f","TU":"#bdbdbd","IC":"#f7f7f7","AL":"#7f4f24"}
CLASS_LABELS = {"RF":"熱帯雨林","MO":"熱帯モンスーン","SV":"サバナ","HD":"高温砂漠","CD":"冷涼砂漠",
 "HS":"高温ステップ","CS":"冷涼ステップ","MS":"夏乾燥温帯","MW":"温暖湿潤/海洋性","SW":"冷涼湿潤",
 "TC":"冷涼大陸","BC":"亜寒帯林","TU":"ツンドラ","IC":"氷雪","AL":"高山"}

clim = np.load(ROOT / "outputs/gcm_shukkai_runs/climate_gcm_canon8.npz")
tm = np.asarray(clim["Tm"]); pm = np.asarray(clim["Pm"]) * (365.2422/float(clim["days_per_year"]))
land = np.asarray(clim["land"]).astype(bool); elev = np.asarray(clim["elev"], dtype=float)
lat = np.asarray(clim["lat"]); lon = np.asarray(clim["lon"])
cfg = json.loads((ROOT/"config/v11_earth.json").read_text(encoding="utf-8"))["classifier"]
K = classify_koppen(tm, pm, elev, land, lat, c_boundary_c=float(cfg["c_boundary_c"]),
    highland_min_m=float(cfg["highland_min_m"]), tropical_monthly=True,
    dry_threshold_scale=float(cfg["dry_threshold_scale"]), desert_fraction=float(cfg["desert_fraction"]))
box = (-88, -50, 5, 29)
def crop(a):
    ji = (lon>=box[0])&(lon<=box[1]); ii=(lat>=box[2])&(lat<=box[3])
    return a[np.ix_(ii,ji)], lon[ji], lat[ii]
tann = tm.mean(axis=0); pann = pm.sum(axis=0); twarm=tm.max(axis=0); tcold=tm.min(axis=0)

fig = plt.figure(figsize=(15, 9))
gs = fig.add_gridspec(2, 3, height_ratios=[1.3,1], hspace=0.28, wspace=0.25)
# 気候区分
codes = np.unique(K[land&(K>=0)])
ax = fig.add_subplot(gs[0,0])
kc,xl,yl = crop(np.where(land,K,np.nan))
present=[MODEL_CODES[c] for c in range(len(MODEL_CODES)) if (K[land]==c).any()]
cmap=ListedColormap([CLASS_COLORS[c] for c in MODEL_CODES])
ax.imshow(kc, cmap=cmap, vmin=0, vmax=len(MODEL_CODES)-1,
    extent=[xl.min(),xl.max(),yl.min(),yl.max()], aspect="auto", interpolation="nearest")
ax.set_title("気候区分", fontproperties=FONT, fontsize=12)
for T,name,y in (("ルティア寄り(南)",None,8),("緑海(中央)",None,15),("アフィン・アシャン(北)",None,25)):
    ax.axhline(y, color="k", lw=0.4, ls=":")
# 各パネル
for gsi,(field,title,cmapn,unit) in ((gs[0,1],(tann,"年平均気温","RdYlBu_r","°C")),
        (gs[0,2],(pann,"年降水","YlGnBu","mm")),(gs[1,0],(twarm,"最暖月気温","Reds","°C")),
        (gs[1,1],(tcold,"最寒月気温","Blues_r","°C")),(gs[1,2],(elev,"標高","terrain","m"))):
    ax=fig.add_subplot(gsi); c,xl,yl=crop(np.where(land,field,np.nan))
    im=ax.imshow(c,cmap=cmapn,extent=[xl.min(),xl.max(),yl.min(),yl.max()],aspect="auto",interpolation="nearest")
    ax.set_title(title,fontproperties=FONT,fontsize=11); fig.colorbar(im,ax=ax,fraction=0.04,label=unit)
    ax.tick_params(labelsize=7)
# 凡例
handles=[plt.Rectangle((0,0),1,1,fc=CLASS_COLORS[c]) for c in present]
fig.legend(handles,[f"{c} {CLASS_LABELS[c]}" for c in present],loc="upper center",
    ncol=len(present),prop=FONT,fontsize=8,bbox_to_anchor=(0.5,0.99))
fig.suptitle("デーレの気候（8°C確定構成・緯度別）— 南=湿潤熱帯 / 中央=緑海 / 北=寒流砂漠",
    fontproperties=FONT,fontsize=14,y=1.03)
fig.savefig(FIG/"p23_derle_detail.png",dpi=125,bbox_inches="tight")
print("saved")
