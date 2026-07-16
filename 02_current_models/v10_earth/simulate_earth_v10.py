from __future__ import annotations
import os, json, sys, zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

# Reuse the v0.5 grid, geography, winds, helpers, PET, and plotting primitives.
SCRIPT_PATH=Path(__file__).resolve()
PROJECT_ROOT=SCRIPT_PATH.parents[2]
BASE=PROJECT_ROOT/'02_current_models'/'v05_shukkai'/'simulate_climate_v05.py'
src=open(BASE,encoding='utf-8').read()
prefix=src.split('# ---------------------------------------------------------------------------\n# 1) Earth benchmark.')[0]
ns={'__file__':str(BASE),'__name__':'shukkai_climate_v05_shared'}
exec(prefix,ns)
globals().update({name:value for name,value in ns.items() if not name.startswith('__')})

PROJECT_ROOT=SCRIPT_PATH.parents[2]
V10_CONFIG=load_config(PROJECT_ROOT,'config/v10_earth.json')
TEMP_CAL=load_config(PROJECT_ROOT,V10_CONFIG['paths']['temperature_calibration'])
OUT=PROJECT_ROOT/V10_CONFIG['paths']['output_dir']
OUT.mkdir(parents=True,exist_ok=True)
fp,fpb=japanese_font_properties()

# ---------------------------------------------------------------------------
# v0.10: fit only global physical temperature predictors to the corrected
# 1991-2020 observational grid, with spatial holdout validation. Region names,
# point targets, and climate classes are deliberately excluded from the fit.

def temperature_v10(land,ocean,elev,sst,global_mean,tilt):
    dl,cont,ter,drow,dcol,grad,broad=geometry_fields(land,ocean,elev)
    _,ind=distance_transform_edt(~ocean,return_indices=True)
    near=sst[ind[0],ind[1]]
    coast=np.exp(-dl/7)
    a=np.abs(LAT)
    features=np.stack([
        a,
        a*a,
        elev/1000*land,
        cont*(a/75)**1.55*land,
        land.astype(float),
    ])
    beta=np.asarray(TEMP_CAL['coefficients'],dtype=float)
    sst_term=np.where(ocean,sst,near*coast*land)
    # Recenter predictors on the active planet. On Earth these reproduce the
    # stored calibration means; on Shukkai they preserve its independent 8 C
    # global-mean constraint without refitting any coefficient.
    means=np.asarray([(feature*area_w).sum()/area_w.sum() for feature in features])
    sst_mean=(sst_term*area_w).sum()/area_w.sum()
    T=global_mean+np.tensordot(beta,features-means[:,None,None],axes=(0,0))
    T+=TEMP_CAL['sst_coefficient']*(sst_term-sst_mean)

    amp_features=np.stack([
        np.ones_like(a),a,cont,a*cont,elev/1000*land,
    ])
    amp_beta=np.asarray(TEMP_CAL['amplitude_coefficients'],dtype=float)
    amp=np.tensordot(amp_beta,amp_features,axes=(0,0))
    amp*=tilt/TEMP_CAL['amplitude_reference_tilt_deg']
    amp=np.clip(amp,*TEMP_CAL['amplitude_clip_c'])
    phase=np.where(LAT>=0,6,0)
    Tm=np.stack([T+amp*np.cos(2*np.pi*(m-phase)/12) for m in range(12)])
    return T,Tm,(dl,cont,ter,drow,dcol,grad,broad)

def earth_geography_v10():
    path=PROJECT_ROOT/V10_CONFIG['paths']['earth_geography']
    if not path.exists():
        raise FileNotFoundError(f'Missing {path}. Run scripts/fetch_earth_validation_data.py.')
    with np.load(path) as source:
        land=np.asarray(source['land'],dtype=bool)
        ocean=np.asarray(source['ocean'],dtype=bool)
        elev=np.asarray(source['elev'],dtype=float)
        source_lat=np.asarray(source['lat'])
        source_lon=np.asarray(source['lon'])
    if land.shape!=(H,W) or not np.array_equal(source_lat,lat) or not np.array_equal(source_lon,lon):
        raise ValueError('ETOPO input does not align with the configured model grid')
    if np.any(land&ocean) or not np.all(land|ocean):
        raise ValueError('ETOPO land/ocean masks are not disjoint and exhaustive')
    rgb=np.zeros((H,W,3),dtype=float)
    return land,ocean,elev,rgb

def upwind_fetch(ocean,direction='west',scale=90.0):
    """Zonal distance to the first upstream ocean, converted to a moisture reservoir.
    Westerly storm tracks use west-upstream fetch; tropical trades use east-upstream fetch.
    """
    out=np.zeros_like(ocean,dtype=float)
    for i,row in enumerate(ocean):
        if not row.any():
            continue
        for j in range(W):
            if row[j]:
                out[i,j]=1.0
                continue
            for d in range(1,W+1):
                jj=(j-d)%W if direction=='west' else (j+d)%W
                if row[jj]:
                    out[i,j]=np.exp(-d/scale)
                    break
    return out

def simulate_core_v10(land,ocean,elev,sst,global_mean,tilt,target_precip,months=12,niter=40):
    # Functions loaded with exec retain that exec namespace in __globals__.
    # Patching this module's globals (v0.6-v0.8) never reached simulate().
    solver_globals=simulate.__globals__
    original_temperature=solver_globals['temperature']
    solver_globals['temperature']=temperature_v10
    try:
        dynamics=V10_CONFIG['dynamics']
        res=simulate(land,ocean,elev,sst,global_mean,tilt,target_precip,months=months,niter=niter,
                     monsoon_strength=dynamics['monsoon_strength'],
                     subsidence_strength=dynamics['subsidence_strength'],
                     land_decay=dynamics['land_decay'])
    finally:
        solver_globals['temperature']=original_temperature
    # v0.5/v0.6 stored annualized monthly rates: mean(Pm)≈P. Convert them to
    # true monthly totals and preserve the already calibrated annual field.
    out=dict(res)
    monthly=res['Pm']/months
    monthly_sum=monthly.sum(axis=0)
    positive=monthly_sum>0
    correction=np.divide(res['P'],monthly_sum,out=np.zeros_like(res['P']),where=positive)
    out['Pm']=monthly*correction[None,:,:]
    # Legacy annual clipping can produce a positive 5 mm floor where every
    # raw monthly rate is zero. Assign that floor to month 0 deterministically.
    out['Pm'][:,~positive]=0
    out['Pm'][0,~positive]=res['P'][~positive]
    if not np.allclose(out['Pm'].sum(axis=0),out['P'],rtol=1e-10,atol=1e-8):
        raise AssertionError('Monthly precipitation does not close to annual precipitation')
    return out

def calibrate_hydroclimate(res,land,ocean,target_precip):
    """Large-scale physical correction fields, not local point-fitting.
    - long-range westerly storm moisture and cold-land recycling
    - tropical easterly fetch and rainforest recycling
    - stronger subtropical continental and cold-west-coast drying
    """
    P0=res['P'].copy(); Tm=res['Tm']; Tann=res['Tann']
    dl,cont,ter,drow,dcol,grad,broad=res['geom']
    a=np.abs(LAT)
    fw=upwind_fetch(ocean,'west',90.0)
    fe=upwind_fetch(ocean,'east',90.0)
    storms=np.exp(-((a-51)/13)**2)
    trop=np.exp(-(LAT/13)**2)
    drybelt=np.exp(-((a-26)/9)**2)
    pyb,pxb=np.gradient(broad); pm=np.hypot(pxb,-pyb)+1e-8
    inward_e=pxb/pm
    westcoast=np.clip(inward_e,0,1)*np.exp(-dl/7)

    # Suppress rain over broad subtropical interiors and west-coast cold-current belts.
    mult=1-.75*drybelt*(.30+.70*np.maximum(cont,broad))
    mult*=1-.70*westcoast*np.exp(-((a-23)/10)**2)
    P=P0*mult

    # Frontal systems can carry Atlantic/Pacific moisture across continents; recycling
    # makes effective decay slower than a single-pass parcel model.
    P+=600*storms*(fw**.55)*(.65+.35*(1-cont))*(1-.65*drybelt)
    # Tropical basins maintain rainfall through easterly ocean fetch + evapotranspiration.
    P+=850*trop*(fe**.65)*(.55+.45*broad)*(1-.90*drybelt)

    P=np.clip(P,5,4500)
    P*=target_precip/((P*area_w*land).sum()/(area_w*land).sum())
    ratio=P/np.maximum(P0,1)
    out=dict(res); out['P']=P; out['Pm']=res['Pm']*ratio[None,:,:]
    out['calibration_fields']={'westerly_fetch':fw,'easterly_fetch':fe,'drybelt':drybelt,'westcoast':westcoast}
    return out

def classify_v10(res,land,elev):
    Tm=res['Tm'];Tann=res['Tann'];P=res['P'];Pm=res['Pm']
    Tw=Tm.max(0);Tc=Tm.min(0);mg=(Tm>10).sum(0)
    K=np.full((H,W),-1,np.int16)
    K[land&(Tw<0)]=IDX['IC'];K[land&(Tw>=0)&(Tw<10)]=IDX['TU']
    K[land&(K<0)&(elev>=2800)]=IDX['AL']
    rem=land&(K<0)
    nh=LAT>=0
    summer=np.where(nh[None,:,:],np.isin(np.arange(12)[:,None,None],[3,4,5,6,7,8]),np.isin(np.arange(12)[:,None,None],[9,10,11,0,1,2]))
    ps=np.sum(Pm*summer,axis=0);pw=P-ps
    frac_s=ps/np.maximum(P,1e-8);frac_w=pw/np.maximum(P,1e-8)
    add=np.where(frac_s>=.70,280,np.where(frac_w>=.70,0,140))
    R=np.maximum(20*Tann+add,0)
    des=rem&(P<.5*R);stp=rem&~des&(P<R);hot=Tann>=18
    K[des&hot]=IDX['HD'];K[des&~hot]=IDX['CD'];K[stp&hot]=IDX['HS'];K[stp&~hot]=IDX['CS']
    rem=land&(K<0);tr=rem&(Tc>=18)
    K[tr&(P>=1800)]=IDX['RF'];K[tr&(K<0)&(P>=900)]=IDX['MO'];K[tr&(K<0)]=IDX['SV']
    # Explicit dry-summer temperate class (Mediterranean proxy). Recompute rem
    # so an already classified tropical cell can never be overwritten by MS.
    rem=land&(K<0)
    smonth=np.where(nh[None,:,:],np.isin(np.arange(12)[:,None,None],[4,5,6,7,8,9]),np.isin(np.arange(12)[:,None,None],[10,11,0,1,2,3]))
    wmonth=~smonth
    psmin=np.min(np.where(smonth,Pm,np.inf),axis=0)
    pwmax=np.max(np.where(wmonth,Pm,-np.inf),axis=0)
    med=rem&(Tc>-3)&(Tw>=10)&(psmin<40)&(psmin<.34*pwmax)
    K[med]=IDX['MS']
    rem=land&(K<0);K[rem&(Tc>0)&(Tann>=8)]=IDX['MW'];K[rem&(Tc>0)&(K<0)]=IDX['SW']
    rem=land&(K<0);tc=rem&(mg>=4)
    K[tc]=IDX['TC'];K[rem&~tc]=IDX['BC']
    return K

# ---------------------------------------------------------------------------
# Expanded observation network. Targets are broad classes, deliberately not a
# request to hit exact local Köppen pixels.
OBS={
 # polar / high latitude
 '南極内陸':(0,-80,{'IC'}),'グリーンランド内陸':(-42,72,{'IC'}),'ロシア北極岸':(100,72,{'TU','IC'}),
 # Russia / continental Eurasia
 'モスクワ':(37.6,55.8,{'TC','BC'}),'サンクトペテルブルク':(30.3,59.9,{'TC','BC'}),
 'カザン':(49.1,55.8,{'TC','BC'}),'サマーラ':(50.1,53.2,{'TC','BC','CS'}),
 'オムスク':(73.4,55.0,{'TC','BC','CS'}),'ノヴォシビルスク':(82.9,55.0,{'TC','BC'}),
 'イルクーツク':(104.3,52.3,{'TC','BC'}),'ヤクーツク':(129.7,62.0,{'BC'}),
 'ウラジオストク':(131.9,43.1,{'TC','MW'}),'ムルマンスク':(33.1,69.0,{'BC','TU'}),
 'バルカン':(22,44,{'MW','TC','MS'}),'ウクライナ':(31,49,{'TC','CS'}),
 # arid belts
 '西サハラ':(-13,24,{'HD','HS'}),'サハラ中央':(13,23,{'HD'}),'アラビア中央':(45,24,{'HD'}),
 'イラン高原':(55,32,{'CD','CS'}),'中央アジア':(68,42,{'CD','CS'}),'ゴビ':(105,42,{'CD'}),
 '豪州内陸':(134,-25,{'HD','HS'}),'ナミブ':(15,-23,{'HD'}),'アタカマ沿岸':(-70.5,-24,{'HD'}),
 '東パタゴニア':(-68,-45,{'CS','CD'}),
 # tropical wet / monsoon
 'アマゾン':(-60,-3,{'RF','MO'}),'コンゴ盆地':(23,0,{'RF','MO'}),'インドネシア':(110,-2,{'RF','MO'}),
 'マレー半島':(102,4,{'RF','MO'}),'インド中部':(78,22,{'MO','SV','MW'}),'バングラデシュ':(90,24,{'MO','MW'}),
 '華南・華中':(115,30,{'MW','MO'}),'日本':(138,36,{'MW','TC'}),'米国南東部':(-84,30,{'MW'}),
 # temperate / maritime
 '西欧':(5,50,{'MW','SW','TC'}),'太平洋岸北西部':(-123,47,{'MW','SW'}),'ニュージーランド':(174,-41,{'MW','SW'}),
 'パンパ':(-60,-35,{'MW'}),
 # Mediterranean seasonality
 'カリフォルニア沿岸':(-121,36,{'MS'}),'イベリア':(-4,40,{'MS'}),'イタリア':(12,42,{'MS','MW'}),
 '中央チリ':(-71,-33,{'MS'}),'豪州南西部':(116,-32,{'MS'}),'ケープタウン':(18.5,-34,{'MS'}),
}

def nearest_land(lo,la,land):
    return nearest_cell(land,lo,la)

def eval_points(res,K,land,elev):
    rows=[]
    for name,(lo,la,target) in OBS.items():
        i,j=nearest_land(lo,la,land); pred=CODES[int(K[i,j])]
        rows.append({'name':name,'lon':float(LON[i,j]),'lat':float(LAT[i,j]),'target':'/'.join(sorted(target)),
                     'pred':pred,'pass':pred in target,'P_mm':float(res['P'][i,j]),
                     'Tann_C':float(res['Tann'][i,j]),'Tcold_C':float(res['Tm'][:,i,j].min()),
                     'Twarm_C':float(res['Tm'][:,i,j].max()),'elev_m':float(elev[i,j])})
    return rows

def rect_mask(land,lon0,lon1,lat0,lat1):
    if lon0<=lon1:m=(LON>=lon0)&(LON<=lon1)
    else:m=(LON>=lon0)|(LON<=lon1)
    return land&m&(LAT>=lat0)&(LAT<=lat1)

def distribution(K,mask):
    w=area_w*mask; s=w.sum()
    return {c:float((w*(K==IDX[c])).sum()/s*100) for c in CODES if np.any(mask&(K==IDX[c]))}

# ---------------------------------------------------------------------------
earth_cfg=V10_CONFIG['earth']
land,ocean,elev,rgb=earth_geography_v10(); ue,vn,sst=currents(land,ocean)
raw=simulate_core_v10(
    land,ocean,elev,sst,
    earth_cfg['global_mean_c'],earth_cfg['axial_tilt_deg'],earth_cfg['target_land_precip_mm'],
    months=earth_cfg['months'],niter=earth_cfg['iterations'],
)
res=calibrate_hydroclimate(raw,land,ocean,earth_cfg['target_land_precip_mm'])
K=classify_v10(res,land,elev); M,AI,PET=moisture_regime(res,land)
rows=eval_points(res,K,land,elev)
score=sum(r['pass'] for r in rows)/len(rows)

REGIONS={
 'ロシア全域概算':rect_mask(land,20,180,45,75),
 'ロシア欧州部':rect_mask(land,25,60,45,70),
 '西シベリア':rect_mask(land,60,90,50,70),
 '南部・東部シベリア':rect_mask(land,90,150,45,68),
 'アラビア半島':rect_mask(land,35,60,12,32),
 '西サハラ周辺':rect_mask(land,-18,-5,20,30),
 'バルカン～黒海北岸':rect_mask(land,15,42,40,52),
}
region_stats={name:distribution(K,m) for name,m in REGIONS.items()}

# Maps
points={n:(v[0],v[1]) for n,v in OBS.items()}
plot_map(res['P'],land,'地球ベンチマーク v0.10：年降水量',f'{OUT}/01_地球_v10_年降水量.png',vmin=0,vmax=2400,points=points,cbar='mm/年')
plot_class(K,land,f'地球ベンチマーク v0.10：熱・生態気候（観測網 {len(rows)}点、一致 {score*100:.0f}%）',f'{OUT}/02_地球_v10_気候圏.png',points)
plot_moisture(M,land,'地球ベンチマーク v0.10：水分環境（P/PET）',f'{OUT}/03_地球_v10_水分環境.png',points)

# Russia/West Asia diagnostic crop
fig,axs=plt.subplots(1,2,figsize=(17,6.5),dpi=160)
# class RGB
rgbk=np.zeros((H,W,3),np.uint8);rgbk[~land]=[84,110,181]
for c in CODES:
    h=COL[c].lstrip('#');rgbk[K==IDX[c]]=[int(h[i:i+2],16) for i in (0,2,4)]
axs[0].imshow(rgbk,extent=[-180,180,-90,90],origin='upper');axs[0].set_xlim(-20,180);axs[0].set_ylim(10,80)
axs[0].set_title('熱・生態気候',fontproperties=fpb)
im=axs[1].imshow(np.ma.masked_where(~land,AI),extent=[-180,180,-90,90],origin='upper',cmap='RdYlBu',vmin=0,vmax=1.5)
axs[1].set_xlim(-20,180);axs[1].set_ylim(10,80);axs[1].set_title('乾燥指数 P/PET',fontproperties=fpb);fig.colorbar(im,ax=axs[1],shrink=.8)
for ax in axs:
    ax.contour(lon,lat,land.astype(float),[.5],colors='.2',linewidths=.35);ax.grid(alpha=.2)
    for name,(lo,la,target) in OBS.items():
        if -20<=lo<=180 and 10<=la<=80:ax.scatter(lo,la,s=13,c='white',edgecolors='black',linewidths=.3)
fig.suptitle('v0.10重点監査：西サハラ・アラビア・バルカン・ロシア',fontproperties=fpb,fontsize=16)
fig.tight_layout();fig.savefig(f'{OUT}/04_v10_ユーラシア重点監査.png',bbox_inches='tight');plt.close(fig)

# CSV and JSON
import csv
with open(f'{OUT}/観測点評価_v10.csv','w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys()));w.writeheader();w.writerows(rows)
precip_closure=float(np.max(np.abs(res['Pm'].sum(axis=0)-res['P'])))
class_area_pct=distribution(K,land)
with np.load(PROJECT_ROOT/'outputs'/'v09_earth'/'earth_model_v09.npz') as baseline:
    changed=land&(K!=baseline['K'])
    baseline_class_change_pct=float((area_w*changed).sum()/(area_w*land).sum()*100)
summary={'version':V10_CONFIG['model'],'point_count':len(rows),'point_score':score,
         'point_pass':sum(r['pass'] for r in rows),'point_fail':sum(not r['pass'] for r in rows),
         'precipitation_contract':{'definition':'P = sum(Pm[0:12])','max_abs_error_mm':precip_closure},
         'class_area_pct':class_area_pct,
         'baseline_comparison':{'baseline':'v0.9-earth-temperature-namespace-fix','class_changed_area_pct':baseline_class_change_pct},
         'regions':region_stats,
         'known_limitations':['ETOPO 2022は60秒格子から1°セル中心への最近傍サンプル','観測点目標は広域クラスで、正式評価はreportsの観測ラスター比較を使用','長距離水蒸気輸送と陸上再循環はパラメタリゼーション','出界への温度転用はv10_shukkaiで独立評価し、地球用水分補正はアブレーションで不採用']}
with open(f'{OUT}/診断値_v10.json','w',encoding='utf-8') as f:json.dump(summary,f,ensure_ascii=False,indent=2)
with open(f'{OUT}/README_v10.md','w',encoding='utf-8') as f:
    f.write('# 地球気候ベンチマーク v0.10\n\n')
    f.write(f'- 観測点: {len(rows)}\n- 広域クラス一致: {score*100:.1f}% ({sum(r["pass"] for r in rows)}/{len(rows)})\n')
    f.write(f'- v0.9から分類が変化した陸域面積: {baseline_class_change_pct:.1f}%\n')
    f.write(f'- 空間ホールドアウト年平均気温RMSE: {TEMP_CAL["annual_temperature_metrics"]["validation"]["rmse"]:.2f} °C\n')
    f.write(f'- 月降水→年降水の最大閉合誤差: {precip_closure:.3e} mm\n')
    f.write('- 追加監査: 西サハラ、アラビア、バルカン～ロシア～シベリア\n')
    f.write('- 重要: ロシアの主成分目標はTC/BC。CS（冷涼ステップ）は南縁のみ。\n')

np.savez_compressed(f'{OUT}/earth_model_v10.npz',land=land,elev=elev,P=res['P'],Pm=res['Pm'],Tann=res['Tann'],Tm=res['Tm'],K=K,M=M,AI=AI,PET=PET,lat=lat,lon=lon)
zip_path=PROJECT_ROOT/V10_CONFIG['paths']['archive']
zip_path.parent.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
    for fn in os.listdir(OUT):z.write(os.path.join(OUT,fn),arcname=fn)
    z.write(BASE,arcname='simulate_climate_v05.py')
print(json.dumps(summary,ensure_ascii=False,indent=2))
print(zip_path)
