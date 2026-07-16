from __future__ import annotations
import os, math, json, sys, warnings, zipfile
from collections import deque
from pathlib import Path
from PIL import Image
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter, distance_transform_edt, zoom, label
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch

if hasattr(sys.stdout,'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr,'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

SCRIPT_PATH=Path(__file__).resolve()
PROJECT_ROOT=SCRIPT_PATH.parents[2]
sys.path.insert(0,str(PROJECT_ROOT/'src'))
from shukkai_climate.runtime import japanese_font_properties, load_config

CONFIG=load_config(PROJECT_ROOT,'config/v05_shukkai.json')
OUT=PROJECT_ROOT/CONFIG['paths']['output_dir']
OUT.mkdir(parents=True,exist_ok=True)
fp,fpb=japanese_font_properties()

# Moderate grid: enough for global circulation testing, fast enough for iteration.
W,H=CONFIG['grid']['width'],CONFIG['grid']['height']
lon=-180+(np.arange(W)+.5)*360/W
lat=90-(np.arange(H)+.5)*180/H
LAT,LON=np.meshgrid(lat,lon,indexing='ij')
area_w=np.cos(np.radians(LAT))


def wrap_gauss(a, sy, sx=None):
    if sx is None: sx=sy
    aa=np.concatenate([a,a,a],axis=1)
    b=gaussian_filter(aa,sigma=(sy,sx),mode='nearest')
    return b[:,W:2*W]

def sample(a, yy, xx):
    my=np.clip(yy,0,H-1).astype(np.float32)
    mx=np.mod(xx,W).astype(np.float32)
    return cv2.remap(a.astype(np.float32),mx,my,interpolation=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)

def resize_arr(a, order=1):
    return zoom(a,(H/a.shape[0],W/a.shape[1]),order=order)[:H,:W]

# ---------------------------------------------------------------------------
# Earth geography. Land mask is from Basemap/GSHHS; elevation is a proxy decoded
# from the bundled ETOPO colour-relief image. It is deliberately coarse: this
# benchmark tests circulation structure, not exact mountain heights.

def earth_geography():
    processed=PROJECT_ROOT/CONFIG['paths']['earth_geography']
    if processed.exists():
        with np.load(processed) as z:
            land=resize_arr(z['land'].astype(float),0)>.5
            ocean=resize_arr(z['ocean'].astype(float),0)>.5
            elev=resize_arr(z['elev'],1)
        rgb=np.zeros((H,W,3),dtype=float)
        return land,ocean,elev,rgb

    # Legacy fallback used only when the derived portable input has not yet
    # been bootstrapped. Basemap is intentionally an optional dependency.
    try:
        from mpl_toolkits.basemap import maskoceans, basemap_datadir
    except ModuleNotFoundError as exc:
        raise FileNotFoundError(
            f'Missing {processed}. Run scripts/bootstrap_processed_inputs.py.'
        ) from exc
    LON0,LAT0=np.meshgrid(lon,lat)
    # Inland lakes are not treated as unlimited oceanic moisture reservoirs.
    masked=maskoceans(LON0,LAT0,np.ones_like(LON0),inlands=False,resolution='l',grid=5)
    land=~masked.mask
    ocean=~land
    p=os.path.join(basemap_datadir,'etopo1.jpg')
    rgb=np.asarray(Image.open(p).resize((W,H),Image.Resampling.BILINEAR)).astype(float)
    rgb=gaussian_filter(rgb,sigma=(1.2,1.2,0))
    pal=np.array([
        [55,145,55], [95,175,95], [145,190,135], [190,205,150],
        [215,180,105], [175,145,75], [135,105,35], [145,135,135], [225,225,225]
    ],float)
    heights=np.array([80,220,420,650,950,1550,2600,3700,2300],float)
    d=((rgb[:,:,None,:]-pal[None,None,:,:])**2).sum(3)
    # The bundled relief is a rendered image, not a DEM. Downscale its inferred
    # heights and restore only the major orographic barriers procedurally.
    elev=heights[d.argmin(2)]*.34
    def g(lo,la,sx,sy,h):
        dl=((LON-lo+180)%360)-180
        return h*np.exp(-.5*((dl/sx)**2+((LAT-la)/sy)**2))
    elev += land*(g(-70,-20,4,27,1800)+g(-72,-42,3.5,14,1400)+
                  g(-112,39,7,22,1500)+g(86,31,13,6,3100)+
                  g(42,9,8,10,800)+g(10,46,6,3,900)+g(145,-5,5,12,900))
    elev=np.where(land & (np.abs(LAT)>68),np.maximum(elev,1900),elev)
    elev=wrap_gauss(elev*land,.55)*land
    return land,ocean,elev,rgb

# ---------------------------------------------------------------------------
# Shukkai geography reconstructed from the archived v0.5 result arrays.

def shukkai_geography():
    path=PROJECT_ROOT/CONFIG['paths']['shukkai_geography']
    if not path.exists():
        raise FileNotFoundError(f'Missing {path}. Run scripts/bootstrap_processed_inputs.py.')
    with np.load(path) as z:
        land=resize_arr(z['land'].astype(float),0)>.5
        ocean=resize_arr(z['ocean'].astype(float),0)>.5
        elev=resize_arr(z['elev'],1)
        if 'sst_anom' in z.files:
            sst=resize_arr(z['sst_anom'],1)
        else:
            warnings.warn(
                'Original v0.3 sst_anom is absent; reconstructing it from the '
                'deterministic basin-current model.',
                RuntimeWarning,
                stacklevel=2,
            )
            sst=currents(land,ocean)[2]
    return land,ocean,elev,sst

# ---------------------------------------------------------------------------
# Basin-constrained surface-current skeleton, shared by Earth and Shukkai.

def currents(land,ocean):
    h2,w2=90,180
    oc=zoom(ocean.astype(float),(h2/H,w2/W),order=0)>.5
    lat2=90-(np.arange(h2)+.5)*180/h2
    a=np.abs(lat2)
    tau=(-1.30*np.exp(-((a-15)/12)**2)+1.60*np.exp(-((a-47)/14)**2)-.70*np.exp(-((a-76)/10)**2))
    forcing=np.gradient(tau)[:,None]*np.cos(np.radians(lat2))[:,None]
    forcing=np.repeat(forcing,w2,1)*oc
    psi=np.zeros((h2,w2),float)
    for _ in range(450):
        n=np.vstack([np.zeros((1,w2)),psi[:-1]])
        s=np.vstack([psi[1:],np.zeros((1,w2))])
        e=np.roll(psi,-1,1); w=np.roll(psi,1,1)
        new=(n+s+e+w-forcing)/4; new*=oc
        psi=.88*new+.12*psi
    ue2=np.gradient(psi,axis=0); vn2=np.gradient(psi,axis=1)
    ue=zoom(ue2,(H/h2,W/w2),order=1)[:H,:W]
    vn=zoom(vn2,(H/h2,W/w2),order=1)[:H,:W]
    sp=np.hypot(ue[ocean],vn[ocean]); sc=np.percentile(sp,92)+1e-9
    ue/=sc;vn/=sc
    ue+=-.75*np.exp(-(LAT/17)**4)+.43*np.exp(-((LAT-5)/3.8)**2)+1.08*np.exp(-((LAT+52)/8)**2)-.18*np.exp(-((LAT-74)/8)**2)
    ue*=ocean;vn*=ocean
    for _ in range(2):
        ue=wrap_gauss(ue,0.7)*ocean;vn=wrap_gauss(vn,0.7)*ocean
    speed=np.hypot(ue,vn)
    heat=vn*np.sign(LAT)
    hs=np.percentile(np.abs(heat[ocean]),91)+1e-8
    hi=np.tanh(heat/(.72*hs))
    sst=5.5*hi*np.sin(np.radians(np.minimum(np.abs(LAT),75)*1.25))
    sst*=np.clip(speed/(np.percentile(speed[ocean],80)+1e-8),0,1.6)
    sst=wrap_gauss(sst*ocean,1.8)
    return ue,vn,np.clip(sst,-6.8,6.8)*ocean

# ---------------------------------------------------------------------------
# Deladua narrow-sea geometry and inverse bathymetry hypotheses.

def nearest_cell(mask,lo,la):
    dl=((LON-lo+180)%360)-180
    dist=dl*dl*np.cos(np.radians(la))**2+(LAT-la)**2
    dist=np.where(mask,dist,np.inf)
    return np.unravel_index(np.argmin(dist),dist.shape)

def connected_component(mask,seed):
    lab,n=label(mask,structure=np.array([[0,1,0],[1,1,1],[0,1,0]]))
    k=lab[seed]
    return lab==k if k else np.zeros_like(mask)

def bfs_distance(mask,sources):
    dist=np.full(mask.shape,np.inf,np.float32);q=deque()
    for i,j in sources:
        if mask[i,j]:dist[i,j]=0;q.append((i,j))
    while q:
        i,j=q.popleft();nd=dist[i,j]+1
        for ni,nj in ((i-1,j),(i+1,j),(i,(j-1)%W),(i,(j+1)%W)):
            if 0<=ni<H and mask[ni,nj] and nd<dist[ni,nj]:
                dist[ni,nj]=nd;q.append((ni,nj))
    return dist

def deladua_sea(ocean):
    # Long marginal sea: southern arm north of Will, then the N-S channel to Sequenro.
    bbox=(LON>=-128)&(LON<=-52)&(LAT>=27)&(LAT<=73)
    m=ocean&bbox
    seed=nearest_cell(m,-69,50)
    sea=connected_component(m,seed)
    # source cells at the far-northern opening toward Makita.
    src=list(zip(*np.where(sea&(LAT>=64))))
    if not src: src=[nearest_cell(sea,-67,64)]
    d=bfs_distance(sea,src)
    coastdist=distance_transform_edt(sea)
    return sea,d,coastdist,src

def bathy_scenario(base_sst,ocean,name):
    sea,d,cd,src=deladua_sea(ocean)
    finite=np.isfinite(d)&sea
    dn=np.zeros_like(d);dn[finite]=d[finite]
    channel=np.clip(cd/3.2,0,1)
    if name=='shallow_shelf':
        depth=np.where(sea,120+100*channel,0)
        cold=-1.25*np.exp(-dn/55)*(0.65+0.35*channel)
    elif name=='rift_trench':
        depth=np.where(sea,120+2050*channel**1.7,0)
        # A deep axial reservoir and two-layer exchange preserve the northern signal.
        cold=-4.4*np.exp(-dn/150)*(0.35+0.65*channel)
    elif name=='deep_strait':
        depth=np.where(sea,950+1050*channel,0)
        cold=-5.1*np.exp(-dn/210)*(0.60+0.40*channel)
    else: raise ValueError(name)
    cold=np.where(sea,cold,0)
    sst=base_sst+cold
    return sst,sea,depth,cold,d

# ---------------------------------------------------------------------------
# Temperature and wind.

def geometry_fields(land,ocean,elev):
    l3=np.concatenate([land,land,land],1)
    dl=distance_transform_edt(l3)[:,W:2*W]
    cont=np.clip(dl/30,0,1);cont=wrap_gauss(cont,1.5)
    ter=wrap_gauss(elev/1000,0.8)
    drow,dcol=np.gradient(ter)
    grad=np.hypot(drow,dcol)
    broad=wrap_gauss(land.astype(float),10,18)
    return dl,cont,ter,drow,dcol,grad,broad

def temperature(land,ocean,elev,sst,global_mean,tilt):
    dl,cont,ter,drow,dcol,grad,broad=geometry_fields(land,ocean,elev)
    _,ind=distance_transform_edt(~ocean,return_indices=True)
    near=sst[ind[0],ind[1]]
    coast=np.exp(-dl/7)
    T=26.3-.278*np.abs(LAT)-.00212*np.abs(LAT)**2-5.8*elev/1000*land
    T+=land*(-1.65*cont*(np.abs(LAT)/90)**1.35)
    T+=np.where(ocean,sst,near*coast*land)
    T+=global_mean-(T*area_w).sum()/area_w.sum()
    amp=(1.55+.151*np.abs(LAT))*(.70+.89*cont)
    amp*=np.where(elev>=2000,.87,1);amp=np.clip(amp,1.2,24)
    phase=np.where(LAT>=0,6,0)
    Tm=np.stack([T+amp*np.cos(2*np.pi*(m-phase)/12) for m in range(12)])
    return T,Tm,(dl,cont,ter,drow,dcol,grad,broad)

def wind_field(land,ocean,elev,geom,decl,sst,tilt,monsoon_strength=3.0):
    dl,cont,ter,drow,dcol,grad,broad=geom
    a=np.abs(LAT)
    trade=np.exp(-((a-16)/13)**2);west=np.exp(-((a-48)/15)**2);polar=np.exp(-((a-76)/11)**2)
    calm=.25+.75*np.tanh(a/5)
    u=(-1.25*trade+1.50*west-.72*polar)*calm
    v=-.52*np.tanh((LAT-decl)/7)*np.exp(-((LAT-decl)/26)**2)+.11*np.sign(LAT)*west-.07*np.sign(LAT)*polar
    # Use the seasonal phase itself, not sin(declination in degrees). The old
    # version weakened all monsoons by roughly a factor of 2–3.
    phase=decl/max(tilt,1e-6)
    seasonal=phase*np.sin(np.radians(LAT))
    pot=broad*seasonal
    py,px=np.gradient(pot);pe=px;pn=-py;pm=np.hypot(pe,pn)+.012
    gate=np.exp(-(a/50)**4)
    u+=monsoon_strength*gate*pe/pm;v+=monsoon_strength*gate*pn/pm
    cross=phase*np.exp(-((LAT-decl*.35)/22)**2)
    v+=.70*cross;u+=.30*np.sign(decl+1e-8)*cross
    # Orographic steering: uphill cross-barrier momentum is removed and partly
    # redirected along contours, letting valleys and straits channel winds.
    ge=dcol;gn=-drow;gm=np.hypot(ge,gn)+1e-8;ne=ge/gm;nn=gn/gm
    te=-nn;tn=ne
    barrier=np.clip(grad/.045,0,1)*np.clip((elev-180)/1300,0,1)
    barrier=wrap_gauss(barrier,.65)
    for _ in range(3):
        crossbar=u*ne+v*nn;uphill=np.maximum(crossbar,0);rem=.82*barrier*uphill
        u-=rem*ne;v-=rem*nn
        along=u*te+v*tn
        signa=np.where(np.abs(along)>.05,np.sign(along),np.sign(LAT+1e-6))
        u+=.55*rem*signa*te;v+=.55*rem*signa*tn
        u=wrap_gauss(u,.4);v=wrap_gauss(v,.4)
    return u,v

# ---------------------------------------------------------------------------
# Moisture model. Actual upstream paths are followed; cold-current air can carry
# fog/humidity but has reduced deep-convective rain efficiency at low latitudes.

def simulate(land,ocean,elev,sst,global_mean,tilt,target_precip,months=12,niter=38,
             monsoon_strength=3.0,subsidence_strength=.90,land_decay=.032):
    Tann,Tm,geom=temperature(land,ocean,elev,sst,global_mean,tilt)
    dl,cont,ter,drow,dcol,grad,broad=geom
    ridge=np.clip((elev-500)/2100,0,1)*np.clip(grad/.035,0,1)
    pyb,pxb=np.gradient(broad);pm=np.hypot(pxb,-pyb)+1e-8
    ine=pxb/pm;inn=-pyb/pm
    rains=[];winds=[];source_fields=[]
    for m in range(months):
        decl=tilt*np.sin(2*np.pi*(m-2)/12)
        u,v=wind_field(land,ocean,elev,geom,decl,sst,tilt,monsoon_strength)
        mag=np.hypot(u,v)+1e-6;ux=u/mag;vy=-v/mag
        step=np.clip(.84+.30*mag,.65,1.55)
        yy=np.arange(H)[:,None]-vy*step;xx=np.arange(W)[None,:]-ux*step
        Ts=Tm[m]
        evap=np.clip((Ts+12)/35,.02,1.15)**1.25
        # Cold marginal seas have much less evaporation than in v0.3/v0.4a.
        evap*=np.exp(.065*np.clip(sst,0,7))*np.exp(.16*np.clip(sst,-7,0))
        evap*=.65+.35*np.exp(-((LAT-decl*.58)/27)**2)
        ups=np.maximum(0,ux*dcol+v*(-drow));downs=np.maximum(0,-(ux*dcol+v*(-drow)))
        oro=np.clip(ups/.06,0,2.2)*(.30+1.10*ridge)
        du=np.gradient(u,axis=1);dvn=-np.gradient(v,axis=0)
        conv=np.clip(-(du+dvn)/.12,0,2.2)
        itcz=np.exp(-((LAT-decl*.62)/8.0)**2);storms=np.exp(-((np.abs(LAT)-50)/13)**2)
        warm=np.clip((Ts+7)/31,0,1)
        onshore=np.clip((u*ine+v*inn)/(.55+mag),0,1)*np.exp(-dl/5.5)
        coeff=(.0017+.050*itcz*warm+.010*storms+.073*oro+.028*conv+.050*onshore*warm)*land
        coeff*=np.clip((Ts+24)/42,.10,1.05)
        coeff/=1+2.3*np.clip(downs/.055,0,2.5)
        subs=np.exp(-((np.abs(LAT)-28)/8.0)**2)
        active=np.clip(1.8*conv+2.0*onshore+1.2*itcz,0,1)
        coeff*=1-subsidence_strength*subs*(.25+.75*cont)*(1-.85*active)
        summer=np.clip((decl/max(tilt,1e-6))*np.sign(LAT),0,1)
        westcoast=np.clip(ine,0,1)*np.exp(-dl/6.0)
        coeff*=1-.78*summer*westcoast*np.exp(-((np.abs(LAT)-35)/9)**2)
        stability=np.exp(-.30*np.maximum(-sst,0))
        coeff*=np.where(land,stability,1.0);coeff=np.clip(coeff,0,.28)
        q=evap*ocean+.006*evap*land+.018*itcz*warm*land
        src=np.zeros_like(q)
        for _ in range(niter):
            qup=sample(q,yy,xx);sup=sample(src,yy,xx)
            rain=qup*(1-np.exp(-coeff));qn=qup-rain
            qn=np.where(ocean,np.maximum(qn,evap),qn)
            qn*=np.where(land,1-land_decay*(.20+.80*cont),1)
            sn=np.where(ocean,1,sup*.985)
            qn+=.12*rain+.0008*warm*land*np.exp(-cont)+.0045*warm*itcz*land
            q=.89*qn+.11*q;src=.89*sn+.11*src
        qup=sample(q,yy,xx)
        rain=qup*(1-np.exp(-coeff))+land*(.0015+.007*itcz*warm)*qup
        rains.append(rain);winds.append((u,v));source_fields.append(src)
    raw=np.mean(rains,0)
    fac=target_precip/((raw*area_w*land).sum()/(area_w*land).sum())
    Pm=np.stack(rains)*fac
    P=np.clip(raw*fac,5,4500)
    P*=target_precip/((P*area_w*land).sum()/(area_w*land).sum())
    return {'Tann':Tann,'Tm':Tm,'P':P,'Pm':Pm,'winds':winds,
            'source':np.mean(source_fields,0),'geom':geom}

# ---------------------------------------------------------------------------
# Classification and diagnostics.
CODES=['RF','MO','SV','HD','CD','HS','CS','MS','MW','SW','TC','BC','TU','IC','AL']
LABELS={'RF':'赤道多雨林','MO':'熱帯・亜熱帯モンスーン','SV':'熱帯季節林・サバナ','HD':'高温砂漠','CD':'冷涼砂漠','HS':'高温ステップ','CS':'冷涼ステップ','MS':'夏季乾燥温帯','MW':'温暖湿潤・海洋性','SW':'冷涼湿潤','TC':'冷涼大陸性','BC':'亜寒帯林','TU':'ツンドラ','IC':'氷雪','AL':'高山帯'}
COL={'RF':'#005a32','MO':'#238b45','SV':'#78c679','HD':'#d7301f','CD':'#ef6548','HS':'#fdae61','CS':'#fee08b','MS':'#f6e84c','MW':'#3db7b3','SW':'#4f93c3','TC':'#8c6bb1','BC':'#54278f','TU':'#bdbdbd','IC':'#f7f7f7','AL':'#7f4f24'}
IDX={c:i for i,c in enumerate(CODES)}

def monthly_daylength_hours(latitude_deg, month_index):
    # Mid-month solar declination, sufficient for Thornthwaite day-length correction.
    doy=np.array([15,45,74,105,135,166,196,227,258,288,319,349],float)[month_index]
    dec=np.radians(23.44*np.sin(2*np.pi*(284+doy)/365.0))
    phi=np.radians(np.clip(latitude_deg,-89.5,89.5))
    x=np.clip(-np.tan(phi)*np.tan(dec),-1,1)
    return 24*np.arccos(x)/np.pi

def thornthwaite_pet(Tm):
    tp=np.maximum(Tm,0)
    I=np.sum((tp/5.0)**1.514,axis=0)
    a=6.75e-7*I**3-7.71e-5*I**2+1.792e-2*I+0.49239
    pet=[]
    days=np.array([31,28.25,31,30,31,30,31,31,30,31,30,31],float)
    for m in range(12):
        dl=monthly_daylength_hours(LAT,m)
        ratio=np.where(I>0,10*tp[m]/np.maximum(I,1e-8),0)
        pm=16*np.where(tp[m]>0,ratio**a,0)*(dl/12)*(days[m]/30)
        pet.append(np.nan_to_num(pm,nan=0,posinf=0,neginf=0))
    return np.stack(pet)

def moisture_regime(res,land):
    petm=thornthwaite_pet(res['Tm'])
    pet=petm.sum(0)
    ai=np.where(land,res['P']/np.maximum(pet,80),np.nan)
    # 0 hyperarid, 1 arid, 2 semiarid, 3 dry-subhumid, 4 humid.
    M=np.full((H,W),-1,np.int8)
    M[land&(ai<.05)]=0;M[land&(ai>=.05)&(ai<.20)]=1
    M[land&(ai>=.20)&(ai<.50)]=2;M[land&(ai>=.50)&(ai<.65)]=3
    M[land&(ai>=.65)]=4
    return M,ai,pet

def classify(res,land,elev):
    Tm=res['Tm'];Tann=res['Tann'];P=res['P'];Pm=res['Pm'];Tw=Tm.max(0);Tc=Tm.min(0);mg=(Tm>10).sum(0)
    K=np.full((H,W),-1,np.int16)
    # Polar thermal limits must precede aridity. Antarctica can be physically
    # hyperarid, but its biome climate is ice-cap/tundra, not a B-type desert.
    K[land&(Tw<0)]=IDX['IC']
    K[land&(Tw>=0)&(Tw<10)]=IDX['TU']
    K[land&(K<0)&(elev>=2800)]=IDX['AL']
    rem=land&(K<0)
    # Köppen-style seasonal dry threshold (annual precipitation in mm).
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
    rem=land&(K<0);K[rem&(Tc>0)&(Tann>=8)]=IDX['MW'];K[rem&(Tc>0)&(K<0)]=IDX['SW']
    rem=land&(K<0);K[rem&(mg>=4)]=IDX['TC'];K[rem]=IDX['BC']
    return K

def point(res,K,land,elev,lo,la):
    i,j=nearest_cell(land,lo,la)
    return {'lon':float(LON[i,j]),'lat':float(LAT[i,j]),'elev_m':float(elev[i,j]),'Tann_C':float(res['Tann'][i,j]),'Tcold_C':float(res['Tm'][:,i,j].min()),'Twarm_C':float(res['Tm'][:,i,j].max()),'P_mm':float(res['P'][i,j]),'class':CODES[int(K[i,j])]}

def polygon_mask(land,vertices):
    pts=[]
    for lo,la in vertices:
        x=(lo+180)/360*W-.5;y=(90-la)/180*H-.5
        pts.append([int(round(x)),int(round(y))])
    canvas=np.zeros((H,W),np.uint8)
    cv2.fillPoly(canvas,[np.asarray(pts,np.int32)],1)
    return land&(canvas>0)

def mask_stats(res,K,land,elev,m):
    w=area_w*m;ws=w.sum()
    cls={c:float((w*(K==IDX[c])).sum()/ws*100) for c in CODES}
    M,ai,pet=moisture_regime(res,land)
    moist_names=['極乾燥','乾燥','半乾燥','乾燥亜湿潤','湿潤']
    moist={moist_names[i]:float((w*(M==i)).sum()/ws*100) for i in range(5)}
    vals=ai[m]
    return {'Tann_C':float((res['Tann']*w).sum()/ws),'P_mm':float((res['P']*w).sum()/ws),
            'PET_mm':float((pet*w).sum()/ws),'AI_mean':float(np.nanmean(vals)),
            'arid_pct':sum(cls[c] for c in ['HD','CD','HS','CS']),
            'dry_moisture_pct':moist['極乾燥']+moist['乾燥']+moist['半乾燥'],
            'humid_pct':sum(cls[c] for c in ['RF','MO','MW','SW','TC','BC']),
            'moisture_pct':moist,'class_pct':cls}

def ellipse_mask(land,lo,la,rx,ry):
    dl=((LON-lo+180)%360)-180
    return land&((dl/rx)**2+((LAT-la)/ry)**2<=1)

def region_stats(res,K,land,elev,lo,la,rx,ry):
    m=ellipse_mask(land,lo,la,rx,ry);w=area_w*m;ws=w.sum()
    cls={c:float((w*(K==IDX[c])).sum()/ws*100) for c in CODES}
    return {'Tann_C':float((res['Tann']*w).sum()/ws),'P_mm':float((res['P']*w).sum()/ws),'arid_pct':sum(cls[c] for c in ['HD','CD','HS','CS']),'humid_pct':sum(cls[c] for c in ['RF','MO','MW','SW','TC','BC']),'class_pct':cls}

def plot_map(arr,land,title,path,cmap='YlGnBu',vmin=None,vmax=None,points=None,cbar=''):
    fig,ax=plt.subplots(figsize=(15,7.5),dpi=150)
    a=np.ma.masked_where(~land,arr)
    im=ax.imshow(a,extent=[-180,180,-90,90],origin='upper',cmap=cmap,vmin=vmin,vmax=vmax)
    ax.contour(lon,lat,land.astype(float),[.5],colors='.25',linewidths=.35)
    if points:
        for n,(lo,la) in points.items():
            ax.scatter([lo],[la],s=25,c='red',edgecolors='white');ax.text(lo+2,la+1,n,fontproperties=fpb,fontsize=8,bbox=dict(facecolor='white',alpha=.7,edgecolor='none'))
    ax.set_title(title,fontproperties=fpb,fontsize=16);ax.set_xlabel('経度',fontproperties=fp);ax.set_ylabel('緯度',fontproperties=fp);ax.grid(alpha=.2)
    cb=fig.colorbar(im,ax=ax,shrink=.8);cb.set_label(cbar,fontproperties=fp)
    fig.tight_layout();fig.savefig(path);plt.close(fig)

def plot_moisture(M,land,title,path,points=None,outline=None):
    colors=np.array([[112,36,22],[213,94,0],[244,165,73],[253,219,139],[43,140,190]],np.uint8)
    rgb=np.zeros((H,W,3),np.uint8);rgb[~land]=[84,110,181]
    for i in range(5):rgb[M==i]=colors[i]
    fig,ax=plt.subplots(figsize=(15,8.2),dpi=150)
    ax.imshow(rgb,extent=[-180,180,-90,90],origin='upper')
    if outline is not None:ax.contour(lon,lat,outline.astype(float),[.5],colors='magenta',linewidths=1.4)
    if points:
        for n,(lo,la) in points.items():
            ax.scatter([lo],[la],s=24,c='white',edgecolors='black');ax.text(lo+2,la+1,n,fontproperties=fpb,fontsize=7)
    ax.set_title(title,fontproperties=fpb,fontsize=16);ax.set_xlabel('経度',fontproperties=fp);ax.set_ylabel('緯度',fontproperties=fp);ax.grid(alpha=.2)
    names=['極乾燥 AI<0.05','乾燥 0.05–0.20','半乾燥 0.20–0.50','乾燥亜湿潤 0.50–0.65','湿潤 AI≥0.65']
    handles=[Patch(facecolor=colors[i]/255,label=names[i]) for i in range(5)]
    fig.legend(handles=handles,loc='lower center',ncol=5,prop=fp,fontsize=8,frameon=False,bbox_to_anchor=(.5,.02))
    fig.subplots_adjust(bottom=.13);fig.savefig(path,bbox_inches='tight');plt.close(fig)

def plot_class(K,land,title,path,points=None):
    rgba=np.zeros((H,W,3),np.uint8);rgba[~land]=[84,110,181]
    for c in CODES:
        h=COL[c].lstrip('#');rgba[K==IDX[c]]=[int(h[i:i+2],16) for i in (0,2,4)]
    fig,ax=plt.subplots(figsize=(15,8.5),dpi=150)
    ax.imshow(rgba,extent=[-180,180,-90,90],origin='upper')
    if points:
        for n,(lo,la) in points.items():
            ax.scatter([lo],[la],s=24,c='white',edgecolors='black');ax.text(lo+2,la+1,n,fontproperties=fpb,fontsize=7)
    ax.set_title(title,fontproperties=fpb,fontsize=16);ax.set_xlabel('経度',fontproperties=fp);ax.set_ylabel('緯度',fontproperties=fp);ax.grid(alpha=.2)
    handles=[Patch(facecolor=COL[c],label=f'{c} {LABELS[c]}') for c in CODES if np.any(K==IDX[c])]
    fig.legend(handles=handles,loc='lower center',ncol=5,prop=fp,fontsize=8,frameon=False,bbox_to_anchor=(.5,.01))
    fig.subplots_adjust(bottom=.16);fig.savefig(path,bbox_inches='tight');plt.close(fig)

# ---------------------------------------------------------------------------
# 1) Earth benchmark.
earth_cfg=CONFIG['earth_benchmark']
shukkai_cfg=CONFIG['shukkai']

eland,eocean,eelev,ergb=earth_geography()
eue,evn,esst=currents(eland,eocean)
earth=simulate(
    eland,eocean,eelev,esst,
    earth_cfg['global_mean_c'],earth_cfg['axial_tilt_deg'],earth_cfg['target_land_precip_mm'],
    niter=earth_cfg['iterations'],
)
eK=classify(earth,eland,eelev)
eM,eAI,ePET=moisture_regime(earth,eland)
refs={
 'サハラ':(13,23,'arid'),'アラビア':(45,24,'arid'),'華南・華中':(115,30,'humid'),'米国南東部':(-84,30,'humid'),
 'アタカマ':(-69,-23,'arid'),'ナミブ':(15,-23,'arid'),'アマゾン':(-60,-3,'tropical_wet'),'コンゴ':(23,0,'tropical_wet'),
 'インド中部':(78,22,'monsoon'),'西欧':(5,50,'temperate_humid'),'中央アジア':(70,43,'arid'),
 '東パタゴニア':(-68,-45,'arid'),'西チリ':(-73,-45,'humid'),'豪州内陸':(135,-25,'arid'),'日本':(138,36,'humid'),'カリフォルニア':(-120,35,'seasonal')}
epoints={k:(v[0],v[1]) for k,v in refs.items()}
evals={k:point(earth,eK,eland,eelev,v[0],v[1])|{'expected':v[2]} for k,v in refs.items()}
# broad pass/fail scoring
for k,v in evals.items():
    exp=v['expected'];c=v['class'];p=v['P_mm']
    if exp=='arid':ok=c in ['HD','CD','HS','CS']
    elif exp in ['humid','temperate_humid']:ok=(c not in ['HD','CD','HS','CS']) and p>550
    elif exp=='tropical_wet':ok=c in ['RF','MO'] and p>1100
    elif exp=='monsoon':ok=p>750 and c not in ['HD','CD','HS','CS']
    else:
        i,j=nearest_cell(eland,refs[k][0],refs[k][1]);pm=earth['Pm'][:,i,j]
        ok=pm[[11,0,1]].mean()>1.4*pm[[5,6,7]].mean()
    v['pass']=bool(ok)
score=sum(v['pass'] for v in evals.values())/len(evals)
plot_map(earth['P'],eland,'地球地形ベンチマーク：同一モデルの年降水量',f'{OUT}/01_地球ベンチマーク_降水.png',vmin=0,vmax=2400,points=epoints,cbar='mm/年')
plot_class(eK,eland,f'地球地形ベンチマーク：熱・生態気候圏（広域一致率 {score*100:.0f}%）',f'{OUT}/02_地球ベンチマーク_気候圏.png',epoints)
plot_moisture(eM,eland,'地球地形ベンチマーク：水分環境（P/PET）',f'{OUT}/03_地球ベンチマーク_水分環境.png',epoints)

# ---------------------------------------------------------------------------
# 2) Shukkai, corrected Shanteriya and three bathymetry hypotheses.
sland,socean,selev,sbase=shukkai_geography()
# Keep v0.3 basin currents, but apply physically distinct Deladua marginal-sea hypotheses.
scenarios={};sKs={};bath={}
for name in shukkai_cfg['bathymetry_scenarios']:
    ss,sea,depth,cold,dist=bathy_scenario(sbase,socean,name)
    r=simulate(
        sland,socean,selev,ss,
        shukkai_cfg['global_mean_c'],shukkai_cfg['axial_tilt_deg'],shukkai_cfg['target_land_precip_mm'],
        niter=shukkai_cfg['iterations'],
    )
    k=classify(r,sland,selev)
    scenarios[name]=r;sKs[name]=k;bath[name]=(ss,sea,depth,cold,dist)

will_vertices=[(-140,31),(-133,34),(-123,33),(-113,31),(-103,28),(-102,20),(-109,13),(-121,11),(-134,14),(-141,22)]
will_region=polygon_mask(sland,will_vertices)
regions={
 'ウィル中核':(-120.4,22.1,8,6),
 # Main Shanteriya is the eastern coastal state, not the western protectorate/Inon.
 'シャンテリャ本体':(-32.0,29.0,9,8),
 'イノン・保護領周辺':(-81.0,47.0,11,8),
 'デーレ中核':(-70.0,17.0,14,10),
}
stats={}
for rn,(lo,la,rx,ry) in regions.items():
    stats[rn]={}
    for n in scenarios:
        stats[rn][n]=region_stats(scenarios[n],sKs[n],sland,selev,lo,la,rx,ry)
        stats[rn][n]['point']=point(scenarios[n],sKs[n],sland,selev,lo,la)
stats['ウィル地域ポリゴン']={}
for n in scenarios:
    stats['ウィル地域ポリゴン'][n]=mask_stats(scenarios[n],sKs[n],sland,selev,will_region)
    stats['ウィル地域ポリゴン'][n]['point']=point(scenarios[n],sKs[n],sland,selev,-120.4,22.1)

spoints={k:(v[0],v[1]) for k,v in regions.items()}
for n,jp in [('shallow_shelf','全面浅海'),('rift_trench','浅棚＋中央リフト海溝'),('deep_strait','全面深い狭海')]:
    plot_map(scenarios[n]['P'],sland,f'出界 v0.4c：年降水量／{jp}',f'{OUT}/出界_降水_{n}.png',vmin=0,vmax=2200,points=spoints,cbar='mm/年')
    plot_class(sKs[n],sland,f'出界 v0.5：熱・生態気候圏／{jp}',f'{OUT}/出界_気候圏_{n}.png',spoints)
    sm,sai,spet=moisture_regime(scenarios[n],sland)
    plot_moisture(sm,sland,f'出界 v0.5：水分環境／{jp}',f'{OUT}/出界_水分環境_{n}.png',spoints,will_region)
# Bathymetry/cold transport diagnostic for rift hypothesis.
ss,sea,depth,cold,dist=bath['rift_trench']
fig,axs=plt.subplots(1,3,figsize=(17,6),dpi=150)
for ax,a,title,cmap,vmin,vmax in [
    (axs[0],np.ma.masked_where(~sea,depth),'逆算案：推定水深 m','terrain',0,2200),
    (axs[1],np.ma.masked_where(~sea,cold),'北方冷水によるSST偏差 ℃','coolwarm',-5,0),
    (axs[2],np.ma.masked_where(~sea,dist),'北方出口からの海路距離（格子）','viridis',0,np.nanpercentile(dist[np.isfinite(dist)],95))]:
    im=ax.imshow(a,extent=[-180,180,-90,90],origin='upper',cmap=cmap,vmin=vmin,vmax=vmax)
    ax.contour(lon,lat,sland.astype(float),[.5],colors='.2',linewidths=.4);ax.set_xlim(-135,-45);ax.set_ylim(20,76);ax.set_title(title,fontproperties=fpb);ax.grid(alpha=.2);fig.colorbar(im,ax=ax,shrink=.75)
fig.suptitle('デラドゥア狭海：気候から逆算した「浅棚＋中央リフト海溝」仮説',fontproperties=fpb,fontsize=16)
fig.tight_layout();fig.savefig(f'{OUT}/03_デラドゥア狭海_逆算海底地形.png');plt.close(fig)

# Side-by-side regional crops for Will and Shanteriya.
def crop_comparison(center,name):
    lo,la=center
    fig,axs=plt.subplots(2,3,figsize=(15,8),dpi=150,sharex=True,sharey=True)
    for col,(n,jp) in enumerate([('shallow_shelf','全面浅海'),('rift_trench','中央海溝'),('deep_strait','全面深海')]):
        p=np.ma.masked_where(~sland,scenarios[n]['P']);axs[0,col].imshow(p,extent=[-180,180,-90,90],origin='upper',cmap='YlGnBu',vmin=0,vmax=1600)
        rgba=np.zeros((H,W,3),np.uint8);rgba[~sland]=[84,110,181]
        K=sKs[n]
        for c in CODES:
            h=COL[c].lstrip('#');rgba[K==IDX[c]]=[int(h[i:i+2],16) for i in (0,2,4)]
        axs[1,col].imshow(rgba,extent=[-180,180,-90,90],origin='upper')
        for ax in axs[:,col]:
            ax.contour(lon,lat,sland.astype(float),[.5],colors='.25',linewidths=.3);ax.scatter([lo],[la],s=25,c='red',edgecolors='white');ax.set_xlim(lo-25,lo+25);ax.set_ylim(la-18,la+18);ax.grid(alpha=.2)
        axs[0,col].set_title(jp,fontproperties=fpb)
    axs[0,0].set_ylabel('年降水量',fontproperties=fpb);axs[1,0].set_ylabel('気候圏',fontproperties=fpb)
    fig.suptitle(f'{name}：デラドゥア狭海の海底仮説による感度',fontproperties=fpb,fontsize=16)
    fig.tight_layout();fig.savefig(f'{OUT}/04_{name}_海底仮説比較.png');plt.close(fig)
crop_comparison((-120.4,22.1),'ウィル')
crop_comparison((-32,29),'シャンテリャ本体')

summary={'model':CONFIG['model'],'provenance':CONFIG['provenance'],'earth_benchmark':{'score':score,'points':evals,'notes':['Earth land mask/elevation: archived v0.6 derived geography','Reference labels are broad regional expectations, not a pixelwise observational score']},'shukkai':{'regions':stats,'bathymetry_hypotheses':{'shallow_shelf':'全域120–220m程度。季節変動は大きいが、冷水の年越し能力は弱い。','rift_trench':'沿岸棚120m前後＋中央軸最大約2200m。北方冷水を深部に保持し、二層交換を成立させる。','deep_strait':'全域約1–2km。冷流は最強だが、広い深海を地質的に説明する負担が大きい。'},'coordinate_correction':'シャンテリャ本体は東岸の約32°W・29°Nを暫定中心。保護領／イノン（約81°W・47°N）とは分離。'}}
with open(f'{OUT}/診断値_v04c.json','w',encoding='utf-8') as f:json.dump(summary,f,ensure_ascii=False,indent=2)
with open(f'{OUT}/診断要約_v04c.txt','w',encoding='utf-8') as f:
    f.write(f'地球ベンチマーク広域一致率: {score*100:.1f}% ({sum(v["pass"] for v in evals.values())}/{len(evals)})\n\n')
    for n,v in evals.items():f.write(f'{n}: 期待={v["expected"]}, 予測={v["class"]}, P={v["P_mm"]:.0f}mm, T={v["Tann_C"]:.1f}℃, {"OK" if v["pass"] else "MISS"}\n')
    f.write('\n出界地域診断\n')
    for rn,r in stats.items():
        f.write('\n'+rn+'\n')
        for sc,v in r.items():f.write(f'  {sc}: P={v["P_mm"]:.0f}mm, T={v["Tann_C"]:.1f}℃, 乾燥帯={v["arid_pct"]:.1f}%, 地点={v["point"]["class"]}\n')
np.savez_compressed(f'{OUT}/climate_model_v05.npz',earth_land=eland,earth_elev=eelev,earth_P=earth['P'],earth_K=eK,earth_M=eM,earth_AI=eAI,shukkai_land=sland,shukkai_elev=selev,**{f'P_{k}':v['P'] for k,v in scenarios.items()},**{f'K_{k}':sKs[k] for k in sKs},deladua_sea=sea,deladua_depth=depth,deladua_cold=cold,lat=lat,lon=lon)
zip_path=PROJECT_ROOT/CONFIG['paths']['archive']
zip_path.parent.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
    for fn in os.listdir(OUT):z.write(os.path.join(OUT,fn),arcname=fn)
    z.write(SCRIPT_PATH,arcname='simulate_climate_v05.py')
print(json.dumps(summary,ensure_ascii=False,indent=2))
print(zip_path)
