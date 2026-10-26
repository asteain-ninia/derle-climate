import math

# ---- Reimplementation of WorldSmith 'Calculations' C127-C135 (identical in 5.00 and 8.00)
SIGMA_CGS = 0.000056703          # C127  erg cm^-2 s^-1 K^-4
LSUN_SHEET = 3.846e33            # C128  erg/s  <- sheet's solar luminosity
AU_CM_SHEET = 1.496e13           # C129  cm     <- sheet's AU
TAU_EARTH = 0.5841               # C130 multiplier (greenhouse=1.0 -> Earth)
FUDGE = 0.9                      # C134  T^4 / 0.9

def worldsmith_T(L_rel, a_au, albedo, greenhouse, lsun=LSUN_SHEET, au=AU_CM_SHEET):
    L = lsun * L_rel                                    # C128
    d = au * a_au                                       # C129
    tau = greenhouse * TAU_EARTH                        # C130
    X = math.sqrt((1 - albedo) * L / (16 * math.pi * SIGMA_CGS))   # C131
    T_eq = math.sqrt(X) * (1 / math.sqrt(d))            # C132
    T4 = (T_eq ** 4) * (1 + 3 * tau / 4)                # C133
    T4 /= FUDGE                                         # C134
    return T_eq, T4 ** 0.25                             # raw (unrounded) surface T

# ---- Derle as entered in WorldSmith 5.00
M = 1.0653
L_rel = M ** 4          # 恒星!C10 mass-luminosity, M<2 branch
A = 1.012 * 0.29        # 惑星!C21
a = 1.225               # 惑星!C31
G = 1.2                 # 惑星!C22

T_eq, T_raw = worldsmith_T(L_rel, a, A, G)
print(f"L = {L_rel:.9f} Lsun")
print(f"T_eq  = {T_eq:.4f} K   (sheet C132 = 245.8966)")
print(f"T_raw = {T_raw:.4f} K  (sheet C134^0.25, before ROUND)")
print(f"  sheet displays: ROUND -> {round(T_raw):.0f} K, minus 273 -> {round(T_raw)-273:.0f} C")
print(f"  true celsius  : {T_raw - 273.15:.3f} C")
print()

# ---- Rounding-artifact decomposition
print("--- how '8 C' is manufactured ---")
print(f"  raw model output        : {T_raw-273.15:+.3f} C")
print(f"  + ROUND(K) to integer   : {round(T_raw)-273.15 - (T_raw-273.15):+.3f} C")
print(f"  + using 273 not 273.15  : {+0.15:+.3f} C")
print(f"  = displayed             : {round(T_raw)-273:+.1f} C")
print()

# ---- Sanity: does the engine reproduce Earth?
Te, Tr = worldsmith_T(1.0, 1.0, 0.29, 1.0)
print(f"Earth check: T_eq={Te:.3f} K, T_surf={Tr:.3f} K -> ROUND {round(Tr):.0f} K, {round(Tr)-273:.0f} C")
print()

# ---- Sensitivity: greenhouse knob
print("--- greenhouse knob (all else as entered) ---")
for g in (1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3):
    _, t = worldsmith_T(L_rel, a, A, g)
    print(f"  greenhouse={g:.2f} x Earth -> {t:.2f} K = {t-273.15:+.2f} C   (displayed {round(t)-273:+.0f} C)")
print()

# ---- Modern IAU solar luminosity 3.828e26 W and IAU AU
print("--- with IAU-2015 nominal Lsun (3.828e26 W) instead of sheet's 3.846e26 ---")
_, t_iau = worldsmith_T(L_rel, a, A, G, lsun=3.828e33, au=1.495978707e13)
print(f"  T_surf = {t_iau:.3f} K = {t_iau-273.15:+.3f} C  (displayed {round(t_iau)-273:+.0f} C)")
print()

# ---- Instellation actually implied
def flux(L_rel, a_au, lsun_W, au_m):
    return lsun_W * L_rel / (4 * math.pi * (au_m * a_au) ** 2)

f_sheet = flux(L_rel, a, 3.846e26, 1.496e11)
f_iau   = flux(L_rel, a, 3.828e26, 1.495978707e11)
print("--- instellation ---")
print(f"  sheet-internal constants : {f_sheet:.1f} W/m^2")
print(f"  IAU constants (repo used): {f_iau:.1f} W/m^2   <- run_shukkai_spinup.py uses 1168.2")
print(f"  Earth for reference      : {flux(1.0,1.0,3.828e26,1.495978707e11):.1f} W/m^2")
print(f"  ratio to Earth           : {f_iau/flux(1.0,1.0,3.828e26,1.495978707e11):.4f}")
print()

# ---- What greenhouse / albedo would be needed to actually hit 8.00 C
print("--- what it takes to genuinely reach 8.00 C (281.15 K) ---")
lo, hi = 1.0, 2.0
for _ in range(200):
    mid = (lo + hi) / 2
    _, t = worldsmith_T(L_rel, a, A, mid)
    if t < 281.15: lo = mid
    else: hi = mid
print(f"  greenhouse needed = {lo:.4f} x Earth (entered: 1.2)")
lo, hi = 0.0, 0.5
for _ in range(200):
    mid = (lo + hi) / 2
    _, t = worldsmith_T(L_rel, a, mid, G)
    if t > 281.15: lo = mid
    else: hi = mid
print(f"  albedo needed     = {lo:.4f} (entered: {A:.5f})")
