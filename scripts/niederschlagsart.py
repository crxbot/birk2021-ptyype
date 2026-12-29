#!/usr/bin/env python3
"""
Niederschlagsart aus ICON-D2-RUC nach Birk et al. (2021, Wea. Forecasting 36, 425-438)
("Modified Bourgouin").

Dieses Skript laedt NICHTS mehr herunter. Der Download passiert im Workflow
(.github/workflows/niederschlagsart.yml) in den Cache-Ordner. Hier nur:
  1. GRIB2-Dateien aus dem Cache lesen
  2. Algorithmus auf dem ORIGINAL-Dreiecksgitter (Spalte fuer Spalte, vektorisiert)
  3. Regridding mit CLAT/CLON auf ein regelmaessiges Lat/Lon-Gitter
  4. Speichern als niederschlagsart.nc
     und als fog.nc (eigene Nebelberechnung: 45=Nebel oder Reifnebel, 0=kein Nebel)

Erwartetes Cache-Layout (--cache, Standard icon_cache):
  invariant/CLAT/L0.grib2   invariant/CLON/L0.grib2   invariant/HHL/L1.grib2 ... L66.grib2
  <YYYYMMDDHH>/T/L<lev>_s<step>.grib2     (3D: T, P, QV, je Modellebene)
  <YYYYMMDDHH>/T_2M/L0_s<step>.grib2      (2D: T_2M, QV_2M, PS, RELHUM_2M, U_10M, V_10M)
  <YYYYMMDDHH>/QC/L65_s<step>.grib2      (Nebel: QC, CLC nur Modellebene 65)

Wichtig: Der Algorithmus ist nichtlinear. Deshalb wird ZUERST gerechnet und DANACH regriddet.

Aufruf:
  python scripts/niederschlagsart.py --print-levels            (benoetigte Ebenen aus HHL, fuer den Workflow)
  python scripts/niederschlagsart.py --run 2026120912 --steps 0,1,2
"""
import argparse
import datetime as dt
import re
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------------------------
# Einstellungen
# ----------------------------------------------------------------------------------------------
G = 9.81
T0 = 273.15
NLAYERS = 10               # max. Anzahl abwechselnd warmer/kalter Schichten pro Spalte
RH_ICE_MIN = 0.75          # Schwelle fuer "saturierte" Schicht (Birk, Abschn. 3e)
MIN_CLOUD_DEPTH = 1000.0   # m, Mindestdicke Niederschlagsschicht
MAX_DRY_GAP = 1500.0       # m, Sublimationsschicht
NHALF = 66                 # ICON-D2: 65 Modellebenen = 66 Halbebenen (HHL)
FOG_LEVEL = 65             # unterste Modellebene (QC, CLC fuer den Nebel)

# ----------------------------------------------------------------------------------------------
# Cache lesen
# ----------------------------------------------------------------------------------------------
def norm_run(r):
    """'2026120912' oder '2026-12-09T12:00' -> '2026120912'"""
    digits = re.sub(r"\D", "", r)
    if len(digits) < 10:
        raise ValueError(f"Lauf '{r}' nicht erkannt (erwartet YYYYMMDDHH)")
    return digits[:10]


def field_path(cache, run, var, step, level=0):
    return Path(cache) / run / var / f"L{level}_s{step}.grib2"


def inv_path(cache, var, level=0):
    return Path(cache) / "invariant" / var / f"L{level}.grib2"


def read_grib(path):
    """Liest die Werte der ersten GRIB-Nachricht."""
    from eccodes import codes_get_values, codes_new_from_message, codes_release, codes_set
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} fehlt - Download im Workflow pruefen")
    data = path.read_bytes()
    i = data.find(b"GRIB")
    if i < 0:
        raise RuntimeError(f"{path} ist kein GRIB (Anfang: {data[:8]!r}); Format pruefen.")
    gid = codes_new_from_message(data[i:])
    if gid is None:
        raise RuntimeError(f"ecCodes konnte {path} nicht dekodieren (Groesse {len(data)} Bytes).")
    codes_set(gid, "missingValue", 1.0e30)            # Bitmap-Luecken eindeutig markieren (Standard waere 9999!)
    vals = codes_get_values(gid).astype(np.float32)
    codes_release(gid)
    vals[vals >= 1.0e29] = np.nan
    return vals


def stack_3d(cache, run, var, step, levels):
    return np.stack([read_grib(field_path(cache, run, var, step, k)) for k in levels], axis=0)


def levels_from_hhl(cache, top_m):
    """Benutzte Modellebenen (unterste zuerst) aus HHL. Rueckgabe (levels, hhl, k_top, mins)."""
    hhl = np.stack([read_grib(inv_path(cache, "HHL", k)) for k in range(1, NHALF + 1)], axis=0)
    nfull = hhl.shape[0] - 1
    mins = np.nanmin(hhl, axis=1)
    k_top = int(max([k for k in range(1, nfull + 1) if mins[k - 1] >= top_m] or [1]))
    levels = list(range(nfull, k_top - 1, -1))
    return levels, hhl, k_top, mins


# ----------------------------------------------------------------------------------------------
# Thermodynamik
# ----------------------------------------------------------------------------------------------
def es_water(t_c):
    return 6.112 * np.exp(17.62 * t_c / (243.12 + t_c))


def es_ice(t_c):
    return 6.112 * np.exp(22.46 * t_c / (272.62 + t_c))


def vapor_pressure(qv, p_hpa):
    return qv * p_hpa / (0.622 + 0.378 * qv)


def wet_bulb(t_c, p_hpa, e_hpa, iters=12):
    """Feuchtkugeltemperatur (Newton-Verfahren, psychrometrische Gleichung), vektorisiert, in degC."""
    tw = t_c - 1.0
    for _ in range(iters):
        es = es_water(tw)
        gam = 6.6e-4 * (1.0 + 1.15e-3 * tw)
        f = es - gam * p_hpa * (t_c - tw) - e_hpa
        des = es * 17.62 * 243.12 / (243.12 + tw) ** 2
        df = des + gam * p_hpa
        tw = tw - f / df
    return np.minimum(tw, t_c)


# ----------------------------------------------------------------------------------------------
# Birk-Algorithmus (vektorisiert ueber Spalten; Achse 1 = Hoehe, Index 0 = Boden, aufsteigend)
# ----------------------------------------------------------------------------------------------
def layer_energies(tw, z):
    """Vorzeichenbehaftete Energie (J/kg) jeder abwechselnd warmen/kalten Schicht, vom Boden aus gezaehlt.
    Nulldurchgaenge werden linear interpoliert."""
    n, m = tw.shape
    E = np.zeros((n, NLAYERS))
    layer = np.zeros(n, dtype=int)
    rows = np.arange(n)
    for i in range(m - 1):
        a, b = tw[:, i], tw[:, i + 1]
        dz = z[:, i + 1] - z[:, i]
        cross = (a > 0) != (b > 0)
        denom = np.where(cross, a - b, 1.0)
        f = np.where(cross, a / denom, 1.0)
        part1 = np.where(cross, a * f * dz / 2.0, (a + b) * dz / 2.0)
        part2 = np.where(cross, b * (1.0 - f) * dz / 2.0, 0.0)
        E[rows, layer] += part1
        layer = np.minimum(layer + cross, NLAYERS - 1)
        E[rows, layer] += part2
    return E * (G / T0)


def prob_ice(t_c, rhice, z):
    """ProbIce (Birk Gl. 2) mit Niederschlagsschicht > 1 km, RHice > 75 %, Sublimationsregel > 1500 m.
    Rueckgabe NaN, wenn es keine Niederschlagsschicht gibt."""
    n, m = t_c.shape
    moist = rhice > RH_ICE_MIN
    cand = np.full(n, np.nan)
    in_run = np.zeros(n, bool)
    run_start = np.zeros(n)
    run_min = np.full(n, np.inf)
    dry_start = z[:, 0].copy()
    blocked = np.zeros(n, bool)                     # grosse Trockenschicht weiter unten

    def close(mask, z_end):
        nonlocal cand, dry_start, blocked
        depth = z_end - run_start
        gap = run_start - dry_start
        blocked = blocked | (mask & (gap > MAX_DRY_GAP))   # gilt auch fuer alles darueber
        ok = mask & (depth > MIN_CLOUD_DEPTH) & ~blocked
        cand = np.where(ok, run_min, cand)          # hoechste gueltige Schicht gewinnt
        dry_start = np.where(mask, z_end, dry_start)

    for i in range(m):
        mi = moist[:, i]
        starting = mi & ~in_run
        run_start = np.where(starting, z[:, i], run_start)
        run_min = np.where(starting, t_c[:, i], np.where(mi, np.minimum(run_min, t_c[:, i]), run_min))
        ending = ~mi & in_run
        close(ending, z[:, i - 1] if i > 0 else z[:, 0])
        in_run = mi
    close(in_run, z[:, -1])

    T = cand
    poly = -0.065 * T**4 - 3.1544 * T**3 - 56.414 * T**2 - 449.6 * T - 1308.0
    pi = np.where(T <= -15, 100.0, np.where(T >= -7, 0.0, poly))
    return np.where(np.isnan(T), np.nan, np.clip(pi, 0, 100))


def birk_probabilities(tw, t_c, rhice, z):
    """Alle Wahrscheinlichkeiten (0-100) + Praediktoren fuer einen Block von Spalten."""
    E = layer_energies(tw, z)
    sfc_warm = tw[:, 0] > 0

    me_total = np.clip(E, 0, None).sum(1)
    # kalte Bodenschicht
    re0 = -E[:, 0]
    me_aloft_cold = np.clip(E[:, 1:], 0, None).sum(1)
    # warme Bodenschicht: erhoehte Kaltschicht = Schicht 1, Warmschichten darueber ab Schicht 2
    re_el = -E[:, 1]
    me_aloft_warm = np.clip(E[:, 2:], 0, None).sum(1)

    me_aloft = np.where(sfc_warm, me_aloft_warm, me_aloft_cold)
    re_fz = np.where(sfc_warm, np.where(me_aloft > 0, re_el, 0.0), re0)    # RE fuer FZRA/RA
    re_pl = np.where(sfc_warm, re_el, re0)                                  # RE fuer PL
    me_fz = np.where(me_aloft > 0, me_aloft, me_total)                      # ME fuer FZRA/RA
    re_fz, re_pl = np.clip(re_fz, 0, None), np.clip(re_pl, 0, None)

    pice = prob_ice(t_c, rhice, z)

    # Schnee (Gl. 9)
    sn_i = np.clip(1540.0 * np.exp(-0.29 * me_total), 0, 100)
    sn = pice / 100.0 * sn_i

    # Eiskoerner (Gl. 8), nur wenn Schmelzenergie in der Hoehe vorhanden
    with np.errstate(invalid="ignore", divide="ignore"):
        pl_i = 2.3 * re_pl - 42.0 * np.log(np.where(me_aloft > 0, me_aloft, 0.0) + 1.0) + 3.0
    pl_i = np.where(me_aloft > 0, np.clip(pl_i, 0, 100), 0.0)
    pl = pice / 100.0 * pl_i

    # Gefrierender Regen / Regen (Gl. 7)
    fz_i = np.clip(-2.1 * re_fz + 0.2 * me_fz + 458.0, 0, 100)
    fz_i = np.where(me_fz < 5.0, fz_i * 0.2 * me_fz, fz_i)
    fz = np.clip((100.0 - pice) + pice / 100.0 * fz_i, 0, 100)

    ra = np.where(sfc_warm, fz, 0.0)
    fzra = np.where(sfc_warm, 0.0, fz)
    ra = np.where(np.isnan(pice), np.nan, ra)
    fzra = np.where(np.isnan(pice), np.nan, fzra)

    return dict(prob_rain=ra, prob_snow=sn, prob_fzra=fzra, prob_pl=pl,
                prob_ice=pice, me_total=me_total, me_aloft=me_aloft, re=np.clip(re_pl, 0, None),
                tw_sfc=tw[:, 0])


def compute_ptype(t_c, p_hpa, qv, z, chunk=60000):
    n = t_c.shape[0]
    out = None
    for s in range(0, n, chunk):
        sl = slice(s, min(s + chunk, n))
        t, p, q, zz = (a[sl].astype(np.float64) for a in (t_c, p_hpa, qv, z))
        e = vapor_pressure(q, p)
        tw = wet_bulb(t, p, e)
        rhice = e / es_ice(t)
        res = birk_probabilities(tw, t, rhice, zz)
        if out is None:
            out = {k: np.empty(n, np.float32) for k in res}
        for k, v in res.items():
            out[k][sl] = v
    return out


# ----------------------------------------------------------------------------------------------
# Nebel (inkl. Reifnebel)
# ----------------------------------------------------------------------------------------------
def berechne_nebel(qc_65, clc_65, rh_2m, u_10m, v_10m, mit_sichtweite=True):
    """Rueckgabe je Zelle: 0 = kein Nebel, 45 = Nebel (auch Reifnebel)."""
    # 1. Wind & Sichtweite berechnen
    wind = np.sqrt(u_10m**2 + v_10m**2)
    lwc = qc_65 * 1225.0  # Umrechnung kg/kg in g/m3
    # Die Kunkel-Formel liefert km, deshalb * 1000 -> Meter
    with np.errstate(invalid="ignore", divide="ignore"):
        sichtweite = np.where(
            lwc > 1e-5,
            3.912 / (144.7 * (lwc ** 0.88)) * 1000.0,
            10000.0,
        )

    # 2. Nebel-Bedingung pruefen
    ist_nebel = (
        (qc_65 > 1e-7) &
        (clc_65 > 50.0) &
        (rh_2m >= 93.0) &
        (wind < 5.0)
    )
    if mit_sichtweite:
        ist_nebel &= sichtweite < 1000.0

    # 3. Ergebnis-Code
    return np.where(ist_nebel, 45, 0)


# ----------------------------------------------------------------------------------------------
# Regridding Dreiecksgitter -> Lat/Lon (CLAT/CLON), Gewichte werden einmal berechnet
# ----------------------------------------------------------------------------------------------
class Regridder:
    def __init__(self, clat, clon, res=0.02, k=3, max_dist_km=5.0):
        from scipy.spatial import cKDTree
        clat, clon = np.asarray(clat, np.float64), np.asarray(clon, np.float64)
        if np.nanmax(np.abs(clat)) <= 3.2:                    # Bogenmass -> Grad
            clat, clon = np.degrees(clat), np.degrees(clon)
        self.lat = np.arange(np.floor(clat.min() / res) * res, clat.max() + res, res)
        self.lon = np.arange(np.floor(clon.min() / res) * res, clon.max() + res, res)
        glon, glat = np.meshgrid(self.lon, self.lat)
        R = 6371.0
        src = self._xyz(clat, clon) * R
        dst = self._xyz(glat.ravel(), glon.ravel()) * R
        d, idx = cKDTree(src).query(dst, k=k)
        w = 1.0 / np.maximum(d, 1e-3) ** 2
        w /= w.sum(1, keepdims=True)
        self.idx, self.w = idx, w.astype(np.float32)
        self.mask = d[:, 0] > max_dist_km
        self.shape = glat.shape

    @staticmethod
    def _xyz(lat, lon):
        la, lo = np.radians(lat), np.radians(lon)
        return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])

    def __call__(self, field, nearest=False):
        if nearest:
            out = field[self.idx[:, 0]].astype(np.float32)
        else:
            out = (field[self.idx] * self.w).sum(1)
        out = np.where(self.mask, np.nan, out).astype(np.float32)
        return out.reshape(self.shape)


# ----------------------------------------------------------------------------------------------
# Hauptprogramm
# ----------------------------------------------------------------------------------------------
_CTX = {}      # wird in main() gesetzt; Kindprozesse erben es per fork


def process_step(step):
    """Ein Vorhersageschritt komplett: GRIB lesen -> Birk-Algorithmus -> Regridding.
    Rueckgabe (step, {feld: 2D-Array auf Lat/Lon-Gitter})."""
    c = _CTX
    cache, run, levels, rg = c["cache"], c["run"], c["levels"], c["rg"]
    t = stack_3d(cache, run, "T", step, levels)
    p = stack_3d(cache, run, "P", step, levels)
    q = stack_3d(cache, run, "QV", step, levels)
    t2 = read_grib(field_path(cache, run, "T_2M", step))
    q2 = read_grib(field_path(cache, run, "QV_2M", step))
    ps = read_grib(field_path(cache, run, "PS", step))

    T = np.concatenate([t2[:, None], t.T], axis=1) - T0                       # degC
    P = np.concatenate([ps[:, None], p.T], axis=1) / 100.0                    # hPa
    Q = np.concatenate([q2[:, None], q.T], axis=1)
    Z = np.concatenate([c["z_sfc"][:, None], c["z_full"]], axis=1)
    del t, p, q

    print(f"-- Schritt {step}: Berechnung", flush=True)
    res = compute_ptype(T, P, Q, Z)

    print(f"-- Schritt {step}: Regridding", flush=True)
    fields = {k: rg(v) for k, v in res.items()}
    stack4 = np.stack([res["prob_rain"], res["prob_snow"], res["prob_fzra"], res["prob_pl"]], 1)
    dom = np.where(np.isnan(stack4).any(1), -1, np.nanargmax(np.nan_to_num(stack4, nan=-1), axis=1))
    fields["ptype_dominant"] = rg(dom.astype(np.float32), nearest=True)
    # eigene Nebelberechnung (erst auf dem Dreiecksgitter, dann naechster Nachbar) -> fog.nc
    fog = berechne_nebel(
        read_grib(field_path(cache, run, "QC", step, FOG_LEVEL)),
        read_grib(field_path(cache, run, "CLC", step, FOG_LEVEL)),
        read_grib(field_path(cache, run, "RELHUM_2M", step)),
        read_grib(field_path(cache, run, "U_10M", step)),
        read_grib(field_path(cache, run, "V_10M", step)),
        mit_sichtweite=c["mit_sichtweite"])
    fields["fog"] = rg(fog.astype(np.float32), nearest=True)
    return step, fields


def run_steps(steps, nproc):
    """Schritte parallel in Prozessen (fork). Ohne fork: Threads."""
    if nproc <= 1:
        return [process_step(s) for s in steps]
    import multiprocessing as mp
    try:
        ctx = mp.get_context("fork")
    except ValueError:
        with ThreadPoolExecutor(nproc) as ex:
            return list(ex.map(process_step, steps))
    with ProcessPoolExecutor(nproc, mp_context=ctx) as ex:
        return list(ex.map(process_step, steps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="Modelllauf YYYYMMDDHH (Pflicht ausser bei --print-levels)")
    ap.add_argument("--steps", default="0,1,2", help="Vorhersageschritte in h")
    ap.add_argument("--res", type=float, default=0.02, help="Zielgitter in Grad")
    ap.add_argument("--top-m", type=float, default=9000.0,
                    help="Obergrenze der benutzten Modellebenen in m ueber NN (fuer ProbIce)")
    ap.add_argument("--procs", type=int, default=0, help="Prozesse (0 = ein Prozess pro Schritt)")
    ap.add_argument("--cache", default="icon_cache")
    ap.add_argument("--out", default="niederschlagsart.nc")
    ap.add_argument("--fog-out", default="fog.nc")
    ap.add_argument("--no-fog", action="store_true",
                    help="fog.nc ohne Sichtweiten-Bedingung berechnen")
    ap.add_argument("--print-levels", action="store_true",
                    help="nur die benoetigten Modellebenen (aus HHL im Cache) ausgeben und beenden")
    a = ap.parse_args()

    levels, hhl, k_top, mins = levels_from_hhl(a.cache, a.top_m)
    if a.print_levels:
        print(" ".join(map(str, levels)))
        return
    if not a.run:
        ap.error("--run fehlt")

    import xarray as xr
    run = norm_run(a.run)
    steps = sorted({int(s) for s in a.steps.split(",")})
    print(f"Lauf {run}, Schritte {steps}")

    nhalf = hhl.shape[0]
    print(f"Modellebenen {k_top}..{nhalf - 1} ({len(levels)} Stueck), Obergrenze ~{mins[k_top-1]:.0f} m")
    z_full = np.stack([(hhl[k - 1] + hhl[k]) / 2.0 for k in levels], axis=1)     # (ncell, m)
    z_sfc = hhl[nhalf - 1] + 2.0

    rg = Regridder(read_grib(inv_path(a.cache, "CLAT")), read_grib(inv_path(a.cache, "CLON")), res=a.res)
    print(f"Zielgitter {rg.shape[1]} x {rg.shape[0]} (lon x lat)")

    _CTX.update(cache=a.cache, run=run, levels=levels, z_full=z_full, z_sfc=z_sfc, rg=rg,
                mit_sichtweite=not a.no_fog)
    nproc = max(1, min(a.procs or len(steps), len(steps)))
    print(f"Berechnung + Regridding: {len(steps)} Schritte, {nproc} Prozesse parallel")
    out = run_steps(steps, nproc)
    results = [f for _, f in sorted(out, key=lambda x: x[0])]
    fog = np.stack([r.pop("fog") for r in results])      # kommt in eine eigene Datei

    valid = [np.datetime64(dt.datetime.strptime(run, "%Y%m%d%H") + dt.timedelta(hours=s)) for s in steps]
    attrs = dict(
        prob_rain="Wahrscheinlichkeit Regen (%)", prob_snow="Wahrscheinlichkeit Schnee (%)",
        prob_fzra="Wahrscheinlichkeit gefrierender Regen (%)", prob_pl="Wahrscheinlichkeit Eiskoerner/Ice Pellets (%)",
        prob_ice="Wahrscheinlichkeit Eiskeime (%)", me_total="Schmelzenergie gesamte Saeule (J/kg)",
        me_aloft="Schmelzenergie der Warmschicht in der Hoehe (J/kg)",
        re="Gefrierenergie der Kaltschicht unter der Warmschicht (J/kg)", tw_sfc="Feuchtkugeltemp. 2 m (degC)",
        ptype_dominant="dominanter Typ: 0=RA 1=SN 2=FZRA 3=PL, -1=kein Niederschlagsschicht")
    ds = xr.Dataset(
        {k: (("time", "lat", "lon"), np.stack([r[k] for r in results])) for k in results[0]},
        coords=dict(time=valid, lat=rg.lat.astype(np.float32), lon=rg.lon.astype(np.float32)))
    for k, v in attrs.items():
        ds[k].attrs["long_name"] = v
    run_iso = dt.datetime.strptime(run, "%Y%m%d%H").strftime("%Y-%m-%dT%H:%M")   # ptype_fill.py erwartet ISO
    ds.attrs.update(title="Niederschlagsart nach Birk et al. (2021), Modified Bourgouin",
                    source=f"DWD ICON-D2-RUC, Lauf {run_iso}", run=run_iso, regridding=f"IDW k=3 auf {a.res} Grad")
    ds.to_netcdf(a.out, encoding={k: dict(zlib=True, complevel=4) for k in ds.data_vars})
    print("gespeichert:", a.out)

    fog_ds = xr.Dataset({"fog": (("time", "lat", "lon"), fog)}, coords=ds.coords)
    fog_ds["fog"].attrs["long_name"] = "45=Nebel (inkl. Reifnebel), 0=kein Nebel"
    fog_ds.attrs.update(title="Nebel", source=ds.attrs["source"], run=run_iso,
                        sichtweiten_bedingung="nein" if a.no_fog else "ja (< 1000 m)",
                        regridding=f"naechster Nachbar auf {a.res} Grad")
    fog_ds.to_netcdf(a.fog_out, encoding={"fog": dict(zlib=True, complevel=4)})
    print("gespeichert:", a.fog_out)


if __name__ == "__main__":
    main()