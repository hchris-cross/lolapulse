#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Aug 25 10:30:55 2025

@author: hephzy
"""

"""
Correct long-term decline in LOLA pulse width measurements using linear fitting. Applies to non polar shots only (75N to 75S)

Inputs:
- Orbit-wise CSV files derived from LOLA RDRs containing shot-level pulse width measurements.
- Monthwise fit parameters from detectors 3 and 4 (hard-coded)

Processing:
- Apply linear detrending using coefficients for each month for RMS pulse widths.

Outputs:
- Updated orbit-wise CSV files with an additional column containing linear-detrended pulse width values.

"""

import numpy as np
import pandas as pd
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import sys

home = '/storage/home/hcoda1/9/hchristopher3/r-iganesh3-0/lunar/'

# if running series_jobscript
#m = sys.argv[1] # 'no_05'

d = 4

lat_min, lat_max = -75, 75 
lon_min, lon_max = -180, 180 

out_field = f'sig_r_emp_{d}' # empirically corrected sig_r for dayside shots
#out_field = f'Wy_corr_med_{d}' # Wy normalized by orbit median for dayside shots

"""def temp_drift_emp(Wy, o, m):
    if m in ("no_01", "no_02", "no_03"):
        return Wy / (-4.18763997e-05 * o + 2.07888545e+01)
    if m in ("no_06", "no_07", "no_08", "no_09", "no_10"):
        return Wy / (-3.28794748e-04 * o + 2.20695366e+01)
    if m in ("no_12", "no_13"):
        return Wy / (-4.08142683e-03 * o + 4.11611254e+01)"""
    
def temp_drift_emp(x, d, o, m):
    if d == 3:
        if m == "no_01":
            return x / (-5.7054e-04 * o + 5.1046) 
        if m == "no_02":
            return x / (-3.2969e-04 * o + 4.9968)
        if m == "no_03":
            return x / (-7.3957e-04 * o + 5.7831)
        if m == "no_04":
            return x
        if m == "no_05":
            return x
        if m == "no_06":
            return x / (-2.1063e-04 * o + 5.1523)
        if m == "no_07":
            return x / (-5.8339e-04 * o + 6.4031)
        if m == "no_08":
            return x / (-2.5004e-06 * o + 4.4980)
        if m == "no_09":
            return x / (-6.5104e-04 * o + 7.0625)
        if m == "no_10":
            return x / (-3.0780e-02 * o + 136.3039)
        if m == "no_11":
            return x 
        if m == "no_12":
            return x / (-1.3797e-04 * o + 5.0045)
        if m == "no_13":
            return x / (-7.0978e-04 * o + 8.0848)
        
    if d == 4:
        if m == "no_01":
            return x / (-6.9033e-04 * o + 5.0871) 
        if m == "no_02":
            return x / (-5.8806e-04 * o + 5.2404)
        if m == "no_03":
            return x / (-7.1883e-04 * o + 5.5745)
        if m == "no_04":
            return x 
        if m == "no_05":
            return x 
        if m == "no_06":
            return x / (-5.2025e-05 * o + 4.4593)
        if m == "no_07":
            return x / (-5.7950e-04 * o + 6.1724)
        if m == "no_08":
            return x / (1.2819e-04 * o + 3.7761)
        if m == "no_09":
            return x / (-4.0590e-04 * o + 5.8221)
        if m == "no_10":
            return x / (-3.3747e-02 * o + 148.7744)
        if m == "no_11":
            return x 
        if m == "no_12":
            return x / (1.4725e-05 * o + 3.8479)
        if m == "no_13":
            return x / (-1.0326e-03 * o + 9.5419)
    

def process_orbit(o, m, folder):
    try:
        print(f"Processing Orbit {o} of month {m}", flush=True)
        file = folder + f"Orbit{o}_lro_{m}_RDR.csv"
        df0 = pd.read_csv(file, low_memory=False)

        # Data filters
        mask = df0['flag'] == 0
        df = df0[mask]
        
        mask1 = (
            (df[f'lat_{d}'] <= lat_max) & (df[f'lat_{d}'] >= lat_min) &
            (df[f'lon_180_{d}'] <= lon_max) & (df[f'lon_180_{d}'] >= lon_min))
        
        mask2 = (df['hr'] >= 8) & (df['hr'] <= 14)  # dayside nonpolar # between 0800 and 1500 hours ; # dayside nonpolar data
        
        df1 = df[mask1 & mask2]
        sig_r_corr = temp_drift_emp(df1[f'sig_r_{d}'], d, o, m) # divide by linear model of Wy decline with time
        #sig_r_corr = df1[f'pulse_{d}'] / np.nanmedian(df1[f'pulse_{d}']) # normalize Wy by orbit median

        if not sig_r_corr.empty:
            #p_valid = df1[out_field].shape[0] * 100 / df0.shape[0]
            print(f"Orbit {o} - Max: {np.nanmax(sig_r_corr):.2f}, Min: {np.nanmin(sig_r_corr):.2f}", flush=True)
        else:
            print(f"Orbit {o} — No valid empirically corrected sig_r found.", flush=True)
        print("------------------------", flush=True)
        
        if out_field not in df0.columns:
            df0[out_field] = np.nan
        df0.loc[df1.index, out_field] = sig_r_corr
        df0.to_csv(file, index=False)

    except Exception as e:
        print(f"Error in orbit {o}: {e}", flush=True)
 
#if running series_jobscript
"""if __name__ == "__main__":
    max_workers = min(20, multiprocessing.cpu_count())
    
    folder = home+f'LOLA/RDR/{m}/'
    print(f"Processing month {m}----------------------------------------")

    mon = pd.read_csv(home + 'LOLA/MissionMonths.csv')
    orbit = np.arange(mon["orbit_start"][mon["Month"]=='lro_'+m].values[0], mon["orbit_end"][mon["Month"]=='lro_'+m].values[0])
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_orbit, o, m, folder): o for o in orbit}
        for future in as_completed(futures):
            pass"""
    
if __name__ == "__main__":
    max_workers = min(20, multiprocessing.cpu_count())
    
    mon = pd.read_csv(home + 'LOLA/MissionMonths.csv')
    mlist = ['no_01', 'no_02', 'no_03', 'no_04', 'no_05', 'no_06', 'no_07', 'no_08', 'no_09', 'no_10', 'no_11', 'no_12', 'no_13']

    for m in mlist:
        folder = home + f'LOLA/RDR/{m}/'
        orbit = np.arange(mon["orbit_start"][mon["Month"]=='lro_'+m].values[0], mon["orbit_end"][mon["Month"]=='lro_'+m].values[0])
        
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(process_orbit, o, m, folder): o for o in orbit}
            for future in as_completed(futures):
                pass
