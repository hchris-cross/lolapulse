#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Aug 24 22:56:15 2025

@author: hephzy
"""

"""
Script to compute RMS pulse width (sigma_r) from the pulse width above threshold measured by LOLA

Inputs:
- Orbit-wise CSV files derived from LOLA RDRs, containing shot-level pulse width measurements above threshold.
- LOLA instrument parameters (defined within the script).

Processing:
1. Read each orbit CSV containing pulse width measurements.
2. Convert pulse width at threshold to RMS pulse width (sigma_r).
3. Append the computed sigma_r values as a new column in the dataset.

Outputs:
- Updated orbit-wise CSV files including the computed RMS pulse width column.

"""

import numpy as np
import pandas as pd
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pandas.errors import EmptyDataError

home = '/storage/home/hcoda1/9/hchristopher3/r-iganesh3-0/lunar/'

# Location
mon = pd.read_csv(home + 'LOLA/MissionMonths.csv')
mlist = ['no_01', 'no_02', 'no_03', 'no_04', 'no_05', 'no_06', 'no_07', 'no_08', 'no_09', 'no_10', 'no_11', 'no_12', 'no_13']

d = 4
out_field = f"sig_r_{d}"

lat_min, lat_max = -90, 90 
lon_min, lon_max = -180, 180 

# inverse of z(beta) ; branch 2: beta in (1/√2 and infinity)
def z_inv_b2(x): # input is log10(z(beta))
    return -0.2562*x**5 - 1.693*x**4 - 4.428*x**3 - 5.9*x**2 - 4.807*x - 0.1772

def process_orbit(o, folder, m):
    try:
        file = folder+f"Orbit{o}_lro_{m}_RDR.csv" 
        df0 = pd.read_csv(file, low_memory=False) # read RDR CSV

        # Data filters
        mask = df0['flag'] == 0
        df = df0[mask]
        
        # spatial filters
        mask1 = (
            (df[f'lat_{d}'] <= lat_max) & (df[f'lat_{d}'] >= lat_min) &
            (df[f'lon_180_{d}'] <= lon_max) & (df[f'lon_180_{d}'] >= lon_min))

        # local time filters
        #mask2 = (df['hr'] >= 8) & (df['hr'] <= 14)  # dayside nonpolar # between 0800 and 1500 hours ; # dayside nonpolar data
        
        df = df[mask1] # [mask1 & mask2] # 
        
        # Pulse area
        eta_x_G_APD = 3.4e+5 # [V/W]; APD quantum efficiency X APD gain; det3: 3.1e+5 ; det4: 3.4e+5
        G_VGA_x_G_buffer = df[f'gain_{d}'] # [-] ; total VGA gain = buffer x VGA (Riris 2009, p46)
        resp = eta_x_G_APD * G_VGA_x_G_buffer # [V/W] ; receiver responsivity at the comparator input
        Area = df[f'RX_Energy_{d}'] * resp # [V.s] ; full pulse area ; 'RX_Energy_4' 
        
        #print("Detector responsivity [V/W]: min = {:.4f}, max = {:.4f}".format(np.min(resp), np.max(resp)))
        #print("Full pulse area [Vs]: min = {:.4e}, max = {:.4e}".format(np.min(Area), np.max(Area)))
        
        # threshold
        y = df[f'threshold_{d}'] # [V]
        #print("Range of threshold y [V]: ", np.min(y), np.max(y))
        
        # threshold crossing pulse width
        Wy = df[f'pulse_{d}'] * 1e-9 # [s]
        #print("Range of threshold crossing PW Wy [ns]: min = {:.4f}, max = {:.4f}".format(np.min(Wy* 1e+9), np.max(Wy* 1e+9)))
        
        # z(beta); y * Wy / A
        z_beta = y * Wy / Area # [-]
        #print("Range of z(beta) [-]: ", np.min(z_beta), np.max(z_beta))
        if np.any(z_beta > np.sqrt(2/(np.e * np.pi))):
            print(f"month {m} orbit {o}: z(beta) exceeds monotonic range (> 0.48)", flush=True)
            
        # inverse of z
        z_inv = z_inv_b2(np.log10(z_beta)) # z_inv is a polynomial of log of z(beta)
        #print("Range of z_inv [-]: ", np.min(z_inv), np.max(z_inv))
        
        # sig_r 
        sig_r = Wy / (2 * 2**0.5 * z_inv) # [s] # z_inv*10 -- desirable

        # Write results back to full DataFrame
        if out_field not in df0.columns:
            df0[out_field] = np.nan
        df0.loc[df.index, out_field] = sig_r * 1e+9 # [ns]
        df0.to_csv(file, index=False)
        
        if not sig_r.empty:
            p_valid = sig_r.shape[0] * 100 / df0.shape[0]
            print(f"Orbit {o} — p_valid: {p_valid:.2f}%, Max: {np.nanmax(sig_r * 1e+9):.2f}, Min: {np.nanmin(sig_r * 1e+9):.2f}", flush=True)
        else:
            print(f"Orbit {o} — No valid sig_r values found.", flush=True)


    except EmptyDataError:
        print(f"Skipped Orbit {o}: No data in file", flush=True)
    except FileNotFoundError:
        print(f"Skipped Orbit {o}: File not found", flush=True)
    except IndexError:
        print(f"Skipped Orbit {o}: Orbit not in month list", flush=True)
    except Exception as e:
        print(f"Skipped Orbit {o}: Error - {e}", flush=True)
    finally:
        print("---------------", flush=True)
        
if __name__ == "__main__":
    max_workers = min(20, multiprocessing.cpu_count())
    
    for m in mlist:
        folder = home + f'LOLA/RDR/{m}/'
        orbit = np.arange(mon["orbit_start"][mon["Month"]=='lro_'+m].values[0], mon["orbit_end"][mon["Month"]=='lro_'+m].values[0])
        
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(process_orbit, o, folder, m): o for o in orbit}
            for future in as_completed(futures):
                pass

        