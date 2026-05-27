#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jul 11 16:26:50 2025

@author: hephzy
"""

"""
Script to model pulse broadening from TX, receiver impulse response and surface slope using Gardner et al. 1992 and remove from LOLA pulse widths to obtain pulse broadening by roughness.

Input: 
- Orbit-wise CSV files derived from LOLA RDRs, containing shot-level pulse width measurements above threshold with slope per shot column added

Processing:
- Compute individual pulse broadening terms 
- Subtract from RMS received pulse width and add column to CSV files

Outputs:
- Updated orbit-wise CSV files with an additional column containing RMS pulse width from roughness only.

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
out_field =  f"sig_t_66div_com_{d}" 

lat_min, lat_max = 75, 90
lon_min, lon_max = -180, 180 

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
        mask2 = (df['hr'] >= 8) & (df['hr'] <= 14)  # dayside nonpolar # between 0800 and 1500 hours ; # dayside nonpolar data
        mask3 = df[f'slope120_{d}'] <= 60

        df = df[mask1 & mask2 & mask3] # [mask1 & mask2 & mask3] # 

        ## Theoretical corrections
         
        sig_r = df[f'sig_r_emp_com_{d}'].copy() * 6 * 1e-9 # nonpol
        
        #sig_r = df[f'sig_r_SC_{d}'].copy() * 6 * 1e-9 # [s] ; poles
        
        bl = 120 # [m]
        div = 25 * 1e-6  * 0.66 # [rad]
        c = 2.998 * 1e+8 # [m/s]
        SCh = df[f'range_{d}'] # 50e+3 # [m] ; df[f'range_{d}']
        sig_theta = (2 * SCh * np.tan(div) * np.tan(np.radians(df[f'slope{bl}_{d}']))) / c # [s]
        
        ## TX correction
        sig_l = df['TX_width'] / 2 / 2.3548 # [s] ; rms TX width
        
        ## IR correction
        R = 50 # [ohms] ; resistance
        C = 68 * 1e-12 # [Farad] ; capacitance
        tau = R * C # [s]
        
        tdc = 0.21e-9 # [s] ; TDC bias std dev

        # get sigma_t
        var_t = sig_r**2 - sig_l**2 - sig_theta**2 - tdc**2 - tau**2 # [s^2] ; - tau**2 
        sig_t = np.sqrt(np.where(var_t >= 0, var_t, np.nan)) # [s]
        #rmsh = sig_t / 6.67e-9 # [m]
        
        # Write results back to full DataFrame
        if out_field not in df0.columns:
            df0[out_field] = np.nan
        #df0[out_field] = np.nan  # default all to NaN
        df0.loc[df.index, out_field] = sig_t * 1e+9 # tc * 1e+9 # [ns]
        df0.to_csv(file, index=False)
        
        print(f"orbit {o} of month {m}: Shots with invalid sig_r = {(np.isnan(sig_r).sum()/df.shape[0] * 100):.3f}%")
        print(f"orbit {o} of month {m}: Shots with invalid sig_theta = {(np.isnan(sig_theta).sum()/df.shape[0] * 100):.3f}%")
        print(f"orbit {o} of month {m}: Shots with invalid sig_t = {(np.isnan(sig_t).sum()/df.shape[0] * 100):.3f}%")
        
        """print("Total shots: ", df.shape[0])
        for name, array in zip(['sig_r', 'sig_theta', 'sig_l', 'sig_t_l', 'sig_t_the', 'sig_t_l_the', 'rmsh'],
                               [sig_r, sig_theta, sig_l, sig_t_l, sig_t_the, sig_t, rmsh]):
            n_nan = np.isnan(array).sum()
            print(f"{name}: NaNs = {n_nan} ({n_nan / df.shape[0] * 100:.2f}%)")"""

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
