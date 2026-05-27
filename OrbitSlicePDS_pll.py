#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul  9 12:44:08 2025

@author: hephzy
"""

"""
This script extracts shot-wise TX, RX params measured by LOLA from RDR files and save them as orbit-specific CSV files.

Workflow:
1. Read LOLA Reduced Data Record (RDR) files downloaded from the NASA PDS Geosciences Node
2. Extract selected TX/RX columns
3. Group shots by orbit number
4. Write one CSV file per orbit containing the extracted parameters

"""


import os
import sys
import numpy as np
import pandas as pd
import pds4_tools
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

def process_file(rdr_file, rdr_folder, m, o):
    rdr_path = os.path.join(rdr_folder, rdr_file)
    namespace = {'lro': 'http://pds.nasa.gov/pds4/mission/lro/v1'}

    try:
        tree = ET.parse(rdr_path)
        root = tree.getroot()
        if root.find('.//{*}orbit_number').text == str(o):
            print(f"Processing {rdr_file} for orbit {o}")
            laser_no = [elem.text.split('_')[1] for elem in root.findall('.//lro:LOLA_Parameters//lro:lola_instrument_mode_id', namespaces=namespace) if elem.text.startswith("LASER_")]
            rdr = pds4_tools.read(rdr_path)[0]

            df_r = pd.DataFrame()
            df_r['TDT_int'] = rdr['Transmit_Time'] # [s] ; Laser fire time in Terrestrial Dynamical Time in seconds since J2000
            df_r['TDT_frac'] = rdr['Transmit_Time_Fractional_Seconds'] # fracttional second of TDT; Divide by 2^32 and add to TDT_int
            df_r['TX_Energy'] = rdr['Laser_Energy'] * 1e-9 # [J] ; Laser transmit energy ; nJ to J
            df_r['TX_width'] = rdr['Transmit_Width'] * 1e-12 # [s] ; Laser transmit pulse width ; ps to s
            df_r['off_ang'] = rdr['Off_Nadir_Angle'] / 20000 # [radians] ; Angle from nadir to detector 1 boresight ; rad*20000 to rad
            df_r['emi_ang'] = rdr['Emission_Angle'] / 20000 # [radians] ; Angle from vertical to detector 1 ; rad*20000 to rad

            for d in range(3, 5):
                df_r[f'RX_Energy_{d}'] = rdr[f'Energy_{d}'] * 1e-21 # [J] ; Received Energy of detected return ; zJ to J
                df_r[f'pulse_{d}'] = rdr[f'Pulse_{d}'] / 1000 # [ns]; Pulse width of spot ; ps to ns
                df_r[f'range_{d}'] = rdr[f'Range_{d}'] * 1e-3 # [m] ; Spacecraft range ; mm to m
                df_r[f'lat_{d}'] = rdr[f'Latitude_{d}'] * 1e-7 # [deg] ; planetocentric latitude of the spot ; deg*1e+7 to deg
                df_r[f'lon_{d}'] = rdr[f'Longitude_{d}'] * 1e-7 # [deg] ; planetocentric longitude of the spot in -180 to 180 deg domain; deg*1e+7 to deg
                df_r[f'rad_{d}'] = rdr[f'Radius_{d}'] * 1e-3 # [m] ; The distance from the Moon center to the spot ; mm to m
                df_r[f'threshold_{d}'] = rdr[f'Threshold_{d}'] * 1e-9 # [V]; Threshold at detector ; nV to V
                df_r[f'gain_{d}'] = rdr[f'Gain_{d}'] * 1e-6 # [-]; Gain at detector ; gain*1+6 to gain
                df_r[f'background_{d}'] = rdr[f'Background_{d}'] * 1e-12 # [W] ; background noise power ; pW to W
                df_r[f'lon_180_{d}'] = [(qlon + 180) % 360 - 180 for qlon in df_r[f'lon_{d}']] # [deg] ; lon in 360 deg domain

            df_r['month'] = m[4:]
            df_r['product_id'] = rdr_file[:-4]
            df_r['laser_no'] = laser_no[0] if laser_no else None
            df_r['orbit'] = int(o)

            return df_r 
    except Exception as e:
        print(f"Error processing {rdr_file}: {e}")
    return None

def save_progress(final_r, folder, o, m):
    final_r.to_csv(os.path.join(folder, f'Orbit{o}_lro_{m}_RDR.csv'), index=False)
    print(f"Saved orbit {o} - RDR: {final_r.shape}")

def process_orbit(o, m, out_folder):
    rdr_folder = f"/storage/cedar/cedar_cos/cos-lab-iganesh3/proj/moon_lola_pulse/data/lola_rdr/lro_{m}/"
    rdr_files = [file for file in os.listdir(rdr_folder) if file.endswith(".xml")]

    out_r = pd.DataFrame()
    for rdr_file in rdr_files:
        df_r = process_file(rdr_file, rdr_folder, m, o)
        if df_r is not None:
            out_r = pd.concat([out_r, df_r], ignore_index=True)

    save_progress(out_r, out_folder, o, m)

def main():
    home = '/storage/home/hcoda1/9/hchristopher3/p-iganesh3-0/lunar/'
    # Location
    m = sys.argv[1] # 'no_05'

    print(f"Processing month {m}----------------------------------------")
    
    out_folder = home+f'LOLA/RDR/{m}/'
    if not os.path.exists(out_folder):
        os.makedirs(out_folder)

    # Orbits to process
    mon = pd.read_csv(home+'LOLA/MissionMonths.csv')
    orbit = np.arange(mon["orbit_start"][mon["Month"]=='lro_'+m].values[0], mon["orbit_end"][mon["Month"]=='lro_'+m].values[0])

    max_workers = min(20, multiprocessing.cpu_count())
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_orbit, o, m, out_folder) for o in orbit]
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                print(f"Orbit processing failed: {e}")

if __name__ == "__main__":
    main()
