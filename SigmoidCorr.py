#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun 30 09:22:57 2025

@author: hephzy
"""

import numpy as np
from matplotlib import pyplot as plt
import pandas as pd
import scipy 
from scipy.optimize import curve_fit
from scipy.optimize import minimize
from pandas.errors import EmptyDataError
from concurrent.futures import ProcessPoolExecutor
import os

"""
Correct high-latitude signal decline in LOLA pulse width measurements using sigmoid-function fitting.

Inputs:
- Orbit-wise CSV files derived from LOLA RDRs containing shot-level pulse width measurements.

Processing:
1. Fit a sigmoid function to model the latitude-dependent decline in measured pulse width at high latitudes.
2. Apply the fitted correction to remove the latitudinal bias in pulse width.
3. Generate a scatter plot comparing original and corrected values for each orbit.

Outputs:
- Updated orbit-wise CSV files with an additional column containing sigmoid-corrected pulse width values.
- Per-orbit figure showing before and after pulse width distributions.

"""

def sigmoid(x, L ,x0, k):
    #L: the curve's maximum value
    #x0: the sigmoid's midpoint
    #k: the steepness of the curve
    x = np.where(x == 0, 1e-6, x)
    x0 = x0 if x0 != 0 else 1e-6
    return L * x0**k / (x0**k + x**k)

def mse_loss(params, x, y):
    L, x0, k = params
    y_fit = sigmoid(x, L, x0, k)
    return np.mean((y - y_fit)**2)

def fit_sigmoid(x_data, y_data, lat, title):
    valid = np.isfinite(x_data) & np.isfinite(y_data) # removing NaN entries
    x_data = x_data[valid]
    y_data = y_data[valid]

    L_guess = np.nanmedian(y_data) 
    x0_guess = x_data.iloc[np.argmin(np.abs(y_data - np.percentile(y_data, 1)))] 
    #x0_guess = x_data[(x_data >= 150) & (x_data <= 300)].iloc[np.argmin(np.abs(y_data[(x_data >= 150) & (x_data <= 300)] - np.percentile(y_data[(x_data >= 150) & (x_data <= 300)], 1)))] 
    k_guess = 1 # +ve for decreasing sigmoid

    p0 = [L_guess, x0_guess, k_guess]   # initial guess for L ,x0, k, b
    bounds = ([L_guess - 5, x0_guess - 50, -10], [L_guess + 5, x0_guess + 50, 50])

    print("initial guesses for L = {:.2f}, x0 = {:.2f}, k = {:.2f}".format(L_guess, x0_guess, k_guess))

    #popt, pcov = curve_fit(sigmoid, x_data, y_data, p0, bounds=bounds, method='dogbox')
    try:
        popt, pcov = curve_fit(sigmoid, x_data, y_data, p0, bounds=bounds, method='trf', maxfev=10000)
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as e:
        print(f"Increasing sigmoid curve_fit failed: {e}")
        bounds_minimize = [(bounds[0][0], bounds[1][0]), (bounds[0][1], bounds[1][1]), (bounds[0][2], bounds[1][2])]
        result = minimize(mse_loss, p0, args=(x_data, y_data), bounds=bounds_minimize, method='L-BFGS-B')
        if result.success:
            popt = result.x
        else:
            raise RuntimeError("Both curve_fit and minimize failed for increasing sigmoid.")

    y_fit = sigmoid(x_data, *popt)
    ycorr = y_data / y_fit

    print("Sigmoid params: L = {:.3e}, x0 = {:.3e}, k = {:.3e}".format(popt[0], popt[1], popt[2]))

    # time space
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharex=True)

    axs[0].scatter(x_data, y_data, c="k", s=0.7)
    axs[0].plot(x_data, y_fit, lw=0.7, c="r")
    axs[0].set_xlabel("TDT [s]")
    axs[0].set_ylabel("sig_r unc [ns]")
    axs[0].set_title("Original")

    axs[1].scatter(x_data, ycorr, c="k", s=0.7)
    axs[1].set_xlabel("TDT [s]")
    axs[1].set_ylabel("sig_r SC [ns]")
    axs[1].set_title("Corrected")
    axs[1].set_ylim(0, 3)
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.show()

    # lat space
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    axs[0].scatter(lat,y_data, c="k", s=0.7)
    axs[0].set_xlabel("Lat [deg]")
    axs[0].set_ylabel("sig_r unc [ns]")
    axs[0].set_title("Original")

    axs[1].scatter(lat, ycorr, c="k", s=0.7)
    axs[1].set_xlabel("Lat [deg]")
    axs[1].set_ylabel("sig_r SC [ns]")
    axs[1].set_title("Corrected")
    axs[1].set_ylim(0, 3)
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.show()
    
    return ycorr

file = "/Users/hephzy/Downloads/Orbit1421_lro_no_01_RDR.csv"
df0 = pd.read_csv(file)
mask = df0['flag']==0
df = df0[mask]
d = 4

TDT = df['TDT_int'] + (df['TDT_frac'] / (2**32)) # [s]

# plot as a function of TDT, lat, local time
skip = 10000
tick_locs = TDT.iloc[::skip]
lat_labels = df['lat_4'].iloc[::skip].astype(int)
hr_labels = df['str24'].iloc[::skip]

fig, ax = plt.subplots(dpi=300)
ax.scatter(TDT, df['sig_r_unc_4'], s=0.7, alpha=0.7, c="r")
ax.set_xticks(tick_locs)
ax.set_xticklabels(lat_labels)
ax.set_xlabel("Lat [deg]")
ax_top = ax.twiny()
ax_top.set_xlim(ax.get_xlim())
ax_top.set_xticks(tick_locs)
ax_top.set_xticklabels(hr_labels, rotation=90, fontsize=8)
ax_top.set_xlabel("local time [h:m:s]")
ax.set_ylabel("sig_r unc [ns]")
plt.tight_layout()
plt.show()

# 1. dayside subset - non polar

df1 = df[(df['hr'] >= 8) & (df['hr'] <= 14) & (df['lat_4'] < 70) & (df['lat_4'] > -75)] # between 0800 and 1500 hours
TDT1 = TDT[(df['hr'] >= 8) & (df['hr'] <= 14) & (df['lat_4'] < 70) & (df['lat_4'] > -75)]

skip = 10000
tick_locs = TDT1.iloc[::skip]
lat_labels = df1['lat_4'].iloc[::skip].astype(int)
hr_labels = df1['str24'].iloc[::skip]

fig, ax = plt.subplots()
ax.scatter(TDT1, df1['sig_r_unc_4'], s=0.7, alpha=0.7, c="r")
ax.axhline(y=np.nanmedian(df1['sig_r_unc_4']), lw=0.7, c="k")
ax.set_xticks(tick_locs)
ax.set_xticklabels(lat_labels)
ax.set_xlabel("Lat [deg]")
ax_top = ax.twiny()
ax_top.set_xlim(ax.get_xlim())
ax_top.set_xticks(tick_locs)
ax_top.set_xticklabels(hr_labels, rotation=90, fontsize=8)
ax_top.set_xlabel("local time [h:m:s]")
ax.set_ylabel("sig_r unc [ns]")
ax.set_title("Non-polar dayside portion - original")
plt.tight_layout()
plt.show()

print("median sig_r of non polar day time shots: {:.4f} ns".format(np.nanmedian(df1['sig_r_unc_4'])))

pw1 = df1['sig_r_unc_4']/np.nanmedian(df1['sig_r_unc_4']) # sig_r normalized by median

# 2. SP - 

df2 = df[df['lat_4'] <= -75] # lat bounds ; >= 73 for NP ; <= -75 for SP
TDT2 = TDT[df['lat_4'] <= -75] # lat bounds

if df2.shape[0] < 100:
    print("No valid SP data")

# --- decreasing Sigmoid fitting

x_data = TDT2 - np.min(TDT2) # df1['lat_4'] * -1 # [deg]
y_data = df2[f'sig_r_unc_{d}'] # [ns]
pw2 = fit_sigmoid(x_data, y_data, df2['lat_4'], "South pole")

# 3. NP - 

df3 = df[df['lat_4'] >= 70] # lat bounds ; >= 70 for NP ; <= -75 for SP
TDT3 = TDT[df['lat_4'] >= 70] # lat bounds

if df3.shape[0] < 100:
    print("No valid NP data")

if np.any(np.diff(TDT3) > 60): # 1 min or more of data loss
    print("NP has both signal drop and recovery")
    # isolating drop and recovery
    peak_t = TDT3[1:][np.diff(TDT3) > 60] # Finding data gaps
    if peak_t.shape[0] < 1:
        print("Unable to isolate polar signal loss & recovery.", flush=True)
        # fitting one sigmoid
        x_data = TDT3 - np.min(TDT3) # df1['lat_4'] * -1 # [deg]
        y_data = df3[f'sig_r_unc_{d}'] # [ns]
        pw3 = fit_sigmoid(x_data, y_data, df3['lat_4'], "Nouth pole")
    else:
        print("There are two segments. Fitting two sigmoids")
        # a) decreasing sigmoid fit for modelling signal drop
        bef = TDT3 <= peak_t.iloc[0] - 100
        x_data = TDT3[bef] - np.min(TDT3[bef]) # df1['lat_4'] * -1 # [deg]
        y_data = df3[f'sig_r_unc_{d}'][bef] # [ns]
        pw3a = fit_sigmoid(x_data, y_data, df3['lat_4'][bef], "Nouth pole - segment a")
        
        # b) increasing sigmoid fit for modelling signal recovery
        aft = TDT3 >= peak_t.iloc[0] - 100
        x_data = TDT3[aft] - np.min(TDT3[aft]) # df1['lat_4'] * -1 # [deg]
        y_data = df3[f'sig_r_unc_{d}'][aft] # [ns]
        pw3b = fit_sigmoid(x_data, y_data, df3['lat_4'][aft], "Nouth pole - segment b")

# Write results back to full DataFrame
df0[f"sig_r_corr_{d}"] = np.nan  # default all to NaN
df0.loc[df1.index, f"sig_r_corr_{d}"] = pw1
df0.loc[df2.index, f"sig_r_corr_{d}"] = pw2
if peak_t.shape[0] < 1:
    df0.loc[df3.index, f"sig_r_corr_{d}"] = pw3
else:
    df0.loc[df3[bef].index, f"sig_r_corr_{d}"] = pw3a
    df0.loc[df3[aft].index, f"sig_r_corr_{d}"] = pw3b
    
skip = 10000
tick_locs = TDT.iloc[::skip]
lat_labels = df['lat_4'].iloc[::skip].astype(int)
hr_labels = df['str24'].iloc[::skip]

fig, ax = plt.subplots()
ax.scatter(TDT, df0[f"sig_r_corr_{d}"][mask], s=0.7, alpha=0.7, c="r")
ax.set_xticks(tick_locs)
ax.set_xticklabels(lat_labels)
ax.set_xlabel("Lat [deg]")
ax_top = ax.twiny()
ax_top.set_xlim(ax.get_xlim())
ax_top.set_xticks(tick_locs)
ax_top.set_xticklabels(hr_labels, rotation=90, fontsize=8)
ax_top.set_xlabel("local time [h:m:s]")
ax.set_ylabel("sig_r [ns]")
ax.set_title("Corrected sig_r")
ax.set_ylim(0, 3)
plt.tight_layout()
plt.show()

df0.to_csv(file, index=False)
