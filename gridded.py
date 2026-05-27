#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Aug  1 13:29:35 2025

@author: hephzy
"""

"""
Generate gridded TIFFs from LOLA shot-wise data.

Inputs:
- Orbit-wise CSV files derived from LOLA RDRs containing shot-level pulse width measurements.

Processing:
- Filter shots within a specific spatial extent and the field to be gridded.
- Project LOLA shot data into the desired projection and bin them into 1000 × 1000 bins (can be changed).
- Save as GeoTIFF.
- Plot and save as PNG.

Outputs:
- PNG image of the plotted map.
- GeoTIFF file of the gridded map.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio as rio
from rasterio.transform import from_origin
from rasterio.crs import CRS
import scipy.ndimage as ndi
from shapely.geometry import Point
from scipy.stats import binned_statistic_2d
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from rasterio.plot import show
from multiprocessing import Pool, cpu_count
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gc

home = '/storage/home/hcoda1/9/hchristopher3/r-iganesh3-0/lunar/'

def process_orbit(o, m, folder, lat_min, lat_max, lon_min, lon_max, d, mfield):
    try:
        print(f"Processing Orbit {o} of month {m}", flush=True)
        file = folder + f"Orbit{o}_lro_{m}_RDR.csv" # f"Orbit{o}_lro_{m}_RDR.csv"
        df0 = pd.read_csv(file, low_memory=False)

        # Data filters
        mask = df0['flag'] == 0
        df = df0[mask]

        mask1 = (
            (df[f'lat_{d}'] <= lat_max) & (df[f'lat_{d}'] >= lat_min) &
            (df[f'lon_180_{d}'] <= lon_max) & (df[f'lon_180_{d}'] >= lon_min))

        mask2 = (df['hr'] >= 8) & (df['hr'] <= 14)  # dayside nonpolar # between 0800 and 1500 hours ; # dayside nonpolar data
        mask3 = df[f'slope120_{d}'] <= 60

        fields = [f'lat_{d}',f'lon_180_{d}', mfield]
        
        return df[mask1 & mask2 & mask3][fields] # df[mask1 & mask2 & mask3][fields]
    except Exception as e:
        print(f"Error processing orbit {o}: {e}", flush=True)
        return pd.DataFrame()


def combineMonths(d, mfield, lat_min, lat_max, lon_min, lon_max):
    
    mlist = ['no_01', 'no_02', 'no_03', 'no_04', 'no_05', 'no_06', 'no_07', 'no_08', 'no_09', 'no_10', 'no_11', 'no_12', 'no_13']
    mon = pd.read_csv(home + 'LOLA/MissionMonths.csv')
    
    all_dfs = []

    for m in mlist:
        folder = home + f'LOLA/RDR/{m}/'
        orbit = np.arange(mon["orbit_start"][mon["Month"]=='lro_'+m].values[0], mon["orbit_end"][mon["Month"]=='lro_'+m].values[0])

        with ProcessPoolExecutor() as executor:
            func = partial(process_orbit, m=m, folder=folder, lat_min=lat_min, lat_max=lat_max, lon_min=lon_min, lon_max=lon_max, d=d, mfield=mfield)
            results = list(executor.map(func, orbit))

        # Combine orbits of this month and append to all_dfs
        month_df = pd.concat(results, ignore_index=True)
        print(f"Total No. of points in ROI for {m}: ", month_df.shape[0], flush=True)
        all_dfs.append(month_df)
        
    return pd.concat(all_dfs, ignore_index=True)

def project_chunk(df_chunk, crs):
    gdf_chunk = gpd.GeoDataFrame(df_chunk, geometry=gpd.points_from_xy(df_chunk.lon, df_chunk.lat), crs="ESRI:104903")
    return gdf_chunk.to_crs(crs)


def nonpol_combined():
    # raster for reference crs; 
    with rio.open(home+"Images/Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif") as w:
        crs = w.crs # w.crs.to_proj4()

    nn = "NO_nonpol_3_4"
    print(f"{nn}----------------------")
    
    lat_min, lat_max = -75, 75
    lon_min, lon_max = -180, 180

    df1 = combineMonths(3, 'sig_t_66div_3', lat_min, lat_max, lon_min, lon_max)
    df2 = combineMonths(4, 'sig_t_66div_4', lat_min, lat_max, lon_min, lon_max)

    lat = pd.concat([df1['lat_3'], df2['lat_4']])
    lon = pd.concat([df1['lon_180_3'], df2['lon_180_4']])

    qw = 'sig_t_66div' 
    qq = pd.concat([df1[f'{qw}_3'], df2[f'{qw}_4']])
    qq = pd.to_numeric(qq, errors='coerce')
    qq = qq / 6.67
    un = 'm'
    
    vmin = np.nanpercentile(qq, 3)
    vmax = np.nanpercentile(qq, 97)
    
    mask = ((lat <= lat_max) & (lat >= lat_min) &
        (lon <= lon_max) & (lon >= lon_min))
    
    lat = lat[mask]
    lon = lon[mask]
    qq = qq[mask]
    
    del df1, df2
    gc.collect()
    
    valid = ~np.isnan(qq)
    print("Total valid shots: ", qq[valid].shape[0])
    
    dfx = pd.DataFrame({'lon': lon[valid], 'lat': lat[valid], 'z': qq[valid]})
    dfx['z'] = dfx['z'].clip(lower=vmin, upper=vmax)
    
    # projecting points (parallelized)
    chunks = np.array_split(dfx, 8) # Split into N chunks
    
    with ProcessPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(project_chunk, chunk, crs=w.crs) for chunk in chunks]
        results = [f.result() for f in futures]
    
    gdf = pd.concat(results)
    gdf = gdf.to_crs(w.crs)
    xmin, ymin, xmax, ymax = gdf.total_bounds 
    x = gdf.geometry.x.values
    y = gdf.geometry.y.values
    
    field = gdf['z'].values # values to grid 
    
    # grid settings
    res = 1000 # [m]
    grid_x, grid_y = np.meshgrid(
        np.arange(xmin, xmax, res),
        np.arange(ymin, ymax, res))
    
    out_png = home + f"LOLA/Figures/{nn}_{qw}_{res}m.png"
    out_tif = home + f"LOLA/gridded/{nn}_{qw}_{res}m.tif"
    out_ncount_png = home + f"LOLA/Figures/{nn}_{qw}_{res}m_ncount.png"
    out_ncount_tif = home + f"LOLA/gridded/{nn}_{qw}_{res}m_ncount.tif"
    
    # spatial averaging
    grid_z, xedges, yedges, _ = binned_statistic_2d(x, y, field, statistic='median',
        bins=[np.arange(xmin, xmax + res, res), np.arange(ymin, ymax + res, res)])
    grid_z = grid_z.T  # Flip axis to match grid orientation
    
    # data density map
    counts, xedges, yedges, _ = binned_statistic_2d(x, y, None, statistic='count',
        bins=[np.arange(xmin, xmax + res, res), np.arange(ymin, ymax + res, res)])
    counts = counts.T  # Flip axis to match grid orientation
    counts = counts.astype('float32', copy=False)
    
    #grid[counts < 2] = np.nan # Mask interpolated grid where point count < 2
    
    # interpolated map
    distance, indices = ndi.distance_transform_edt(np.isnan(grid_z), return_indices=True)
    search_rad = 10  # cells 
    fill_mask = np.isnan(grid_z) & (distance <= search_rad)
    grid_z[fill_mask] = grid_z[tuple(i[fill_mask] for i in indices)]
    
    # Mask where outside lat/lon bounds
    mask_bounds = (grid_y < ymin) | (grid_y > ymax) | (grid_x < xmin) | (grid_x > xmax)
    grid_z[mask_bounds] = np.nan
    counts[mask_bounds] = np.nan
    
    transform = from_origin(xmin, ymax, res, res)
    with rio.open(
        out_tif, 'w',
        driver='GTiff',
        height=grid_z.shape[0],
        width=grid_z.shape[1],
        count=1,
        dtype=grid_z.dtype,
        crs=gdf.crs,
        transform=transform) as new_dataset:
        new_dataset.write(np.flipud(grid_z), 1)  # flip Y-axis ; np.flipud(grid_z)
    

    # --- Plot interpolated map ---
    with rio.open(out_tif) as src:
        fig, ax = plt.subplots(figsize=(10, 8))
        im = show(src, ax=ax, cmap='viridis')
        ax.set_title(f"{qw} {res} m/px")
        ax.set_xlabel("Easting [m]")
        ax.set_ylabel("Northing [m]")
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="3%", pad=0.1)  # 5% width, 0.1 pad
        cbar = fig.colorbar(im.get_images()[0], cax=cax)
        cbar.set_label(f"{qw} [{un}]", fontsize=12)
        cbar.ax.tick_params(labelsize=10)
        #fig.colorbar(im.get_images()[0], ax=ax, label=f"{qw} ns")
        plt.savefig(out_png, dpi=300, bbox_inches='tight')
        plt.close()

    
def SP_combined():
    # raster for reference crs; 
    with rio.open(home+"Images/LRO_WAC_Mosaic_SPole60_100m_v2.jp2") as w:
        crs = w.crs # w.crs.to_proj4()

    nn = "NO_SP_3_4"
    print(f"{nn}----------------------")

    lat_min, lat_max = -90, -75
    lon_min, lon_max = -180, 180

    qw = 'sig_t_66div' #'Wy_corr_alb' #'sig_t_fwhm_p2'

    df1 = combineMonths(3, f'{qw}_3', lat_min, lat_max, lon_min, lon_max)
    df2 = combineMonths(4, f'{qw}_4', lat_min, lat_max, lon_min, lon_max)

    lat = pd.concat([df1['lat_3'], df2['lat_4']])
    lon = pd.concat([df1['lon_180_3'], df2['lon_180_4']])

    qq = pd.concat([df1[f'{qw}_3'], df2[f'{qw}_4']])
    qq = pd.to_numeric(qq, errors='coerce')
    qq = qq / 6.67
    un = 'm'
    
    vmin = np.nanpercentile(qq, 5) # 3
    vmax = np.nanpercentile(qq, 95) # 97
    
    mask = ((lat <= lat_max) & (lat >= lat_min) &
        (lon <= lon_max) & (lon >= lon_min))
    
    lat = lat[mask]
    lon = lon[mask]
    qq = qq[mask]
    
    del df1
    gc.collect()
    
    valid = ~np.isnan(qq)
    print("Total valid shots: ", qq[valid].shape[0])
    
    dfx = pd.DataFrame({'lon': lon[valid], 'lat': lat[valid], 'z': qq[valid]})
    dfx['z'] = dfx['z'].clip(lower=vmin, upper=vmax)
    
    # projecting points (parallelized)
    chunks = np.array_split(dfx, 8) # Split into N chunks
    
    with ProcessPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(project_chunk, chunk, crs=w.crs) for chunk in chunks]
        results = [f.result() for f in futures]
    
    gdf = pd.concat(results)
    gdf = gdf.to_crs(w.crs)
    xmin, ymin, xmax, ymax = gdf.total_bounds 
    x = gdf.geometry.x.values
    y = gdf.geometry.y.values
    
    field = gdf['z'].values # values to grid 
    
    # grid settings
    res = 1000 # [m]
    grid_x, grid_y = np.meshgrid(
        np.arange(xmin, xmax, res),
        np.arange(ymin, ymax, res))
    
    out_png = home + f"LOLA/Figures/{nn}_{qw}_{res}m.png"
    out_tif = home + f"LOLA/gridded/{nn}_{qw}_{res}m.tif"
    out_ncount_png = home + f"LOLA/Figures/{nn}_{qw}_{res}m_ncount.png"
    out_ncount_tif = home + f"LOLA/gridded/{nn}_{qw}_{res}m_ncount.tif"
    
    # spatial averaging
    grid_z, xedges, yedges, _ = binned_statistic_2d(x, y, field, statistic='median',
        bins=[np.arange(xmin, xmax + res, res), np.arange(ymin, ymax + res, res)])
    grid_z = grid_z.T  # Flip axis to match grid orientation
    
    # data density map
    counts, xedges, yedges, _ = binned_statistic_2d(x, y, None, statistic='count',
        bins=[np.arange(xmin, xmax + res, res), np.arange(ymin, ymax + res, res)])
    counts = counts.T  # Flip axis to match grid orientation
    counts = counts.astype('float32', copy=False)
    
    #grid[counts < 2] = np.nan # Mask interpolated grid where point count < 2
    
    # interpolated map
    distance, indices = ndi.distance_transform_edt(np.isnan(grid_z), return_indices=True)
    search_rad = 10  # cells 
    fill_mask = np.isnan(grid_z) & (distance <= search_rad)
    grid_z[fill_mask] = grid_z[tuple(i[fill_mask] for i in indices)]
    
    # Mask where outside lat/lon bounds
    mask_bounds = (grid_y < ymin) | (grid_y > ymax) | (grid_x < xmin) | (grid_x > xmax)
    grid_z[mask_bounds] = np.nan
    counts[mask_bounds] = np.nan
    
    transform = from_origin(xmin, ymax, res, res)
    with rio.open(
        out_tif, 'w',
        driver='GTiff',
        height=grid_z.shape[0],
        width=grid_z.shape[1],
        count=1,
        dtype=grid_z.dtype,
        crs=gdf.crs,
        transform=transform) as new_dataset:
        new_dataset.write(np.flipud(grid_z), 1)  # flip Y-axis ; np.flipud(grid_z)

    # --- Plot interpolated map ---
    with rio.open(out_tif) as src:
        fig, ax = plt.subplots(figsize=(10, 8))
        im = show(src, ax=ax, cmap='viridis')
        ax.set_title(f"{qw} {res} m/px")
        ax.set_xlabel("Easting [m]")
        ax.set_ylabel("Northing [m]")
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="3%", pad=0.1)  # 5% width, 0.1 pad
        cbar = fig.colorbar(im.get_images()[0], cax=cax)
        cbar.set_label(f"{qw} [{un}]", fontsize=12)
        cbar.ax.tick_params(labelsize=10)
        #fig.colorbar(im.get_images()[0], ax=ax, label=f"{qw} ns")
        plt.savefig(out_png, dpi=300, bbox_inches='tight')
        plt.close()


def NP_combined():
    # raster for reference crs; 
    with rio.open(home+"Images/LRO_WAC_Mosaic_NPole60_100m_v2.jp2") as w:
        crs = w.crs # w.crs.to_proj4()
        
    nn = "NO_NP_3_4"
    print(f"{nn}----------------------")
    
    lat_min, lat_max = 75, 90
    lon_min, lon_max = -180, 180

    qw = 'sig_t_66div' #'Wy_corr_alb' #'sig_t_fwhm_p2'

    df1 = combineMonths(3, f'{qw}_3', lat_min, lat_max, lon_min, lon_max)
    df2 = combineMonths(4, f'{qw}_4', lat_min, lat_max, lon_min, lon_max)

    lat = pd.concat([df1['lat_3'], df2['lat_4']])
    lon = pd.concat([df1['lon_180_3'], df2['lon_180_4']])

    qq = pd.concat([df1[f'{qw}_3'], df2[f'{qw}_4']])
    qq = pd.to_numeric(qq, errors='coerce')
    qq = qq / 6.67
    un = 'm'

    vmin = np.nanpercentile(qq, 5) # 3
    vmax = np.nanpercentile(qq, 95) # 97
    
    mask = ((lat <= lat_max) & (lat >= lat_min) &
        (lon <= lon_max) & (lon >= lon_min))
    
    lat = lat[mask]
    lon = lon[mask]
    qq = qq[mask]
    
    del df1
    gc.collect()
    
    valid = ~np.isnan(qq)
    print("Total valid shots: ", qq[valid].shape[0])
    
    dfx = pd.DataFrame({'lon': lon[valid], 'lat': lat[valid], 'z': qq[valid]})
    dfx['z'] = dfx['z'].clip(lower=vmin, upper=vmax)
    
    # projecting points (parallelized)
    chunks = np.array_split(dfx, 8) # Split into N chunks
    
    with ProcessPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(project_chunk, chunk, crs=w.crs) for chunk in chunks]
        results = [f.result() for f in futures]
    
    gdf = pd.concat(results)
    gdf = gdf.to_crs(w.crs)
    xmin, ymin, xmax, ymax = gdf.total_bounds 
    x = gdf.geometry.x.values
    y = gdf.geometry.y.values
    
    field = gdf['z'].values # values to grid 
    
    # grid settings
    res = 500 # [m]
    grid_x, grid_y = np.meshgrid(
        np.arange(xmin, xmax, res),
        np.arange(ymin, ymax, res))
    
    out_png = home + f"LOLA/Figures/{nn}_{qw}_{res}m.png"
    out_tif = home + f"LOLA/gridded/{nn}_{qw}_{res}m.tif"
    out_ncount_png = home + f"LOLA/Figures/{nn}_{qw}_{res}m_ncount.png"
    out_ncount_tif = home + f"LOLA/gridded/{nn}_{qw}_{res}m_ncount.tif"
    
    # spatial averaging
    grid_z, xedges, yedges, _ = binned_statistic_2d(x, y, field, statistic='median',
        bins=[np.arange(xmin, xmax + res, res), np.arange(ymin, ymax + res, res)])
    grid_z = grid_z.T  # Flip axis to match grid orientation
    
    # data density map
    counts, xedges, yedges, _ = binned_statistic_2d(x, y, None, statistic='count',
        bins=[np.arange(xmin, xmax + res, res), np.arange(ymin, ymax + res, res)])
    counts = counts.T  # Flip axis to match grid orientation
    counts = counts.astype('float32', copy=False)
    
    #grid[counts < 2] = np.nan # Mask interpolated grid where point count < 2
    
    # interpolated map
    distance, indices = ndi.distance_transform_edt(np.isnan(grid_z), return_indices=True)
    search_rad = 10  # cells 
    fill_mask = np.isnan(grid_z) & (distance <= search_rad)
    grid_z[fill_mask] = grid_z[tuple(i[fill_mask] for i in indices)]
    
    # Mask where outside lat/lon bounds
    mask_bounds = (grid_y < ymin) | (grid_y > ymax) | (grid_x < xmin) | (grid_x > xmax)
    grid_z[mask_bounds] = np.nan
    counts[mask_bounds] = np.nan
    
    transform = from_origin(xmin, ymax, res, res)
    with rio.open(
        out_tif, 'w',
        driver='GTiff',
        height=grid_z.shape[0],
        width=grid_z.shape[1],
        count=1,
        dtype=grid_z.dtype,
        crs=gdf.crs,
        transform=transform) as new_dataset:
        new_dataset.write(np.flipud(grid_z), 1)  # flip Y-axis ; np.flipud(grid_z)
    
    # --- Plot interpolated map ---
    with rio.open(out_tif) as src:
        fig, ax = plt.subplots(figsize=(10, 8))
        im = show(src, ax=ax, cmap='viridis')
        ax.set_title(f"{qw} {res} m/px")
        ax.set_xlabel("Easting [m]")
        ax.set_ylabel("Northing [m]")
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="3%", pad=0.1)  # 5% width, 0.1 pad
        cbar = fig.colorbar(im.get_images()[0], cax=cax)
        cbar.set_label(f"{qw} [{un}]", fontsize=12)
        cbar.ax.tick_params(labelsize=10)
        #fig.colorbar(im.get_images()[0], ax=ax, label=f"{qw} ns")
        plt.savefig(out_png, dpi=300, bbox_inches='tight')
        plt.close()

nonpol_combined()
SP_combined()
NP_combined()