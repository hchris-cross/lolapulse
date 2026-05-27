#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Script to create figure panel (Figure 1) from gridded roughness maps.

Inputs:
- GeoTIFFs in simple cylindrical, north polar stereographic and south polar stereographic projections.

Output:
- PNG of a three panel figure
- PDF of a three panel figure
"""

import numpy as np
import rasterio as rio
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.path as mpath
import cmcrameri.cm as cmc
import cartopy.crs as ccrs
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
import matplotlib as mpl

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

ras_eqc = 'NO_nonpol_3_4_roughness_1000m.tif'
ras_np = 'NO_NP_3_4_roughness_1000m.tif'
ras_sp = 'NO_SP_3_4_roughness_1000m.tif'

out_png = 'maps_SE_1000mpp_batlow.png'
out_pdf = 'maps_SE_1000mpp_batlow.pdf'

cb_label = "RMS Roughness (m)" #"Std deviation of $W_y$ measurements (m)"

moon_globe = ccrs.Globe(semimajor_axis=1737400, semiminor_axis=1737400)
geo = ccrs.PlateCarree(globe=moon_globe) # for eqc and for graticules in all 3 proj

sp_ccrs = ccrs.Stereographic(
    central_latitude=-90,
    central_longitude=0,
    true_scale_latitude=-90,
    false_easting=0,
    false_northing=0,
    globe=moon_globe) # SP stereo

np_ccrs = ccrs.Stereographic(
    central_latitude=90,
    central_longitude=0,
    true_scale_latitude=90,
    false_easting=0,
    false_northing=0,
    globe=moon_globe) # NP stereo

def tangent_rotation_deg(lon, lat, raster_ccrs, geo):
    dlon = 0.2  # [deg]
    x1, y1 = raster_ccrs.transform_point(lon - dlon, lat, geo)
    x2, y2 = raster_ccrs.transform_point(lon + dlon, lat, geo)
    ang = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 360
    if 90 < ang < 270:
        ang = (ang + 180) % 360
    return ang

def lon_fmt_signed(lon):
    lon = ((lon + 180) % 360) - 180
    if lon == -180:
        lon = 180
    if abs(lon) < 1e-9:
        lon = 0.0
    return f"{int(lon):d}°" if float(lon).is_integer() else f"{lon:.1f}°"


# figure A (top row; double column)
def plot_eqc(ax, vmin, vmax):  # top row; spans both columns

    with rio.open(ras_eqc) as src:
        bounds = src.bounds
        xmin, ymin, xmax, ymax = bounds.left, bounds.bottom, bounds.right, bounds.top

        lon_min, lon_max = -180, 180
        lat_min, lat_max = -75, 75
        
        data = src.read(1) 

        im = ax.imshow(
            data,
            origin="upper",
            extent=(lon_min, lon_max, lat_min, lat_max),
            transform=geo,
            cmap=cmc.batlow,
            vmin=vmin,
            vmax=vmax)

        ax.set_extent((lon_min, lon_max, lat_min, lat_max), crs=geo)

        gl = ax.gridlines(
            crs=geo,
            draw_labels=False, # True
            xlocs=mticker.FixedLocator(np.arange(-180, 181, 30)),
            ylocs=mticker.FixedLocator(np.arange(-75, 76, 25)), # -90, -76 for SP ; 76, 91 for NP
            linewidth=0.3,
            alpha=1,
            color="w",
            linestyle="--")
        
        lon_labels = [f"{int(ii)}°" for ii in np.arange(-180, 181, 60)]
        lat_labels = [f"{int(ii)}°" for ii in np.arange(-75, 76, 25)]
        
        ax.set_xticks(np.arange(-180, 181, 60), crs=geo)
        ax.set_yticks(np.arange(-75, 76, 25), crs=geo,)
        ax.set_xticklabels(lon_labels)
        ax.set_yticklabels(lat_labels)
        ax.tick_params(axis="both", which="both", length=0, width=0, labelsize=7, colors="k")
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontweight("heavy")

    return im

# Figure B ; bottom-left
def plot_NP(ax, vmin, vmax):  

    with rio.open(ras_np) as src:

        bounds = src.bounds
        xmin, ymin, xmax, ymax = bounds.left, bounds.bottom, bounds.right, bounds.top

        data = src.read(1)

        im = ax.imshow(
            data,
            origin="upper",
            extent=(xmin, xmax, ymin, ymax),
            transform=np_ccrs,
            cmap=cmc.batlow,
            vmin=vmin,
            vmax=vmax)

        ax.set_extent((xmin, xmax, ymin, ymax), crs=np_ccrs)

        ax.gridlines(
            crs=geo,
            draw_labels=False,
            xlocs=mticker.FixedLocator(np.arange(-180, 181, 30)),
            ylocs=mticker.FixedLocator(np.arange(75, 90, 5)), # (76, 91, 5)
            linewidth=0.3,
            alpha=1,
            color="w",
            linestyle="--")

        # clip map to a circle
        theta = np.linspace(0, 2*np.pi, 361)
        circle = mpath.Path(np.vstack([0.5 + 0.5*np.cos(theta), 0.5 + 0.5*np.sin(theta)]).T)
        ax.set_boundary(circle, transform=ax.transAxes)

        lat_fmt = LatitudeFormatter(degree_symbol="°")

        # lon labels outside the rim
        lon_ticks = np.arange(-180, 181, 30)
        lat_for_lon_labels = 74.2
        for lon in lon_ticks:
            rot = tangent_rotation_deg(lon, lat_for_lon_labels, np_ccrs, geo)
            ax.text(
                lon, lat_for_lon_labels, lon_fmt_signed(lon),
                transform=geo,
                ha="center", va="center",
                rotation=rot, rotation_mode="anchor",
                fontsize=7, color="k", weight="heavy",
                clip_on=False,
                bbox=dict(facecolor="none", edgecolor="none", alpha=0.6, pad=1))

        # lat labels along one meridian
        lat_ticks = np.arange(80, 91, 5)
        lon_for_lat_labels = 180
        for lat in lat_ticks:
            ax.text(
                lon_for_lat_labels, lat, lat_fmt(lat),
                transform=geo,
                ha="center", va="center",
                fontsize=7, color="k", weight="heavy",
                clip_on=False,
                bbox=dict(facecolor="none", edgecolor="none", alpha=0.6, pad=1))

    return im

# Figure C ; bottom-right
def plot_SP(ax, vmin, vmax):

    with rio.open(ras_sp) as src:

        bounds = src.bounds
        xmin, ymin, xmax, ymax = bounds.left, bounds.bottom, bounds.right, bounds.top

        data = src.read(1)

        im = ax.imshow(
            data,
            origin="upper",
            extent=(xmin, xmax, ymin, ymax),
            transform=sp_ccrs,
            cmap=cmc.batlow,
            vmin=vmin,
            vmax=vmax)

        ax.set_extent((xmin, xmax, ymin, ymax), crs=sp_ccrs)

        ax.gridlines(
            crs=geo,
            draw_labels=False,
            xlocs=mticker.FixedLocator(np.arange(-180, 181, 30)),
            ylocs=mticker.FixedLocator(np.arange(-90, -76, 5)),
            linewidth=0.3,
            alpha=1,
            color="w",
            linestyle="--")

        # clip map to a circle
        theta = np.linspace(0, 2*np.pi, 361)
        circle = mpath.Path(np.vstack([0.5 + 0.5*np.cos(theta), 0.5 + 0.5*np.sin(theta)]).T)
        ax.set_boundary(circle, transform=ax.transAxes)

        lat_fmt = LatitudeFormatter(degree_symbol="°")

        # lon labels outside the rim
        lon_ticks = np.arange(-180, 181, 30)
        lat_for_lon_labels = -74.2
        for lon in lon_ticks:
            rot = tangent_rotation_deg(lon, lat_for_lon_labels, sp_ccrs, geo)
            ax.text(
                lon, lat_for_lon_labels, lon_fmt_signed(lon),
                transform=geo,
                ha="center", va="center",
                rotation=rot, rotation_mode="anchor",
                fontsize=7, color="k", weight="heavy",
                clip_on=False,
                bbox=dict(facecolor="none", edgecolor="none", alpha=0.6, pad=1))

        # lat labels along one meridian
        lat_ticks = np.arange(-90, -76, 5)
        lon_for_lat_labels = 180
        for lat in lat_ticks:
            ax.text(
                lon_for_lat_labels, lat, lat_fmt(lat),
                transform=geo,
                ha="center", va="center",
                fontsize=7, color="k", weight="heavy",
                clip_on=False,
                bbox=dict(facecolor="none", edgecolor="none", alpha=0.6, pad=1))

    return im


# creating one figure

fig = plt.figure(figsize=(7.0, 6.2))
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.12, wspace=0.10)

ax_eqc = fig.add_subplot(gs[0, :], projection=geo)

moon_globe = ccrs.Globe(semimajor_axis=1737400, semiminor_axis=1737400)
ax_np = fig.add_subplot(gs[1, 0], projection=np_ccrs)
ax_sp = fig.add_subplot(gs[1, 1], projection=sp_ccrs)

# Shared colorbar
def finite_vals(ras):
    with rio.open(ras) as src:
        a = src.read(1)
    return a[np.isfinite(a)].ravel()

stack = np.concatenate([finite_vals(ras_eqc), finite_vals(ras_np), finite_vals(ras_sp)])
vmin = np.nanpercentile(stack, 3)
vmax = np.nanpercentile(stack, 97)

# Plot panels
im = plot_eqc(ax_eqc, vmin, vmax)
plot_NP(ax_np, vmin, vmax)
plot_SP(ax_sp, vmin, vmax)

# panel letters 
ax_eqc.text(0.01, 0.98, "A", transform=ax_eqc.transAxes, ha="left", va="top", weight="bold")
ax_np.text(0.01, 0.98, "B", transform=ax_np.transAxes, ha="left", va="top", weight="bold")
ax_sp.text(0.01, 0.98, "C", transform=ax_sp.transAxes, ha="left", va="top", weight="bold")

# shared colorbar 
cax = fig.add_axes([0.92, 0.16, 0.02, 0.70])  # [left, bottom, width, height]
cbar = fig.colorbar(im, cax=cax)
cbar.set_label(cb_label, fontsize=9)
cbar.ax.tick_params(labelsize=8)

fig.subplots_adjust(left=0.07, right=0.90, top=0.96, bottom=0.07)

fig.savefig(out_png, dpi=600, bbox_inches='tight')
fig.savefig(out_pdf, bbox_inches='tight')
plt.close(fig)
