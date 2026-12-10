from plot_style_bmmb import *
import xarray as xr,numpy as np,pandas as pd
fig,aa=canvas(5.5);rows=[]
for axes,b in zip(aa,COL):
 with xr.open_dataset(R/f'results/{b}/transient_full.nc',group='posterior') as ds:
  for ax,(x,y,xlabel,ylabel) in zip(axes,[('g_leak_pf','tau_leak','Initial PF bypass (μL/(min·mmHg))','Bypass timescale (days)'),('gamma_r_mmc','delta_r_ref','MMC coefficient (mL/mg)','Reference bleb increment (mmHg·min/μL)')]):
   xx=ds[x].values.ravel();yy=ds[y].values.ravel();ax.hexbin(xx,yy,gridsize=40,cmap='cividis',mincnt=1,rasterized=True);ax.set(xlabel=xlabel,ylabel=ylabel);ax.text(.95,.95,b,ha='right',transform=ax.transAxes);rows.extend(dict(boundary=b,pair=x+';'+y,x=v,y=w) for v,w in zip(xx,yy))
panels(aa.ravel());save(fig,'ESM_Fig03b_Joint_Parameters',pd.DataFrame(rows),supp=True)
