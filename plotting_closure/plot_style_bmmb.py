from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.font_manager import findfont,FontProperties
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'revisions/BMMB_Discussion_Mechanistic_Revision_R2';O=ROOT/'verification_output'
COL={'S0':'#0072B2','S1':'#D55E00'};MARK={'S0':'o','S1':'s'}
FONT='DejaVu Sans'
for candidate in ['Arial','Helvetica']:
 try:
  findfont(FontProperties(family=candidate),fallback_to_default=False);FONT=candidate;break
 except ValueError:pass
plt.rcParams.update({'font.family':FONT,'font.size':8,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'legend.frameon':False,'axes.linewidth':.8,'lines.linewidth':1.6,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
def panels(axs):
 for i,a in enumerate(axs):a.text(-.14,1.035,chr(97+i),transform=a.transAxes,fontweight='bold',fontsize=11,va='bottom')
def save(fig,name,data=None,supp=False):
 folder=O/('Supplementary_Figures' if supp else 'Main_Figures');folder.mkdir(parents=True,exist_ok=True);(O/'Figure_Data').mkdir(parents=True,exist_ok=True);fig.set_layout_engine('constrained');fig.canvas.draw()
 # EPS has no alpha: replace each collection/patch face by its equivalent white-background opaque blend for every format.
 for ax in fig.axes:
  for art in list(ax.collections)+list(ax.patches):
   alpha=art.get_alpha()
   if alpha is not None and alpha<1:
    fc=art.get_facecolor()
    try:
     import numpy as np
     fc=np.asarray(fc);fc=fc.reshape(-1,4);fc[:,:3]=1-alpha+alpha*fc[:,:3];fc[:,3]=1;art.set_facecolor(fc);art.set_alpha(1)
    except (ValueError,TypeError):pass
 for ext in ['pdf','svg','png']:
  fig.savefig(folder/(name+'.'+ext),dpi=(1200 if name.startswith(('Figure_01','Figure_04')) else 600) if ext=='tiff' else 180 if ext=='png' else 600,**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {}))
  if ext=='tiff':
   from PIL import Image
   target=folder/(name+'.tiff')
   with Image.open(target) as im:
    if im.mode=='RGBA':assert im.getchannel('A').getextrema()==(255,255)
    dpi=tuple(float(v) for v in im.info['dpi']);rgb=im.convert('RGB')
   rgb.save(target,dpi=dpi,compression='tiff_lzw')
 if data is not None:data.to_csv(O/'Figure_Data'/(name+'.csv'),index=False)
 plt.close(fig)
def canvas(h=5.4):return plt.subplots(2,2,figsize=(174/25.4,h),layout='constrained')
