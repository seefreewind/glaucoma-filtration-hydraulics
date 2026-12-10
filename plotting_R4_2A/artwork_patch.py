from pathlib import Path
import shutil,sys
O=Path('revisions/BMMB_R4_2A_Editorial_Submission_Readiness');S=O.parent/'BMMB_R4_2_Finalization_Exploratory_Design';W=O/'work/artwork'
for n in ['Main_Figures','Supplementary_Figures','Figure_Data']:(W/n).mkdir(parents=True,exist_ok=True)
for n in ['main_figures.py','plot_style_bmmb.py']:
 t=(S/'Figures_Tables/Figure_Code'/n).read_text()
 if n=='main_figures.py':
  t=t.replace("a[3].contour(G,B,2+2*s,levels=[9],colors='white',linewidths=1)","cs=a[3].contour(G,B,2+2*s,levels=[9],colors='white',linewidths=1); a[3].clabel(cs,fmt={9:'9 mmHg switch'},inline=True,fontsize=8)")
  t=t.replace("xlabel='Bare lumen resistance'","xlabel='Bare-lumen resistance\\n(mmHg·min/μL)'")
 (O/'code'/n).write_text(t)
sys.path.insert(0,str(O/'code'));import main_figures as mf;import plot_style_bmmb as st
st.O=W;mf.O=W
mf.fig3();mf.fig4()
# Frozen original data are re-exported only for label edits; no inference or simulation is called.
for p in (S/'Figures_Tables/Main_Figures').iterdir():
 if p.is_file() and not p.name.startswith('._') and 'Preview' not in p.name:shutil.copyfile(p,O/'Main_Figures'/p.name)
for p in (W/'Main_Figures').iterdir():shutil.copyfile(p,O/'Main_Figures'/p.name)
folder=O/'Supplementary/Supplementary_Figures';folder.mkdir(exist_ok=True)
for p in (S/'Figures_Tables/Supplementary_Figures').iterdir():
 if p.is_file() and not p.name.startswith('._') and 'Preview' not in p.name:
  import re
  name=re.sub(r'ESM_Fig0([1-9])',r'ESM_Fig\1',p.name);shutil.copyfile(p,folder/name)
print('Figure 3/4 label exports complete; remaining current R4.2 artwork copied',flush=True)
