from pathlib import Path
import sys,pandas as pd
O=Path('revisions/BMMB_R4_2_Finalization_Exploratory_Design');sys.path.insert(0,str(O/'Figures_Tables/Figure_Code'))
import plot_style_bmmb as st
st.O=O/'Figures_Tables'
x=pd.read_csv(O.parent/'BMMB_R4_1_Bounded_Mean_Drift_Remediation/MEAN_DRIFT_COMPARATORS.csv')
f,aa=st.canvas(4.5)
for ax,((b,m),g) in zip(aa.ravel(),x.groupby(['boundary','model'])):
 ax.scatter(g.plugin,g.virtual_plugin_latent,s=12,color=st.COL[b],alpha=.7)
 lo=min(g.plugin.min(),g.virtual_plugin_latent.min())-.5;hi=max(g.plugin.max(),g.virtual_plugin_latent.max())+.5
 ax.plot([lo,hi],[lo,hi],c='.4',ls='--',lw=.8)
 ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='Plug-in mean pressure (mmHg)',ylabel='Virtual-eye mean (mmHg)',title=b+' '+m[:3]);ax.set_aspect('equal')
st.panels(aa.ravel());st.save(f,'ESM_Fig13_Mean_Displacement',supp=True)
print('S13 exported from frozen R4.1 data')
