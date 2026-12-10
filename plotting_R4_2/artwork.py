from pathlib import Path
import sys,pandas as pd,numpy as np
O=Path('revisions/BMMB_R4_2_Finalization_Exploratory_Design');R41=O.parent/'BMMB_R4_1_Bounded_Mean_Drift_Remediation';sys.path.insert(0,str(O/'Figures_Tables/Figure_Code'))
import plot_style_bmmb as st
st.O=O/'Figures_Tables';fig,aa=st.canvas(6.4);s=pd.read_csv(R41/'EARLY_EVENT_THRESHOLD_SENSITIVITY.csv');a=pd.read_csv(R41/'ORIGINAL_VS_SENSITIVITY_RESULTS.csv')
for (b,m),z in s.groupby(['boundary','model']):
 ls='--' if m.startswith('V2a') else '-';label=b+' '+m[:3];c=st.COL[b]
 for ax,key,lo,hi in [(aa[0,0],'risk_difference','risk_lo90','risk_hi90'),(aa[0,1],'composite_difference','composite_lo90','composite_hi90')]:
  ax.fill_between(z.threshold,z[lo],z[hi],color=c,alpha=.12);ax.plot(z.threshold,z[key],ls=ls,marker=st.MARK[b],c=c,label=label,ms=3);ax.axvline(6,c='.4',ls=':',lw=.8);ax.set(xlabel='Stress threshold (mmHg)',ylabel='Paired difference (pp)')
aa[0,0].legend(ncol=2,loc='lower left');aa[0,0].set_title('Early low-pressure event',fontsize=9);aa[0,1].set_title('Composite outcome',fontsize=9)
for i,((b,m),z) in enumerate(a.groupby(['boundary','model'])):
 for off,key,marker in [(-.12,'low','o'),(.12,'high18','^')]:
  r=z[z.outcome==key].iloc[0];aa[1,0].errorbar(r.difference,i+off,xerr=[[r.difference-r.lo90],[r.hi90-r.difference]],fmt=marker,c=st.COL[b],capsize=2)
aa[1,0].set(yticks=range(4),yticklabels=['S0 V2a','S0 V2b','S1 V2a','S1 V2b'],xlabel='Burden change (mmHg·day)');aa[1,0].axvline(0,c='.5',ls=':');aa[1,0].text(0,1.03,'Original 6 mmHg: circles: low-6; triangles: high-18',transform=aa[1,0].transAxes,fontsize=8)
d=pd.read_csv(O/'Figures_Tables/Figure_Data/Figure_06_panel_d.csv');d=d[(d.seal=='posterior_pf')&d.release_day.isin([1,21])].sort_values(['boundary','release_day']);left=np.zeros(len(d))
for col,color,label in [('P_AB_18_mean','#0072B2','Early-event free and late controlled'),('P_ABc_18_mean','#56B4E9','Early-event free but late uncontrolled'),('P_AcB_18_mean','#E69F00','Early event with late control'),('P_AcBc_18_mean','#D55E00','Early event and late uncontrolled')]:
 aa[1,1].barh(range(len(d)),d[col],left=left,color=color,label=label,height=.65);left+=d[col].to_numpy()
aa[1,1].set(yticks=range(len(d)),yticklabels=[r.boundary+(' Fixed' if r.release_day==1 else ' D21') for r in d.itertuples()],xlabel='Original V2b joint categories (%)',xlim=(0,100));aa[1,1].legend(loc='upper right',bbox_to_anchor=(1,-.24),fontsize=8)
st.panels(aa.ravel());st.save(fig,'Figure_06_Endpoint_Decomposition')
s.to_csv(O/'Figures_Tables/Figure_Data/Figure_06_threshold_source.csv',index=False)
print('New Figure6 complete')
