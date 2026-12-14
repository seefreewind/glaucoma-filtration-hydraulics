from pathlib import Path
import json,math,hashlib
import numpy as np,pandas as pd
O=Path(__file__).resolve().parents[1];P=O.parent/'BMMB_MMC_Covariate_Provenance_and_Robustness';R1=O.parent/'BMMB_MMC_R1_Maheshwari_Joint_Score_Qualification';R2=O.parent/'BMMB_MMC_R2_Residual_Fold_Score_Qualification';sid='INN005_BAKER2021_PANARELLI2024';b='M2';bd='S1'
def select(df,k):return df[(df.branch==b)&(df.boundary==bd)&(df.study==sid)&(df.model==k)]
scores=pd.read_csv(R2/'Reports/FINAL_M2_M3_LOSO_SCORES.csv');assert len(scores)==102
ab=select(scores,'ablation').iloc[0];tr=select(scores,'transient').iloc[0];assert ab.method=='RETAINED_ORIGINAL_R1_QUALIFIED' and tr.method=='EXISTING_ENDPOINT_BRIDGE'
old=pd.read_csv(R1/'Reports/OTHER_FOLD_32_VECTOR_DIAGNOSTICS.csv');g=select(old,'ablation');assert len(g)==3
outer=float(np.sqrt(g.MCSE_blocks.max()**2+g.log_score.var(ddof=1)/3))
q=select(pd.read_csv(P/'Reports/PREDICTIVE_MC_QA_STUDY_SCORES.csv'),'ablation');assert len(q)==3
sd=float(q.joint_lpd.std(ddof=1));proxy=math.sqrt(outer**2+sd**2)
f=R2/'Reports/FIVE_UNIT_EXISTING_ENDPOINT_AUDIT.csv';gr=pd.read_csv(f);gr=gr[gr.unit_id=='U3'];assert len(gr)==3
block=[]
for r in gr.itertuples():
 cr=np.array(json.loads(r.chain_roots));hr=np.array(json.loads(r.half_chain_roots));block.append(max(cr.std(ddof=1)/2,hr.std(ddof=1)/np.sqrt(8)))
tmc=math.sqrt(max(block)**2+gr.log_score.var(ddof=1)/3);tv=float(gr.log_score.mean());pair=math.sqrt(tmc**2+proxy**2)
qual=pd.read_csv(R2/'Reports/STUDY_PAIR_NUMERICAL_MCSE.csv');failed=qual[qual.critical_pair&~qual.qualified];assert len(failed)==1
assert failed.iloc[0].branch==b and failed.iloc[0].boundary==bd and failed.iloc[0].study==sid and failed.iloc[0].comparison=='transient_minus_ablation'
comparisons=pd.read_csv(R2/'Reports/FINAL_M2_M3_DELTA_ELPD.csv');assert len(comparisons)==8 and comparisons.qualified.sum()==7
r1q=select(pd.read_csv(R1/'Reports/OTHER_FOLD_RETAINED_SCORE_ERROR.csv'),'ablation').iloc[0]
original=select(pd.read_csv(P/'Reports/LOSO_STUDY_JOINT_SCORES.csv'),'ablation').joint_lpd.iloc[0]
rows=[]
for name,val,reported in [('transient_score',tv,tr.candidate_score),('transient_MCSE',tmc,tr.MCSE),('ablation_original_score',float(original),ab.historical_score),('old_32_outer_block_MCSE',outer,r1q.MCSE),('old_single_vector_three_seed_SD',sd,r1q.original_single_vector_seed_SD),('old_ablation_error_proxy',proxy,ab.MCSE),('old_pair_score_difference',tv-original,float(pd.read_csv(R2/'Reports/FINAL_LEAVE_ONE_STUDY_CONTRIBUTION.csv').query("branch=='M2' and boundary=='S1' and study==@sid and comparison=='transient_minus_ablation'").difference.iloc[0])),('old_paired_error_proxy',pair,failed.MCSE.iloc[0]),('critical_pair_threshold',.5,failed.MCSE_threshold.iloc[0])]:
 assert abs(val-reported)<1e-10
 rows.append(dict(quantity=name,independently_computed=val,previous_saved=reported,absolute_difference=abs(val-reported),passed=True))
pd.DataFrame(rows).to_csv(O/'Reports/ORIGINAL_BLOCK_INDEPENDENT_REPRODUCTION.csv',index=False)
unit=dict(unit_id='C1',branch=b,boundary=bd,study=sid,model='ablation',original_score=float(original),MCSE=outer,seed_range=float(np.ptp(g.log_score)),chain_range_max=float(g.chain_range.max()),original_minus_audit=float(original-g.log_score.mean()),qualified=True,existing_endpoint_posterior=str(P/'results'/b/bd/('ablation_'+sid+'.nc')),full_endpoint_posterior=str(P/'results'/b/bd/'ablation_FULL.nc'))
pd.DataFrame([unit]).to_csv(O/'Reports/SINGLE_TARGET_SCORE_UNIT.csv',index=False)
(O/'results/P0_REPRODUCTION.json').write_text(json.dumps(dict(target=unit,transient_score=tv,transient_MCSE=tmc,old_error_proxy=proxy,old_paired_proxy=pair,old_outer_MCSE=outer,single_vector_seed_SD=sd,required_ablation_error_for_pair=math.sqrt(.25-tmc**2)),indent=2))
(O/'Reports/SINGLE_COMPARATOR_ERROR_DECOMPOSITION.md').write_text('# 原阻断的独立复核\n\n由R1三个32向量重复的块误差与种子方差重算外层误差，再从主阶段三个单向量评分重算种子SD；由R2瞬态桥接的四链/八半链原始根重算瞬态MCSE。未直接复制0.550511或0.551456。\n\n'+pd.DataFrame(rows).to_markdown(index=False,floatfmt='.12f')+'\n\n旧消融0.550511是sqrt(32向量外层/块MCSE²+原单向量三种子SD²)，不是新桥采样MCSE，也不是不一致性上界或严格概率上界。三种子SD没有除sqrt(3)，因为实际保留的是一次单向量评分，不是三个评分的均值；它与32向量平滑积分误差属于不同估计量上的误差成分。这一工程组合倾向于避免仅用平滑积分误差低估原单向量评分误差，但存在成分重叠和有限重复方差的不确定性，不能称为严格保守上界。\n\n旧配对sqrt(瞬态桥接MCSE²+消融误差代理²)混合了桥接标准误近似和原评分误差代理，保留原名称的限定为“保守工程配对误差估计”。它按零协方差计算，没有实际估计协方差，未知相关性可能改变真实误差；不能假定有利的正相关。新消融桥接若取得资格，配对仍严格用相同平方和规则，两个成分都是同一桥接块/种子定义的MCSE近似，不因更有利而变更规则。\n\n瞬态MCSE固定不变时，配对<=0.5要求消融误差<='+str(math.sqrt(.25-tmc**2))+'；单评分仍须满足更严格的MCSE<=0.25及全部重叠/链/贡献ESS门槛。总数值误差只与重算研究间SE的10%比较，不能把单研究配对0.5门槛套到总MCSE。')
print(pd.DataFrame(rows).to_string(index=False))
