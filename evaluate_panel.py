"""Exploratory cross-platform OS analysis. Fit on TCGA, score METABRIC once."""
from fetch_panel import genes,cache,json,Path
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sksurv.util import Surv
from sksurv.metrics import concordance_index_censored,cumulative_dynamic_auc,integrated_brier_score
from sksurv.linear_model import CoxPHSurvivalAnalysis
import pandas as pd
import numpy as np
import hashlib

def cohort(key,age):
    def read(s):return json.loads((cache/(key+s)).read_bytes())
    pat=pd.DataFrame(read('clin')).pivot(index='patientId',columns='clinicalAttributeId',values='value')
    sam=pd.DataFrame(read('sample')).set_index('sampleId')
    sam=sam.loc[sam.index.isin(read('seq')) & (sam.sampleType=='Primary Solid Tumor')]
    sam=sam.sort_index().drop_duplicates('patientId')
    frame=sam[['patientId']].join(pat[[age,'OS_MONTHS','OS_STATUS']],on='patientId').rename(columns={age:'age'})
    frame['death']=frame.OS_STATUS.map({'1:DECEASED':1,'0:LIVING':0})
    for col in ['age','OS_MONTHS']:frame[col]=pd.to_numeric(frame[col],errors='coerce')
    for gene in genes:
        for kind in ('exp','cn'):
            v=pd.DataFrame(read(kind+gene)).set_index('sampleId').value
            assert v.index.is_unique
            frame[kind+gene]=pd.to_numeric(v,errors='coerce')
        if gene not in ('CCND1','MYC'):
            calls=read('mut'+gene)
            assert calls
            frame['mut'+gene]=frame.index.isin({z['sampleId'] for z in calls}).astype(float)
    frame=frame.dropna().query('OS_MONTHS>0 and age>0').copy()
    expr=['exp'+g for g in genes]
    frame[expr]=frame[expr].rank(axis=1,pct=True)
    assert frame.patientId.is_unique
    return frame.drop(columns=['death','OS_STATUS','OS_MONTHS','patientId']),Surv.from_arrays(frame.death.astype(bool),frame.OS_MONTHS)
def fit_model(x,y,alpha):
    return make_pipeline(StandardScaler(),CoxPHSurvivalAnalysis(alpha=alpha)).fit(x,y)
def c(y,r):return concordance_index_censored(y['event'],y['time'],r)[0]
def run():
    x,y=cohort('t','AGE')
    z,w=cohort('m','AGE_AT_DIAGNOSIS')
    assert list(x)==list(z)
    stats={'development':[len(x),int(y['event'].sum())],'evaluation':[len(z),int(w['event'].sum())]}
    print(stats,flush=True)
    # Evaluate on all eligible patients. Censor beyond 61 months for time-based metrics only.
    wc=w.copy()
    wc['event'][wc['time']>61]=False
    wc['time']=np.minimum(wc['time'],61)
    folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(x,y['event']))
    risk=[]
    for label,cols in [('age',['age']),('age_panel',list(x))]:
        scores={}
        for alpha in [1,10,100,1000]:
            scores[alpha]=float(np.mean([c(y[j],fit_model(x[cols].iloc[i],y[i],alpha).predict(x[cols].iloc[j])) for i,j in folds]))
        alpha=max(scores,key=scores.get)
        pipe=fit_model(x[cols],y,alpha)
        r=pipe.predict(z[cols])
        risk.append(r)
        grid=np.linspace(12,60,25)
        curves=pipe[-1].predict_survival_function(pipe[0].transform(z[cols]))
        sp=np.array([f(grid) for f in curves])
        # Estimate censoring distribution in the evaluation population. No refit of risk model.
        auc,_=cumulative_dynamic_auc(wc,wc,r,[12,36,60])
        ibs=integrated_brier_score(wc,wc,sp,grid)
        stats[label]=dict(alpha=alpha,tuning_C=scores,C=float(c(w,r)),auc12_36_60=auc.tolist(),IBS12_60=float(ibs))
        print(label,stats[label],flush=True)
    # Fast paired bootstrap using multiplicities of comparable pairs.
    t,e=w['time'],w['event']
    pairs=e[:,None]&((t[:,None]<t)|((t[:,None]==t)&~e))
    def values(r):
        delta=r[:,None]-r
        return pairs*((delta>1e-8)+.5*(np.abs(delta)<=1e-8))
    diff=values(risk[1])-values(risk[0])
    assert np.isclose(diff.sum()/pairs.sum(),stats['age_panel']['C']-stats['age']['C'])
    weights=np.random.default_rng(42).multinomial(len(w),np.ones(len(w))/len(w),size=1000).astype(float)
    def total(matrix):return ((weights@matrix)*weights).sum(axis=1)
    stats['delta_C']=float(diff.sum()/pairs.sum())
    stats['paired_95']=np.percentile(total(diff)/total(pairs),[2.5,97.5]).tolist()
    stats['inputs']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(cache.iterdir()) if f.name[0] in 'tm' and f.name[1:].startswith(('exp','cn','mut','clin','sample','seq'))}
    Path('panel_results.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':run()
