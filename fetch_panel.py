"""Download public cBioPortal data into a private local cache. Run from the repository root."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,urllib.request as u,time
genes={'ERBB2':2064,'TP53':7157,'PIK3CA':5290,'GATA3':2625,'CDH1':999,'PTEN':5728,'AKT1':207,'RB1':5925,'BRCA1':672,'BRCA2':675,'MYC':4609,'CCND1':595}
cache=Path('raw')
def fetch(job):
    key,path=job
    f=cache/key
    if f.exists(): return
    for retry in range(3):
        try:
            b=u.urlopen('https://www.cbioportal.org/api/'+path,timeout=60).read()
            if not isinstance(json.loads(b),list):raise ValueError(key)
            f.write_bytes(b)
            return
        except Exception as ex:
            if retry==2:raise
            time.sleep(2)
if __name__=='__main__':
    cache.mkdir(exist_ok=True)
    jobs=[]
    for code,s,rna,cna in [('t','brca_tcga_pan_can_atlas_2018','rna_seq_v2_mrna','gistic'),('m','brca_metabric','mrna','cna')]:
        jobs.extend([(code+'clin',f'studies/{s}/clinical-data?clinicalDataType=PATIENT&projection=SUMMARY'),(code+'sample',f'studies/{s}/samples?projection=DETAILED'),(code+'seq',f'sample-lists/{s}_sequenced/sample-ids')])
        for g,id in genes.items():
            for kind,pr in [('exp',rna),('cn',cna),('mut','mutations')]:
                endpoint='mutations' if kind=='mut' else 'molecular-data'
                jobs.append((code+kind+g,f'molecular-profiles/{s}_{pr}/{endpoint}?sampleListId={s}_all&entrezGeneId={id}&projection=SUMMARY'))
    with ThreadPoolExecutor(5) as pool:list(pool.map(fetch,jobs))
