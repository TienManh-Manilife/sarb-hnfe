"""Read-only CSV audit. Writes data/audit.json for the report; never modifies raw files."""
import argparse, json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

FILES={'train':(['date','store_nbr','family'],['sales','onpromotion']), 'test':(['date','store_nbr','family'],['onpromotion']), 'stores':(['store_nbr'],[]), 'oil':(['date'],['dcoilwtico']), 'holidays_events':(['date','type','locale','locale_name','transferred'],[]), 'transactions':(['date','store_nbr'],['transactions']), 'sample_submission':(['id'],['sales'])}

def audit(raw, cutoff):
    frames={}; report=[]; issues=[]
    for name,(key,numerics) in FILES.items():
        df=pd.read_csv(raw/f'{name}.csv',low_memory=False); frames[name]=df
        required=set(key+numerics+(['id'] if name in ('train','test') else []))
        if not required.issubset(df.columns): raise ValueError(f'{name}: missing columns {required-set(df.columns)}')
        dup=int(df.duplicated(key).sum()) if name!='holidays_events' else int(df.duplicated().sum())
        missing_key=int(df[key].isna().any(axis=1).sum()); invalid=0
        if 'date' in df:
            parsed=pd.to_datetime(df.date,errors='coerce'); bad=int((parsed.isna()&df.date.notna()).sum()); invalid+=bad
            if bad: issues.append(f'{name}: {bad} malformed dates')
            df['date']=parsed
        for c in numerics:
            x=pd.to_numeric(df[c],errors='coerce'); bad=(df[c].notna()&(~np.isfinite(x)|((x<0) if c!='dcoilwtico' else False)))
            invalid+=int(bad.sum()); df[c]=x
        if dup or missing_key or invalid: issues.append(f'{name}: duplicate keys/rows={dup}, missing keys={missing_key}, invalid={invalid}')
        report.append(dict(file=name+'.csv',rows=len(df),missing=int(df.isna().sum().sum()),duplicates=int(df.duplicated().sum()),duplicate_keys=dup,invalid=invalid))
    tr,te,st,tx,sa=(frames[x] for x in ('train','test','stores','transactions','sample_submission'))
    for name,df in [('train',tr),('test',te)]:
        if df.id.isna().any() or not df.id.is_unique: issues.append(name+': id missing/duplicate')
        if not df.store_nbr.isin(st.store_nbr).all(): issues.append(name+': foreign store key')
    if not tx.store_nbr.isin(st.store_nbr).all(): issues.append('transactions: foreign store key')
    if set(tr.id)&set(te.id) or set(te.id)!=set(sa.id): issues.append('Train/test/submission id mismatch')
    if set(tr.family)!=set(te.family): issues.append('Family mismatch')
    if te.date.min()!=tr.date.max()+pd.Timedelta(days=1) or te.date.nunique()!=16: issues.append('Test date split mismatch')
    if len(te)!=28512: issues.append('Test expected 28512 rows')
    if st.isna().any().any(): issues.append('Missing store metadata')
    eda=tr.loc[(tr.date<=pd.Timestamp(cutoff))&tr.sales.notna()&np.isfinite(tr.sales)&(tr.sales>=0),['date','family','sales']].copy()
    if eda.empty: raise ValueError('No valid EDA observations')
    daily=eda.groupby('date').sales.sum().sort_index(); monthly=daily.groupby(daily.index.to_period('M')).sum(); zero=eda.assign(zero=eda.sales.eq(0)).groupby('family').zero.mean().sort_values(ascending=False)
    signal=np.log1p(daily.reindex(pd.date_range(daily.index.min(),daily.index.max())).interpolate()).diff().dropna().to_numpy(); ac=[]
    signal=signal-signal.mean(); den=float(np.dot(signal,signal))
    if den>0:
        for lag in [1,7,14,28,56,112,364,365]:
            if lag<len(signal): ac.append([lag,float(np.dot(signal[:-lag],signal[lag:])/den)])
    return dict(generated=datetime.now(timezone.utc).isoformat(),cutoff=cutoff,files=report,issues=issues,monthly=[[str(k),float(v)] for k,v in monthly.items()],family_zero=[[str(k),float(v)] for k,v in zero.items()],acf=ac)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--cutoff',default='2017-05-26');p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'data/audit.json');a=p.parse_args();r=audit(a.raw,a.cutoff);a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8');print(f'Wrote {a.out}; issues={len(r["issues"])}; EDA cutoff={a.cutoff}')
