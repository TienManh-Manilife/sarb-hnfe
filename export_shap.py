"""Export TreeSHAP for a single LightGBM component on genuine validation features."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--features',required=True,help='CSV exact numeric model features, in validation only');p.add_argument('--out',type=Path,default=Path('data/shap'));p.add_argument('--sample',type=int,default=2000);p.add_argument('--row',type=int,default=0);a=p.parse_args();m=lgb.Booster(model_file=a.model);x=pd.read_csv(a.features);names=m.feature_name()
    if list(x.columns)!=names: raise ValueError('Feature names and order must exactly match model')
    if not len(x) or a.sample<1 or not 0<=a.row<len(x): raise ValueError('Invalid sample or row')
    if not np.isfinite(x.to_numpy(dtype=float)).all(): raise ValueError('Feature matrix must be finite; use the original model preprocessing')
    sample=x.sample(n=min(a.sample,len(x)),random_state=2026);c=np.asarray(m.predict(sample,pred_contrib=True));local=np.asarray(m.predict(x.iloc[[a.row]],pred_contrib=True))[0]
    if c.ndim!=2 or c.shape[1]!=len(names)+1: raise ValueError('Only single-output regression models supported')
    np.testing.assert_allclose(c.sum(axis=1),m.predict(sample,raw_score=True),rtol=1e-6,atol=1e-6)
    np.testing.assert_allclose(local.sum(),m.predict(x.iloc[[a.row]],raw_score=True)[0],rtol=1e-6,atol=1e-6)
    a.out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({'feature':names,'mean_abs_shap':np.abs(c[:,:-1]).mean(axis=0)}).sort_values('mean_abs_shap',ascending=False).to_csv(a.out/'global_shap.csv',index=False)
    pd.DataFrame({'feature':['__base__']+names,'shap_value':[local[-1]]+list(local[:-1])}).to_csv(a.out/'local_shap.csv',index=False)
    print('Exported TreeSHAP contributions for raw component output (residual components need baseline added separately).')
if __name__=='__main__':main()
