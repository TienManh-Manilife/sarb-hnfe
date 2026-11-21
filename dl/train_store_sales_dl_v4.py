# %% [markdown]
# # Store Sales — Deep Learning V4: Diversified Residual MLP Ensemble
#
# Baseline to beat: Kaggle Public RMSLE 0.38831 from DL-V3 V1 Ensemble.
# **Pure PyTorch**; no LightGBM, XGBoost or hardcoded prior test predictions.
#
# Key innovations:
# 1. Keep V3's two-core V1 Residual MLPs as a mandatory standalone baseline.
# 2. Add diverse V1 members (different regularization/capacity) and one family-aware MoE challenger.
# 3. Pre-register candidate blends; evaluate over 4 temporal folds in FULL, 5 in MAX.
# 4. Optional regularized family log calibration using **earlier validation folds only**.
# 5. Fix a V3 refit train/validation cosine-LR schedule discrepancy.
# 6. Produce separately submit-able V1-only, diversified, V4-only, and selected ensembles.
#
# Modes: SMOKE / FAST are only for verification; generated CSVs MUST NOT be submitted.
#        FULL (default) / MAX generate production submissions. GPU strongly recommended.
# No leaderboard score is assumed for V4 before submission.

# %%
# %%
from __future__ import annotations
import hashlib
import json
import math
import os
import random
import time
import warnings
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

# %%
# ==== DL-V4 CONFIGURATION ====
from dataclasses import replace

@dataclass
class Config:
    mode: str = 'FULL'            # SMOKE, FAST, FULL, MAX
    data_dir: str = ''            # auto-discover Kaggle dataset
    output_dir: str = '/kaggle/working' if Path('/kaggle/working').is_dir() else '/mnt/data/dl_v4_output'
    seed: int = 2026
    lookback: int = 112
    horizon: int = 16
    start_origin: str = '2014-03-01'
    val_origins: tuple[str,...] = ('2017-05-27','2017-06-28','2017-07-14','2017-07-30')
    train_stride: int = 5
    batch_size: int = 1024
    max_epochs: int = 25
    patience: int = 6
    lr: float = 8e-4
    weight_decay: float = 1.5e-4
    hidden_dim: int = 384
    depth: int = 4
    dropout: float = .12
    grad_clip: float = 1.
    use_amp: bool = True
    num_threads: int = 4
    train_final: bool = True
    save_fold_checkpoints: bool = False
    save_final_checkpoints: bool = True

    def resolved(self):
        c=replace(self)
        c.mode = str(c.mode).strip().upper()
        if c.mode not in ('SMOKE','FAST','FULL','MAX'):
            raise ValueError('mode must be one of SMOKE, FAST, FULL, MAX')
        if c.lookback != 112 or c.horizon != 16:
            raise ValueError('Fixed Kaggle pipeline needs 112 history days and 16 forecast days')
        if c.mode == 'MAX':
            c.val_origins=('2017-05-27','2017-06-12','2017-06-28','2017-07-14','2017-07-30')
        elif c.mode == 'FAST':
            c.val_origins=('2017-06-28','2017-07-30')
            c.train_stride=max(35,c.train_stride)
            c.max_epochs=min(2,c.max_epochs)
            c.patience=2
            c.batch_size=min(256,c.batch_size)
        elif c.mode == 'SMOKE':
            c.val_origins=('2017-07-30',)
            c.train_stride=max(56,c.train_stride)
            c.max_epochs=1
            c.patience=1
            c.batch_size=min(32,c.batch_size)
        c.val_origins=tuple(sorted(c.val_origins))
        for d in c.val_origins:
            if (pd.Timestamp(d) + pd.Timedelta(days=c.horizon)) > pd.Timestamp('2017-08-15'):
                raise ValueError(f'Validation origin {d} needs future known sales')
        return c


@dataclass(frozen=True)
class Member:
    tag: str
    family: str      # 'v1' or 'v4'
    seed: int
    hidden: int = 384
    depth: int = 4
    dropout: float = .12
    lr: float = .001
    wd: float = .00015
    recent_half_life: int = 0


def members_for_mode(mode):
    # Core V1 is intentionally kept equivalent to the successful V3 V1 branch.
    core=[
        Member('v1_2026','v1',2026),
        Member('v1_2033','v1',2033),
    ]
    if mode=='SMOKE':
        return [core[0],Member('v4_2081','v4',2081,384,4,.14,.00085,.0002)]
    if mode=='FAST':
        return core[:1]+[Member('v1_2047_reg','v1',2047,384,4,.18,.0008,.0003),
                         Member('v4_2081','v4',2081,384,4,.14,.00085,.0002)]
    full=core+[
        Member('v1_2047_reg','v1',2047,384,4,.18,.0008,.0003),
        Member('v1_2059_compact','v1',2059,256,3,.10,.00110,.0001),
        Member('v4_2081','v4',2081,384,4,.14,.00085,.0002),
    ]
    if mode=='MAX':
        full+= [
            Member('v1_2069_wide','v1',2069,512,4,.15,.00075,.0002),
            Member('v1_2077_recent','v1',2077,384,4,.12,.00090,.00015,540),
            Member('v4_2099','v4',2099,384,4,.18,.00075,.00025),
        ]
    return full


# Created BEFORE any call to run(), avoiding the historical CFG NameError.
RUN_MODE = os.environ.get('DL_V4_RUN_MODE', 'FULL')  # Kaggle default: FULL; change to MAX for higher-cost experiment
CFG = Config(mode=RUN_MODE, data_dir='', train_final=True)
print('DL-V4 mode:',RUN_MODE,'CUDA:',torch.cuda.is_available())

# %%
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def discover_input(root=''):
    """Find actual Kaggle-mounted train/test pair, no presumed usernames."""
    candidates = []
    if root:
        p = Path(root)
        if p.is_file() and p.suffix.lower() == '.zip':
            return ('zip', p)
        candidates.extend((p, p / 'datasets'))
    candidates.extend([
        Path('/kaggle/input/datasets/tienmanh2107/dataset-store-sales/datasets'),
        Path('/kaggle/input/store-sales-time-series-forecasting'),
        Path('/mnt/data/dataset'),
        Path.cwd() / 'datasets',
    ])
    seen = set()
    for p in candidates:
        if str(p) not in seen and (p / 'train.csv').is_file() and (p / 'test.csv').is_file():
            return ('dir', p)
        seen.add(str(p))
    kaggle_root = Path('/kaggle/input')
    if kaggle_root.is_dir():
        for p in kaggle_root.rglob('train.csv'):
            if (p.parent / 'test.csv').is_file():
                return ('dir', p.parent)
    zpath = Path('/mnt/data/ml.zip')
    if zpath.is_file():
        return ('zip', zpath)
    raise FileNotFoundError('train.csv + test.csv not found: attach Store Sales dataset via Kaggle Add Input.')


def read_tables(source):
    kind, location = source
    names = ('train', 'test', 'stores', 'oil', 'holidays_events', 'sample_submission')
    if kind == 'dir':
        return {n: pd.read_csv(location / (n + '.csv'), low_memory=False) for n in names}
    if kind == 'zip':
        with zipfile.ZipFile(location) as z:
            return {n: pd.read_csv(z.open('datasets/' + n + '.csv'), low_memory=False) for n in names}
    raise ValueError(f'Unknown source kind: {kind}')


# %%
def make_calendar_features(dates):
    d = pd.DatetimeIndex(dates)
    dow = d.dayofweek.to_numpy()
    day = d.day.to_numpy()
    mon = d.month.to_numpy()
    doy = d.dayofyear.to_numpy()
    ismonthend = np.asarray(d.is_month_end, dtype='float32')
    payday = np.asarray((day == 15) | d.is_month_end, dtype='float32')
    return np.column_stack([
        np.sin(2*np.pi*dow/7), np.cos(2*np.pi*dow/7),
        np.sin(2*np.pi*doy/365.25), np.cos(2*np.pi*doy/365.25),
        np.sin(2*np.pi*mon/12), np.cos(2*np.pi*mon/12),
        (dow >= 5).astype('float32'), ismonthend, payday,
        (day <= 5).astype('float32'),
    ]).astype('float32')


class Panel:
    """Leakage-safe panel and batch creator. All sales features <= forecast origin."""
    def __init__(self, tables):
        train, test, stores = (tables[k].copy() for k in ('train','test','stores'))
        train['date'] = pd.to_datetime(train['date'])
        test['date'] = pd.to_datetime(test['date'])
        self.train_last = train.date.max()
        self.date_index = pd.date_range(train.date.min(), test.date.max(), freq='D')
        self.dt0 = self.date_index[0]
        self.num_days = len(self.date_index)
        self.stores = sorted(train.store_nbr.unique().astype(int).tolist())
        self.families = sorted(train.family.unique().tolist())
        self.S = len(self.stores)*len(self.families)
        self.store_to_idx = {s: i for i,s in enumerate(self.stores)}
        self.family_to_idx = {s: i for i,s in enumerate(self.families)}
        self.static = pd.MultiIndex.from_product(
            (self.stores,self.families),names=('store_nbr','family')).to_frame(index=False)
        store_meta = stores.set_index('store_nbr').loc[self.static.store_nbr].reset_index()
        self.cat, self.vocab = {}, {}
        self.cat['store'] = np.asarray([self.store_to_idx[x] for x in self.static.store_nbr],dtype='int64')
        self.cat['family'] = np.asarray([self.family_to_idx[x] for x in self.static.family],dtype='int64')
        self.vocab.update(store=len(self.stores),family=len(self.families))
        for k in ('city','state','type','cluster'):
            codes = pd.Categorical(store_meta[k].fillna('MISSING').astype(str))
            self.cat[k] = codes.codes.astype('int64')
            self.vocab[k] = len(codes.categories)
        self.storeids = self.cat['store']
        self.sales = np.zeros((self.num_days,self.S),dtype='float32')
        self.seen = np.zeros_like(self.sales)
        self.promo = np.zeros_like(self.sales)
        for df, istrain in ((train,True),(test,False)):
            didx = (df.date-self.dt0).dt.days.to_numpy(dtype='int32')
            stidx = df.store_nbr.map(self.store_to_idx).to_numpy(dtype='int32')
            fmidx = df.family.map(self.family_to_idx).to_numpy(dtype='int32')
            if np.any(stidx < 0) or np.any(fmidx < 0):
                raise ValueError('Unrecognized store/family')
            sid = stidx*len(self.families)+fmidx
            self.promo[didx,sid] = df.onpromotion.to_numpy(dtype='float32')
            if istrain:
                self.sales[didx,sid] = np.maximum(0, df.sales.to_numpy(dtype='float32'))
                self.seen[didx,sid] = 1
        self.test_rows = test.copy()
        self.test_indices = (test.date-self.dt0).dt.days.to_numpy(dtype='int32')
        self.test_sids = (test.store_nbr.map(self.store_to_idx).to_numpy(dtype='int32') *
                          len(self.families) + test.family.map(self.family_to_idx).to_numpy(dtype='int32'))
        self.time = make_calendar_features(self.date_index)
        self.event = np.zeros((self.num_days,len(self.stores),3), dtype='float32')
        holidays = tables['holidays_events'].copy()
        holidays['date'] = pd.to_datetime(holidays['date'])
        st = stores.set_index('store_nbr').loc[self.stores]
        store_state = st['state'].astype(str).to_numpy()
        store_city = st['city'].astype(str).to_numpy()
        for rec in holidays.itertuples(index=False):
            ix = (pd.Timestamp(rec.date)-self.dt0).days
            if ix < 0 or ix >= self.num_days:
                continue
            if rec.locale == 'National':
                ids = np.arange(len(self.stores))
            elif rec.locale == 'Regional':
                ids = np.flatnonzero(store_state == str(rec.locale_name))
            elif rec.locale == 'Local':
                ids = np.flatnonzero(store_city == str(rec.locale_name))
            else:
                continue
            typ = str(rec.type)
            transferred = str(rec.transferred).lower() in ('true','1')
            if typ == 'Work Day':
                self.event[ix,ids,2] = 1
            elif typ == 'Event':
                self.event[ix,ids,1] = 1
            elif typ in ('Holiday','Transfer','Additional','Bridge') and not transferred:
                self.event[ix,ids,0] = 1
        self.event[:,:,0] *= (1-self.event[:,:,2])
        oil = tables['oil'].copy()
        oil['date'] = pd.to_datetime(oil.date)
        oil = (oil.drop_duplicates('date').set_index('date')['dcoilwtico']
               .reindex(self.date_index).ffill().bfill())
        self.oil = ((oil.fillna(50).to_numpy(dtype='float32')-65)/30).astype('float32')
        self.hist_idx = np.arange(-111,1,dtype='int32')
        self.fut_idx = np.arange(1,17,dtype='int32')
        self.hist_dim = 3
        self.future_dim = 1+len(self.time[0])+3+1+2
        self.static_dim = 11
        print(f'Panel: {self.num_days} days, {self.S} series; last train {self.train_last.date()}; horizon 16')

    def date_id(self,date):
        ix = (pd.Timestamp(date)-self.dt0).days
        if not 0<=ix<self.num_days:
            raise ValueError(f'Date outside panel: {date}')
        return ix

    def anchor_array(self,cutoff_date,start_date,step):
        end = self.date_id(cutoff_date) - 16
        start = max(394,self.date_id(start_date),len(self.hist_idx))
        result = np.arange(start,end+1,step,dtype='int32')
        if len(result)<1:
            raise ValueError('No available training anchors for this cutoff')
        return result

    def batch(self,orig,sid,with_target=True):
        orig = np.asarray(orig,dtype='int32')
        sid = np.asarray(sid,dtype='int32')
        if np.any(orig < 394) or np.any(orig+16 >= self.num_days):
            raise ValueError('Unsafe forecast origin')
        past_i = orig[:,None]+self.hist_idx
        fut_i = orig[:,None]+self.fut_idx
        py = np.maximum(self.sales[past_i,sid[:,None]],0)
        ps = self.seen[past_i,sid[:,None]]
        pp = self.promo[past_i,sid[:,None]]
        lp = np.log1p(py)
        lvl28 = (lp[:,-28:]*ps[:,-28:]).sum(1)/np.maximum(ps[:,-28:].sum(1),1)
        std28 = np.sqrt((np.square(lp[:,-28:]-lvl28[:,None])*ps[:,-28:]).sum(1)/
                        np.maximum(ps[:,-28:].sum(1),1))
        hist = np.stack((np.clip(lp-lvl28[:,None],-5,5),
                         np.log1p(np.maximum(pp,0))/5,ps),axis=2).astype('float32')
        h = self.fut_idx[None,:]
        k = np.ceil(h/7).astype('int32')
        week_i = orig[:,None,None]+h[:,:,None]-7*k[:,:,None]-7*np.arange(8,dtype='int32')[None,None,:]
        ly_i = orig[:,None,None]+h[:,:,None]-np.array([357,364,371],dtype='int32')[None,None,:]
        assert week_i.max()<=orig.max() and ly_i.max()<=orig.max()
        week_v = np.maximum(self.sales[week_i,sid[:,None,None]],0)
        week_ok = self.seen[week_i,sid[:,None,None]]
        weekly = (np.log1p(week_v)*week_ok).sum(2)/np.maximum(week_ok.sum(2),1)
        ly_v = np.maximum(self.sales[ly_i,sid[:,None,None]],0)
        ly_ok = self.seen[ly_i,sid[:,None,None]]
        yearly = (np.log1p(ly_v)*ly_ok).sum(2)/np.maximum(ly_ok.sum(2),1)
        baseline = (.7*weekly+.3*lvl28[:,None]).astype('float32')
        last7 = lp[:,-7:].mean(1)
        mean14 = lp[:,-14:].mean(1)
        mean56 = lp[:,-56:].mean(1)
        mean112 = lp.mean(1)
        zeros28 = ((py[:,-28:]<=0)&(ps[:,-28:]>0)).sum(1)/np.maximum(ps[:,-28:].sum(1),1)
        zeros112 = ((py<=0)&(ps>0)).sum(1)/np.maximum(ps.sum(1),1)
        summary = np.column_stack([
            lvl28,std28,last7,mean14,mean56,mean112,zeros28,zeros112,
            np.log1p(np.maximum(pp[:,-28:],0)).mean(1)/5,
            last7-mean56,np.log1p(py[:,-1]),
        ]).astype('float32')
        promo_f = np.log1p(np.maximum(self.promo[fut_i,sid[:,None]],0))/5
        tf = self.time[fut_i]
        evt = self.event[fut_i,self.storeids[sid,None]]
        oil = self.oil[fut_i][...,None]
        future = np.concatenate((promo_f[...,None],tf,evt,oil,
            ((yearly-lvl28[:,None])/4)[...,None],
            ((weekly-lvl28[:,None])/4)[...,None]),axis=2).astype('float32')
        cat = np.column_stack([self.cat[x][sid] for x in
                               ('store','family','city','state','type','cluster')]).astype('int64')
        result = {'hist':hist,'future':future,'summary':summary,'baseline':baseline,'cat':cat}
        if with_target:
            targets = self.sales[fut_i,sid[:,None]]
            mask = self.seen[fut_i,sid[:,None]]
            result['target'] = np.log1p(np.maximum(targets,0)).astype('float32')
            result['target_mask'] = mask.astype('float32')
        return result


# %%
def tensor_batch(b,device):
    return {k:torch.as_tensor(v,device=device) for k,v in b.items()}


class ResidualBlock(nn.Module):
    def __init__(self,dim,drop):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(dim,dim),nn.GELU(),nn.Dropout(drop),
                                    nn.Linear(dim,dim),nn.Dropout(drop))
        self.norm = nn.LayerNorm(dim)
    def forward(self,x):
        return self.norm(x+self.layers(x))


class CategoryEmbeddings(nn.Module):
    KEYS = ('store','family','city','state','type','cluster')
    SIZES = (16,16,8,8,4,5)
    def __init__(self,panel):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(panel.vocab[k],dim)
                                   for k,dim in zip(self.KEYS,self.SIZES)])
        self.dim = sum(self.SIZES)
    def forward(self,cat):
        return torch.cat([m(cat[:,i]) for i,m in enumerate(self.embs)],dim=-1)


class DL_V1_Net(nn.Module):
    """Faithful V1 neural baseline for validation-gated V2 neural ensemble."""
    def __init__(self,panel,cfg):
        super().__init__()
        self.embs = CategoryEmbeddings(panel)
        dim = cfg.lookback*panel.hist_dim + cfg.horizon*panel.future_dim + panel.static_dim + cfg.horizon + self.embs.dim
        self.stem = nn.Sequential(nn.Linear(dim,cfg.hidden_dim),nn.LayerNorm(cfg.hidden_dim),nn.GELU())
        self.blocks = nn.Sequential(*[ResidualBlock(cfg.hidden_dim,cfg.dropout) for _ in range(cfg.depth)])
        self.head = nn.Linear(cfg.hidden_dim,cfg.horizon)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
    def forward(self,b):
        x = torch.cat((b['hist'].flatten(1),b['future'].flatten(1),b['summary'],
                       b['baseline'],self.embs(b['cat'])),dim=1)
        return b['baseline']+self.head(self.blocks(self.stem(x)))

# %%
class DL_V4_FamilyMoE(nn.Module):
    """A V1-style flat residual MLP with 3 gated family-aware residual experts.

    Predicts in log1p space as residual to the same leakage-safe baseline.
    Zero-initialization makes the initial model equivalent to the baseline.
    This *challenger* is never forced into the ensemble: validation chooses.
    """
    def __init__(self,panel,cfg):
        super().__init__()
        self.embs=CategoryEmbeddings(panel)
        h=cfg.hidden_dim
        in_dim = cfg.lookback*panel.hist_dim+cfg.horizon*panel.future_dim+panel.static_dim+cfg.horizon+self.embs.dim
        self.stem=nn.Sequential(nn.Linear(in_dim,h),nn.LayerNorm(h),nn.GELU())
        self.blocks=nn.Sequential(*[ResidualBlock(h,cfg.dropout) for _ in range(cfg.depth)])
        self.shared_head=nn.Linear(h,cfg.horizon)
        self.gate=nn.Sequential(nn.Linear(self.embs.dim+panel.static_dim,80),nn.GELU(),nn.Linear(80,3))
        self.experts=nn.ModuleList([
            nn.Sequential(nn.Linear(h,max(64,h//3)),nn.GELU(),nn.Dropout(cfg.dropout),
                          nn.Linear(max(64,h//3),cfg.horizon)) for _ in range(3)
        ])
        self.family_offset=nn.Embedding(panel.vocab['family'],cfg.horizon)
        nn.init.zeros_(self.shared_head.weight)
        nn.init.zeros_(self.shared_head.bias)
        for expert in self.experts:
            nn.init.zeros_(expert[-1].weight)
            nn.init.zeros_(expert[-1].bias)
        nn.init.zeros_(self.family_offset.weight)

    def forward(self,b):
        emb=self.embs(b['cat'])
        x=torch.cat((b['hist'].flatten(1),b['future'].flatten(1),b['summary'],
                     b['baseline'],emb),dim=1)
        z=self.blocks(self.stem(x))
        w=F.softmax(self.gate(torch.cat((emb,b['summary']),dim=1)),dim=-1)
        experts=torch.stack([m(z) for m in self.experts],dim=1)
        conditional=torch.sum(experts*w.unsqueeze(-1),dim=1)
        return (b['baseline']+self.shared_head(z)+.35*conditional
                +.10*self.family_offset(b['cat'][:,1]))


def make_net(member,panel,cfg):
    mcfg=replace(cfg,hidden_dim=member.hidden,depth=member.depth,dropout=member.dropout)
    if member.family=='v1': return DL_V1_Net(panel,mcfg)
    if member.family=='v4': return DL_V4_FamilyMoE(panel,mcfg)
    raise ValueError('Unexpected model family: '+member.family)

# %%
def val_rmsle_from_log(pred,y,mask):
    p = np.maximum(pred,0)
    return float(np.sqrt((np.square(p-y)*mask).sum()/max(mask.sum(),1)))


def predict_all(net,panel,origin,device,batch_size,with_labels=True,use_amp=True):
    net.eval()
    preds,targets,masks=[],[],[]
    with torch.inference_mode():
        for s in range(0,panel.S,batch_size):
            sid = np.arange(s,min(panel.S,s+batch_size),dtype='int32')
            orig = np.full(len(sid),origin,dtype='int32')
            b = tensor_batch(panel.batch(orig,sid,with_target=with_labels),device)
            with torch.autocast('cuda',dtype=torch.float16,enabled=device.type=='cuda' and use_amp):
                p = net(b)
            pred = p.float().clamp(0,15).cpu().numpy()
            preds.append(pred)
            if with_labels:
                targets.append(b['target'].cpu().numpy())
                masks.append(b['target_mask'].cpu().numpy())
    result = np.concatenate(preds)
    assert result.shape == (panel.S,16)
    if with_labels:
        return result,np.concatenate(targets),np.concatenate(masks)
    return result


def leakage_audit(panel):
    origin = panel.date_id('2017-07-30')
    origins = np.array([origin]*4,dtype='int32')
    sid = np.array([0,1,2,3],dtype='int32')
    before = panel.batch(origins,sid,with_target=False)
    old = panel.sales[origin+1:origin+17,:4].copy()
    try:
        panel.sales[origin+1:origin+17,:4] = 1.e8
        after = panel.batch(origins,sid,with_target=False)
    finally:
        panel.sales[origin+1:origin+17,:4] = old
    for k in before:
        if not np.array_equal(before[k],after[k]):
            raise AssertionError('Future sales leakage in '+k)
    print('Leakage audit PASSED (future sales cannot affect model inputs).')


# %%


def make_submission(log_preds,panel,path):
    """Log-space forecast [S,16] in exact test-row order."""
    origin=panel.date_id(panel.train_last)
    horizon_id=panel.test_indices-origin-1
    assert horizon_id.min()==0 and horizon_id.max()==15
    sales=np.expm1(np.clip(log_preds[panel.test_sids,horizon_id],0,15)).clip(0)
    sub=panel.test_rows[['id']].copy()
    sub['sales']=np.round(sales,6)
    assert len(sub)==len(panel.test_rows)==28512
    assert sub.id.equals(panel.test_rows.id)
    assert np.isfinite(sub.sales).all() and (sub.sales>=0).all()
    sub.to_csv(path,index=False,float_format='%.6f')
    print('Output:',path,'rows:',len(sub),'min:',float(sub.sales.min()),'max:',float(sub.sales.max()))
    return str(path)


def validate_input(panel):
    if panel.S!=1782 or len(panel.test_rows)!=28512:
        raise ValueError('Unexpected panel shape; expected 1782 series and 28,512 test rows.')
    if str(panel.train_last.date())!='2017-08-15':
        raise ValueError(f'Unexpected train endpoint: {panel.train_last}')
    expected=pd.Timestamp('2017-08-16')
    if panel.test_rows.date.min()!=expected:
        raise ValueError('Unexpected test start date')
    leakage_audit(panel)

# %%
def train_member(panel,cfg,member,device,cutoff,validation_origin=None,fixed_epochs=None,checkpoint_path=None,legacy_schedule=False):
    seed_everything(member.seed)
    net=make_net(member,panel,cfg).to(device)
    anchors=panel.anchor_array(cutoff,cfg.start_origin,cfg.train_stride)
    if cfg.mode=='SMOKE': anchors=anchors[-2:]
    count=int(len(anchors)*panel.S)
    opt=torch.optim.AdamW(net.parameters(),lr=member.lr,weight_decay=member.wd)
    epochs=int(fixed_epochs if fixed_epochs is not None else cfg.max_epochs)
    # CRUCIAL fix vs V3: refit uses the SAME LR schedule as validation for the first N epochs.
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,
        T_max=(epochs if legacy_schedule else cfg.max_epochs), eta_min=cfg.lr*.1)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda' and cfg.use_amp)
    rng=np.random.default_rng(member.seed+panel.date_id(cutoff))
    best,be,stale,best_state=np.inf,0,0,None
    logs=[]
    print(f'TRAIN {member.tag} cutoff={cutoff}, {len(anchors)} anchors, {count:,} windows; '
          f'epochs={epochs}, lr={member.lr:g}, dropout={member.dropout:g}')
    for epoch in range(1,epochs+1):
        t0=time.time()
        net.train()
        if cfg.mode=='SMOKE':
            ids=rng.choice(count,size=min(32,count),replace=False)
        elif cfg.mode=='FAST':
            ids=rng.choice(count,size=min(4096,count),replace=False)
        elif member.recent_half_life>0:
            age=(anchors[-1]-anchors).astype('float64')
            prob=np.exp(-np.log(2)*age/member.recent_half_life)
            prob/=prob.sum()
            a=rng.choice(len(anchors),size=count,replace=True,p=prob)
            s=rng.integers(panel.S,size=count)
            ids=a*panel.S+s
        else:
            ids=rng.permutation(count)
        sum_loss,n_obs=0.,0.
        for i in range(0,len(ids),cfg.batch_size):
            sel=ids[i:i+cfg.batch_size]
            origin=anchors[sel//panel.S]
            sid=(sel%panel.S).astype('int32')
            b=tensor_batch(panel.batch(origin,sid,with_target=True),device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16,enabled=device.type=='cuda' and cfg.use_amp):
                p=net(b)
                mask=b['target_mask']
                loss=(torch.square(p-b['target'])*mask).sum()/mask.sum().clamp(min=1)
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError(f'Invalid loss: {member.tag}, epoch {epoch}')
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(),cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            nn_=float(mask.sum().item())
            sum_loss+=float(loss.item())*nn_
            n_obs+=nn_
            if cfg.mode=='SMOKE':break
        scheduler.step()
        if validation_origin is not None:
            pred,y,mask=predict_all(net,panel,panel.date_id(validation_origin),device,cfg.batch_size,
                                   use_amp=cfg.use_amp)
            score=val_rmsle_from_log(pred,y,mask)
        else:
            score=float('nan')
        log={'member':member.tag,'family':member.family,'seed':member.seed,
             'cutoff':cutoff,'epoch':epoch,'train_log_mse':sum_loss/max(n_obs,1),
             'val_rmsle':score,'seconds':round(time.time()-t0,2)}
        logs.append(log)
        print(f'  epoch {epoch:02d}/{epochs} train_log_mse={log["train_log_mse"]:.5f} '
              f'val_RMSLE={score:.5f} time={log["seconds"]:.1f}s')
        if validation_origin is not None:
            if score<best-1e-4:
                best,be,stale=score,epoch,0
                best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            else:
                stale+=1
            if stale>=cfg.patience:
                print(f'  EARLY STOP best_epoch={be} val={best:.6f}')
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    if checkpoint_path:
        torch.save({'state_dict':net.state_dict(),'member':asdict(member),
                    'config':asdict(cfg),'best_epoch':be,'val_rmsle':best,
                    'panel_vocab':panel.vocab},str(checkpoint_path))
    return net,pd.DataFrame(logs),be,best


def average(arrs):
    if not arrs:raise ValueError('Cannot average empty predictions')
    return np.mean(np.stack(arrs,axis=0),axis=0).astype('float32')


def group_predictions(predictions,members):
    v1=[m for m in members if m.family=='v1']
    v4=[m for m in members if m.family=='v4']
    assert v1 and v4
    primary=average([predictions[m.tag] for m in v1[:min(2,len(v1))]])
    diverse=average([predictions[m.tag] for m in v1])
    expert=average([predictions[m.tag] for m in v4])
    return {'v1_core':primary,'v1_diverse':diverse,'v4_expert':expert}


# Candidate weights are fixed before looking at any validation or leaderboard scores.
# Some candidates apply *prequential* family-specific log bias calibrated from earlier folds only.
CANDIDATES={
    'v1_core':                  ((1.,0.,0.),0.),
    'v1_diverse':               ((0.,1.,0.),0.),
    'v1_core_diverse_50':       ((.5,.5,0.),0.),
    'v1_diverse_v4_10':         ((0.,.90,.10),0.),
    'v1_diverse_v4_20':         ((0.,.80,.20),0.),
    'v1_diverse_v4_35':         ((0.,.65,.35),0.),
    'v1_diverse_v4_50':         ((0.,.50,.50),0.),
    'v4_expert_only':           ((0.,0.,1.),0.),
    'v1_diverse_cal25':         ((0.,1.,0.),.25),
    'v1_diverse_v4_20_cal25':   ((0.,.80,.20),.25),
}


def combo(groups,weights):
    if abs(sum(weights)-1)>1e-5:raise ValueError('Candidate weights must sum to 1')
    return sum(groups[key]*w for key,w in zip(('v1_core','v1_diverse','v4_expert'),weights) if w).astype('float32')


def family_adjustment(prior_folds,candidate,panel):
    """Log-space family bias from previous validation folds only.

    When evaluating fold i, future folds are NEVER used, avoiding look-ahead.
    For the final test, every historical validation fold is prior to test.
    """
    fam=np.asarray(panel.cat['family'],dtype=np.int32)
    nf=len(panel.families)
    sums=np.zeros(nf,dtype='float64')
    counts=np.zeros(nf,dtype='float64')
    if not prior_folds:return np.zeros(nf,dtype='float32')
    weights,cal=CANDIDATES[candidate]
    for fold in prior_folds:
        pred=combo(fold['groups'],weights)
        error=(fold['target']-pred)*fold['mask']
        # Each family contains 54 stores and 16 forecast days.
        np.add.at(sums,fam,error.sum(axis=1))
        np.add.at(counts,fam,fold['mask'].sum(axis=1))
    means=sums/np.maximum(counts,1.)
    # Shrink toward no correction to mitigate small family bias overfitting.
    shrink=counts/(counts+1800.)
    return np.clip(means*shrink,-.10,.10).astype('float32')


def predict_candidate(groups,candidate,prior_folds,panel):
    weights,cal=CANDIDATES[candidate]
    raw=combo(groups,weights)
    if cal:
        bias=family_adjustment(prior_folds,candidate,panel)
        raw=raw+float(cal)*bias[panel.cat['family'],None]
    return raw.astype('float32')


def rank_candidates(folds,panel):
    """Strict time-ordered prequential validation of weighted neural ensembles."""
    if len(folds)<2:raise ValueError('Multiple folds required for robust selection')
    results={}
    for i,fold in enumerate(folds):
        out={}
        for cand in CANDIDATES:
            pred=predict_candidate(fold['groups'],cand,folds[:i],panel)
            out[cand]=val_rmsle_from_log(pred,fold['target'],fold['mask'])
        results[fold['origin']]=out
    dates=list(results)
    w=np.linspace(1.,1.8,len(dates))
    w/=w.sum()
    base=np.array([results[d]['v1_core'] for d in dates])
    rows=[]
    for candidate in CANDIDATES:
        scores=np.array([results[d][candidate] for d in dates])
        diffs=scores-base
        mu=float(np.dot(diffs,w))
        std=float(np.sqrt(np.dot((diffs-mu)**2,w)))
        worst=float(np.max(diffs))
        rows.append({'candidate':candidate,'weighted_rmsle':float(np.dot(scores,w)),
                     'delta_to_v1_core':mu,'delta_std':std,
                     'robust_delta':mu+.4*std,
                     'max_fold_regression':worst,
                     'winning_folds':int(np.count_nonzero(diffs<-1e-5)),
                     **{f'fold_{d}':float(results[d][candidate]) for d in dates}})
    df=pd.DataFrame(rows).sort_values(['robust_delta','weighted_rmsle']).reset_index(drop=True)
    best=df.iloc[0]
    # V1 core is our historically successful baseline; require meaningful robustness to switch.
    if (best.candidate!='v1_core' and best.robust_delta < -0.00035 and
        best.winning_folds >= (len(folds)+1)//2 and best.max_fold_regression < .004):
        selected=str(best.candidate)
    else:
        selected='v1_core'
    return selected,df,results


def epochs_for_final(epochs,cfg):
    # Avoid overtraining: use median best epoch of temporal backtests.
    if not epochs:raise ValueError('Missing validation epochs')
    return min(cfg.max_epochs,max(1,int(round(float(np.median(epochs))))))

# %%
def run(cfg=None):
    cfg=(cfg or Config()).resolved()
    seed_everything(cfg.seed)
    torch.set_num_threads(max(1,cfg.num_threads))
    out=Path(cfg.output_dir)
    out.mkdir(parents=True,exist_ok=True)
    source=discover_input(cfg.data_dir)
    print('Data source:',source)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('PyTorch:',torch.__version__,'device:',device)
    if cfg.mode in ('FULL','MAX') and device.type!='cuda':
        warnings.warn('GPU is recommended for FULL and MAX. Enable Kaggle Accelerator > GPU.')
    panel=Panel(read_tables(source))
    validate_input(panel)
    members=members_for_mode(cfg.mode)
    print('Config:',cfg)
    print('Ensemble:',[m.tag for m in members])

    if cfg.mode=='SMOKE':
        origin=cfg.val_origins[-1]
        for member in members:
            net,logs,epoch,score=train_member(panel,cfg,member,device,origin,validation_origin=origin)
            pred,y,mask=predict_all(net,panel,panel.date_id(origin),device,cfg.batch_size,
                                    with_labels=True,use_amp=cfg.use_amp)
            assert np.isfinite(pred).all() and pred.shape==(panel.S,16)
            print('SMOKE:',member.tag, 'val=',val_rmsle_from_log(pred,y,mask))
            del net
        # Test output schema only. This is NOT a trained production forecast.
        net=make_net(members[0],panel,cfg).to(device)
        pred=predict_all(net,panel,panel.date_id(panel.train_last),device,cfg.batch_size,
                         with_labels=False,use_amp=cfg.use_amp)
        file=make_submission(pred,panel,out/'SMOKE_DO_NOT_SUBMIT.csv')
        print('SMOKE PASSED: inputs, neural backward pass, no leakage, full CSV format.')
        return {'mode':'SMOKE','passed':True,'do_not_submit':file}

    folds=[]
    epoch_history={m.tag:[] for m in members}
    training_logs=[]
    for idx,origin in enumerate(cfg.val_origins,1):
        print(f'\n===== FOLD {idx}/{len(cfg.val_origins)}: cutoff {origin} -> 16-day unseen period =====')
        member_preds={}
        truth=mask=None
        for member in members:
            path=(out/f'dl_v4_fold_{origin}_{member.tag}.pt') if cfg.save_fold_checkpoints else None
            net,log,epoch,score=train_member(panel,cfg,member,device,origin,
                                             validation_origin=origin,checkpoint_path=path)
            training_logs.append(log.assign(fold=origin))
            pred,yy,mm=predict_all(net,panel,panel.date_id(origin),device,cfg.batch_size,
                                   use_amp=cfg.use_amp)
            if truth is None:truth,mask=yy,mm
            else:
                assert np.array_equal(truth,yy) and np.array_equal(mask,mm)
            member_preds[member.tag]=pred
            epoch_history[member.tag].append(max(1,epoch))
            print('VALIDATION',member.tag,f'{val_rmsle_from_log(pred,yy,mm):.6f}', 'epoch',epoch)
            del net
            if device.type=='cuda':torch.cuda.empty_cache()
        folds.append({'origin':origin,'groups':group_predictions(member_preds,members),
                      'target':truth,'mask':mask})
    pd.concat(training_logs,ignore_index=True).to_csv(out/'dl_v4_fold_training_log.csv',index=False)
    selected,ranked,foldscores=rank_candidates(folds,panel)
    ranked.to_csv(out/'dl_v4_candidate_scores.csv',index=False)
    pd.DataFrame(foldscores).T.to_csv(out/'dl_v4_fold_scores.csv',index_label='origin')
    print('\n==== MULTI-FOLD RANKING ====')
    print(ranked[['candidate','weighted_rmsle','delta_to_v1_core','robust_delta',
                  'winning_folds','max_fold_regression']].to_string(index=False))
    print('SELECTED',selected,'vs v1_core; candidate definition:',CANDIDATES[selected])
    final_epochs={m.tag:epochs_for_final(epoch_history[m.tag],cfg) for m in members}
    print('FINAL epochs (median selected fold epoch):',final_epochs)
    manifest={'version':'DL-V4','model_family':'Pure PyTorch Residual MLP + Family Adaptive MoE',
              'mode':cfg.mode,'source':str(source),'folds':list(cfg.val_origins),
              'members':[asdict(m) for m in members], 'selected':selected,
              'candidate_definition':{name:{'weights':list(ws),'family_calibration':alpha}
                                     for name,(ws,alpha) in CANDIDATES.items()},
              'fold_scores':foldscores,'final_epochs':final_epochs,
              'reference_v3_v1_ensemble_public_rmsle':.38831,
              'reference_score_note':'Historical Public score supplied by user, NOT DL-V4 predicted performance',
              'public_score':'UNMEASURED','config':asdict(cfg)}
    if not cfg.train_final:
        (out/'dl_v4_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        return manifest

    print('\n===== REFIT through',panel.train_last.date(),'=====')
    final_member_pred={}
    refit_logs=[]
    for member in members:
        checkpoint=(out/f'dl_v4_final_{member.tag}.pt') if cfg.save_final_checkpoints else None
        net,log,_,_=train_member(panel,cfg,member,device,str(panel.train_last.date()),
                                 validation_origin=None,fixed_epochs=final_epochs[member.tag],
                                 checkpoint_path=checkpoint)
        refit_logs.append(log)
        final_member_pred[member.tag]=predict_all(net,panel,panel.date_id(panel.train_last),device,
                                                  cfg.batch_size,with_labels=False,use_amp=cfg.use_amp)
        del net
        if device.type=='cuda':torch.cuda.empty_cache()
    groups=group_predictions(final_member_pred,members)
    # Historical V3-like refit is retained as a separately exportable safeguard.
    # In V3, final models used median(best_epoch)+1 and a compressed cosine schedule.
    # V4's main models use consistent cosine schedules, but we also reproduce the
    # older policy so users can directly compare them on Kaggle without new fold fits.
    legacy=None
    if cfg.mode in ('FULL','MAX'):
        legacy_preds=[]
        for member in [m for m in members if m.tag in ('v1_2026','v1_2033')]:
            old_epochs=min(cfg.max_epochs,epochs_for_final(epoch_history[member.tag],cfg)+1)
            net,log,_,_=train_member(panel,cfg,member,device,str(panel.train_last.date()),
                                     validation_origin=None,fixed_epochs=old_epochs,
                                     legacy_schedule=True,checkpoint_path=None)
            refit_logs.append(log.assign(refit_policy='legacy'))
            legacy_preds.append(predict_all(net,panel,panel.date_id(panel.train_last),device,
                                            cfg.batch_size,with_labels=False,use_amp=cfg.use_amp))
            del net
            if device.type=='cuda':torch.cuda.empty_cache()
        legacy=average(legacy_preds)
    pd.concat(refit_logs,ignore_index=True).to_csv(out/'dl_v4_final_training_log.csv',index=False)
    # Every exported filename denotes exactly its model/weights. No historical predictions are embedded.
    exports={
        'submission_dl_v4_v1_core.csv':groups['v1_core'],
        'submission_dl_v4_v1_diverse.csv':groups['v1_diverse'],
        'submission_dl_v4_v4_expert.csv':groups['v4_expert'],
        'submission_dl_v4_v1_v4_blend_20.csv':combo(groups,CANDIDATES['v1_diverse_v4_20'][0]),
        'submission.csv':predict_candidate(groups,selected,folds,panel),
    }
    if legacy is not None:
        exports['submission_dl_v4_v1_legacy_refit.csv']=legacy
        exports['submission_dl_v4_legacy_diverse_50.csv']=.5*legacy+.5*groups['v1_diverse']
    if cfg.mode=='FAST':
        exports={k.replace('submission','FAST_DO_NOT_SUBMIT'):v for k,v in exports.items()}
    for name,pred in exports.items():
        make_submission(pred,panel,out/name)
    primary='FAST_DO_NOT_SUBMIT.csv' if cfg.mode=='FAST' else 'submission.csv'
    manifest['primary_submission']=str(out/primary)
    manifest['sha256']=hashlib.sha256((out/primary).read_bytes()).hexdigest()
    manifest['outputs']=list(exports)
    (out/'dl_v4_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print('DL-V4 COMPLETE. Submit the FULL/MAX output; public score not known yet.')
    return manifest

# %%
if __name__ == '__main__':
    RESULT=run(CFG)
    print('DL-V4 RESULT:',RESULT)

