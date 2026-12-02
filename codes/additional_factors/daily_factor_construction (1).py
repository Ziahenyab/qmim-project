from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def construct(stock_path, size_path, value_path, momentum_path, output_dir='data/factors/processed'):
    keys = ['date', 'ticker']
    files = dict(zip(['SIZE','VALUE','MOM','REV5','REV21','UMR','VR'], ['size','value','momentum','reversal_5','reversal_21','unified_momentum_reversal','volatility_ratio']))
    def prepare(df):
        df = df.assign(date=pd.to_datetime(df.date), ticker=df.ticker.astype('string'))
        assert not df[keys].isna().any().any() and not df.duplicated(keys).any()
        return df.sort_values(['ticker','date']).reset_index(drop=True)
    d = prepare(pd.read_parquet(stock_path, columns=keys+['adj_close','high','low']))
    p,h,l = (v.where(np.isfinite(v) & (v>0)) for v in (pd.to_numeric(d[c], errors='coerce') for c in ['adj_close','high','low']))
    t = d.ticker
    s = pd.Series(pd.factorize(d.date, sort=True)[0], index=d.index)
    def lag(x,n): return x.groupby(t, sort=False).shift(n)
    def roll(x,n,op,shift=0): return x.groupby(t, sort=False).transform(lambda v: getattr(v.shift(shift).rolling(n),op)())
    def ret(n):
        r = p/lag(p,n)-1
        return r.where((s-lag(s,n)==n) & np.isfinite(r))
    for n in (5,21): d[f'REV{n}'] = -ret(n)
    r = ret(1)
    u = r.where(r>-1)
    m = u.groupby(d.date)
    q = np.log(h/l).where(h>=l).replace([np.inf,-np.inf],np.nan)
    b = roll(q,10,'mean',1).where(s-lag(s,10)==10)
    w = ((b-q)/(b+q)).mask((b+q)==0,0)
    assert w.dropna().between(-1-1e-10,1+1e-10).all()
    z = (w*(u-m.transform('mean').where(m.transform('count')>=100))).replace([np.inf,-np.inf],np.nan)
    d['UMR'] = roll(z,20,'sum').where(s-lag(s,19)==19).replace([np.inf,-np.inf],np.nan)
    v20,v120 = (roll(r,n,'std')*np.sqrt(252) for n in (20,120))
    d['VR'] = (v20/v120).where(np.isfinite(v20) & np.isfinite(v120) & (v20>=0) & (v120>0)).replace([np.inf,-np.inf],np.nan)
    f = d[keys+['REV5','REV21','UMR','VR']].copy()
    for c,path in zip(['SIZE','VALUE','MOM'],[size_path,value_path,momentum_path]): f = f.merge(prepare(pd.read_parquet(path,columns=keys+['value'])).rename(columns={'value':c}),on=keys,how='left',validate='one_to_one')
    f = f[keys+list(files)]
    f[list(files)] = f[list(files)].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).astype('float64')
    valid = [(f.SIZE>0),(f.VALUE>0),(f.MOM>-1)&(f.MOM<=100),(f.REV5>=-5)&(f.REV5<1),(f.REV21>=-10)&(f.REV21<1),f.UMR.notna(),f.VR.between(0,np.sqrt(119/19)+1e-6)]
    out = Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    summary = []
    for (c,name),mask in zip(files.items(),valid):
        x = f[c].where(mask); g = x.groupby(f.date)
        f[c] = x.clip(g.transform('quantile',q=.01),g.transform('quantile',q=.99)).where(g.transform('count')>=100,x)
        path = out/f'daily_{name}.parquet'
        f[keys+[c]].rename(columns={c:'value'}).to_parquet(path,index=False,compression='zstd')
        x = f[c]; summary.append([c,len(x),x.count(),x.isna().sum(),x.notna().mean()*100,x.mean(),x.std(),x.min(),x.median(),x.max(),path.stat().st_size/1e6])
    pd.DataFrame(summary,columns=['Factor','Total Rows','Valid Values','Missing Values','Coverage (%)','Mean','Std','Min','Median','Max','File Size (MB)']).set_index('Factor').to_csv(out/'factor_export_summary.csv')
    return f

def plot_distributions(f):
    cols = ['SIZE','VALUE','MOM','REV5','REV21','UMR','VR']
    fig,axes = plt.subplots(len(cols),2,figsize=(18,25))
    for c,row in zip(cols,axes):
        x = f[c].dropna(); x = np.log10(x) if c=='SIZE' else x
        if x.empty: continue
        for ax,v,title,color in zip(row,[x,x[x.between(x.quantile(.01),x.quantile(.99))]],['Full Distribution','Central 98%'],['steelblue','seagreen']):
            ax.hist(v,bins=100,density=True,color=color,alpha=.8); ax.axvline(x.median(),color='red',linestyle='--',label=f'Median: {x.median():.4f}')
            if c not in ('SIZE','VALUE'): ax.axvline(1 if c=='VR' else 0,color='black',linestyle=':',alpha=.7)
            ax.set(title=f'{c} — {title}',xlabel='Log10 Market Capitalization' if c=='SIZE' else 'Factor Value',ylabel='Density'); ax.legend(); ax.grid(alpha=.2)
    fig.suptitle('Processed Daily Factor Distributions'); fig.tight_layout(); plt.show()

if __name__ == '__main__':
    base = Path(__file__).resolve().parent
    final_factors = construct(base/"stock_daily.parquet", base/"daily_size_signal.parquet", base/"daily_value_signal.parquet", base/"daily_momentum_signal.parquet", base/"data/factors/processed")
    plot_distributions(final_factors)
