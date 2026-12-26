"""Compare breakout long/short, long/cash and trend vote by period: python -m research.main_py_study sample_data"""
import sys, numpy as np, pandas as pd, config
DATA=sys.argv[1] if len(sys.argv)>1 else "sample_data"
ALL=['SPY','QQQ','EFA','TLT','GLD','IEF','EEM','VNQ','DBC']
def load(t):
    if DATA=='--yahoo':
        from data.fetch import download_prices
        frame=download_prices(t,'2004-01-01')
        if frame.empty: raise SystemExit(f"no data for {t}; refusing to report a partial universe")
        return frame
    return pd.read_csv(f'{DATA}/{t}.csv',parse_dates=['date'],index_col='date').loc['2004-01-01':]
TICKERS=ALL if DATA=='--yahoo' else [t for t in ALL if __import__('os').path.exists(f'{DATA}/{t}.csv')]
from backtesting.pipeline import run_pipeline
from strategies import trend_breakout, trend_filter
V={'breakout_ls':(trend_breakout,True),'breakout_long':(trend_breakout,False),'trend_vote':(trend_filter,False)}
P={'dev':('2012-01-01','2016-12-31'),'val':('2017-01-01','2018-12-31'),'holdout':('2019-01-01',None),'all':('2012-01-01',None)}
def stats(eq, pos=None):
    r=eq.pct_change().dropna(); y=len(r)/252
    return dict(ret=eq.iloc[-1]/eq.iloc[0]-1, cagr=(eq.iloc[-1]/eq.iloc[0])**(1/y)-1, vol=r.std()*252**.5,
                sharpe=r.mean()/r.std()*252**.5 if r.std() else 0, mdd=(eq/eq.cummax()-1).min())
rows=[]
for t in TICKERS:
    px=load(t)
    for p,(a,b) in P.items():
        for n,(s,short) in V.items():
            params={'trend_breakout':{'entry_window':20,'exit_window':10},'trend_filter':{'lookbacks':(50,100,200)}}
            def run(fee,borrow):
                return run_pipeline(px.loc[:b] if b else px,a,100000,fee,borrow,allow_short=short,strategy_params=params,
                    fill='next_open',strategies=[s],gated=False,asset=t)
            o=run(.001,.02); res=o['result']; m=o['summary']
            x=stats(res['equity']); e=float(m['average_exposure'])
            bh=res['buy_hold']; br=bh.pct_change().fillna(0)
            same=stats(100000*(1+e*br).cumprod())
            rows.append(dict(t=t,period=p,v=n,end=res['equity'].iloc[-1],bh_end=bh.iloc[-1],**x,
                sortino=m['sortino_ratio'],calmar=m['calmar_ratio'],exposure=e,turnover=m['turnover'],
                trades=m['completed_trade_count'],win_rate=m['win_rate'],costs=m['transaction_costs'],borrow=m['borrow_costs'],gross=m['gross_total_return'],
                bh_ret=stats(bh)['ret'],bh_sharpe=stats(bh)['sharpe'],bh_mdd=stats(bh)['mdd'],same_ret=same['ret'],same_sharpe=same['sharpe']))
d=pd.DataFrame(rows); d.to_csv('reports/main_py/study.csv',index=False)
pd.set_option('display.width',250)
print(d[['t','period','v','end','bh_end','sharpe','mdd','exposure','turnover','gross','same_ret']].round(3).to_string(index=False))
print(d.groupby(['period','v'],sort=False)[['ret','sharpe','mdd','bh_ret','bh_sharpe','same_ret','same_sharpe']].mean().round(3).to_string())
