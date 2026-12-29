"""Preregistered paired benchmark. The power target is for testing a positive mean difference,
not the probability of satisfying all three acceptance tests at their boundary."""
from __future__ import annotations
from functools import lru_cache
import math
from statistics import fmean, stdev
from .scenarios import CONFIG, require

SCORE=CONFIG['score']

@lru_cache(maxsize=512)
def t_cutoff(n, family):
    from scipy.stats import t
    require(n>=2 and family>=1, 'bad degrees of freedom or family size')
    return float(t.isf(SCORE['family_error']/family,n-1))

def test_power(pairs, relative_sd, family):
    from scipy.stats import nct
    require(math.isfinite(relative_sd) and relative_sd>=0,'invalid paired deviation')
    if relative_sd==0:return 1.
    noncentrality=math.sqrt(pairs)*SCORE['min_gain']/relative_sd
    return float(nct.sf(t_cutoff(pairs,family),pairs-1,noncentrality))

def plan(relative_sd, family):
    """Smallest whole number per batch reaching the target using noncentral t power."""
    batches=SCORE['batches']
    lo,hi=SCORE['min_pairs_per_batch']-1,SCORE['min_pairs_per_batch']
    def enough(n): return test_power(n*batches,relative_sd,family)>=SCORE['power']
    while not enough(hi):
        lo,hi=hi,hi*2
        require(hi<=5_000_000,'infeasible deviation estimate')
    while hi-lo>1:
        mid=(hi+lo)//2
        if enough(mid):hi=mid
        else:lo=mid
    return hi

def paired_summary(batches, family, formal=False):
    """Input is a sequence of batches of triples (seed, raw baseline DPS, raw actor DPS)."""
    n=len(batches)
    require(n>=1 and family>=1,'empty family or batches')
    if formal:
        require(n==SCORE['batches'] and len(batches[0])>=SCORE['min_pairs_per_batch'],'blind batch count or size')
    require(len({len(b) for b in batches})==1 and len(batches[0])>0,'unequal or empty batches')
    flat=[r for b in batches for r in b]
    require(len(flat)>=2 and len({s for s,_,_ in flat})==len(flat),'insufficient pairs or repeated seed')
    require(all(math.isfinite(a) and math.isfinite(b) and a>0 and b>=0 for _,a,b in flat),'invalid DPS')
    diffs=[b-a for _,a,b in flat]
    base=fmean(a for _,a,_ in flat)
    predicted=fmean(b for _,_,b in flat)
    diff=fmean(diffs)
    sd=stdev(diffs)
    crit=t_cutoff(len(flat),family)
    low=diff-crit*sd/math.sqrt(len(flat))
    batches_gain=[fmean(b for _,_,b in batch)/fmean(a for _,a,_ in batch)-1 for batch in batches]
    gain=predicted/base-1
    checks={'effect':predicted>=base*(1+SCORE['min_gain']),'batches_positive':min(batches_gain)>0,
            'lower_positive':low>0}
    return dict(pairs=len(flat),baseline=base,actor=predicted,mean_diff=diff,paired_sd=sd,relative_sd=sd/base,
                gain=gain,batch_gains=batches_gain,critical=crit,lower_dps=low,lower_over_base=low/base,
                tests=checks,formal=formal,passed=bool(all(checks.values())) if formal else None)
