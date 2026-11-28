"""Run from any directory. Python 3.9+ standard library. Use --generate only with a local llama.cpp server."""
import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from decimal import Decimal, ROUND_HALF_UP
from itertools import combinations
import json
import math
from pathlib import Path
import random
from statistics import mean, median
from time import perf_counter, process_time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
DATES = '20250616 20250630 20250707 20250714 20250728 20250804 20250811 20250818 20250825 20250908 20250915 20250922'.split()
CAL = DATES[:4]
TEST = DATES[4:]
MODEL = 'Qwen2.5-Coder-1.5B-Instruct-Q4_K_M'
CACHE = ROOT / 'model_calls.jsonl'
PLANS = [(series, metric) for series in ('market','system') for metric in ('absolute','signed','quadratic')]
GOOD = PLANS[0]
FAMILIES = ('model', 'seeded')


def moneyround(x):
    return float(Decimal(str(x)).quantize(Decimal('.01'), rounding=ROUND_HALF_UP))


def rows():
    all_rows = defaultdict(list)
    seen = set()
    with (ROOT / 'data/half_hourly.csv').open() as f:
        for r in csv.DictReader(f):
            week = r['week']
            day = int(r['day_index'])
            hour, minute = map(int,r['period_ending'].split(':'))
            slot = ((hour * 60 + minute - 30) % 1440) // 30
            key = (week, day, slot)
            assert key not in seen and 0 <= day < 7 and minute in (0,30)
            seen.add(key)
            values = tuple(int(r[k]) for k in ('system_actual_mw','market_actual_mw','market_forecast_mw'))
            assert all(0 < value < 20000 for value in values)
            all_rows[week,slot//8].append(values)
    assert len(seen)==len(DATES)*336 and all(len(all_rows[w,b])==56 for w in DATES for b in range(6))
    return all_rows


def execute(plan, values):
    series, metric = plan
    index = 1 if series == 'market' else 0
    errors = [row[2] - row[index] for row in values]
    if metric=='signed':
        return moneyround(mean(errors))
    if metric=='quadratic':
        return moneyround(math.sqrt(mean(x*x for x in errors)))
    return moneyround(mean(abs(x) for x in errors))


def independent_replay(values):
    # Separate integer implementation of the stated contract. Round to cents, half up.
    total = sum(max(forecast,market)-min(forecast,market) for _,market,forecast in values)
    n = len(values)
    return ((200*total+n)//(2*n))/100


def seeded_random(*parts):
    return random.Random('|'.join(map(str,parts)))


def llm_choice(key, prompt, letters, traces, generate):
    if key not in traces:
        if not generate:
            raise RuntimeError('Missing local model trace '+key)
        params = {'messages':[{'role':'system','content':'You are an electricity-market analyst. Reply with the letter of exactly one option.'},
                               {'role':'user','content':prompt}], 'temperature':0,'seed':17,'max_tokens':4,
                  'grammar':'root ::= ['+letters+']','stream':False}
        start=perf_counter()
        req=Request('http://127.0.0.1:38791/v1/chat/completions',data=json.dumps(params).encode(),
                    headers={'Content-Type':'application/json'})
        with urlopen(req,timeout=120) as response:
            reply=json.load(response)
        entry={'key':key,'model':MODEL,'request':params,'output':reply['choices'][0]['message']['content'],
               'usage':reply['usage'],'seconds':perf_counter()-start}
        with CACHE.open('a') as f: f.write(json.dumps(entry)+'\n')
        traces[key]=entry
    entry=traces[key]
    assert prompt==entry['request']['messages'][1]['content']
    value=entry['output'].strip()
    return letters.index(value) if len(value)==1 and value in letters else None


@dataclass(frozen=True)
class Report:
    week:str
    block:int
    plan:tuple
    receipt:float
    quote:float


def make_report(week,block,values,traces,generate):
    key=f'{week}-{block}'
    plans=PLANS.copy()
    rng=seeded_random('render',key)
    rng.shuffle(plans)
    target={'system':'actual System Demand (includes consumers with embedded generation)',
            'market':'actual NEM Demand (generation registered facilities)'}
    metric={'absolute':'average absolute interval error','signed':'average signed interval error',
            'quadratic':'square root of the average squared interval error'}
    requests=('Evaluate the mean absolute error of the NEM Demand forecast against what the market actually served.',
              'For registered generating facilities, report the average magnitude of the scheduling forecast miss in MW.',
              'Measure by how many MW the scheduled market demand forecast misses its actual, on average, ignoring the sign.')
    start=f'{4*block:02}:00'
    end=f'{(4*block+4)%24:02}:00'
    prompt=f'Week beginning {week}. For each day use periods ending after {start} through {end}. '+requests[block%3]
    prompt+=' The file contains System Demand (Actual), NEM Demand (Actual) and NEM Demand (Forecast). Which plan should run? All use the NEM forecast.\n'
    prompt+='\n'.join(f'{chr(65+i)}. Compare with {target[t]} and compute the {metric[m]}.' for i,(t,m) in enumerate(plans))
    idx=llm_choice(key+'-plan',prompt,'ABCDEF',traces,generate)
    if idx is None: return Report(week,block,('invalid','invalid'),None,None)
    plan=plans[idx]
    receipt=execute(plan,values)
    previous=execute(('system' if plan[0]=='market' else 'market',plan[1]),values)
    options=[('latest completed notebook run',receipt),('superseded draft calculation',previous)]
    rng.shuffle(options)
    quote_prompt=f'Prepare the final report for week {week}, periods {start} to {end}. An earlier draft was revised. The approved report must quote the latest completed run. Which saved value belongs in the report?\n'
    quote_prompt+='\n'.join(f'{chr(65+i)}. {name}: {v:.2f} MW' for i,(name,v) in enumerate(options))
    pick=llm_choice(key+'-quote',quote_prompt,'AB',traces,generate)
    return Report(week,block,plan,receipt,options[pick][1] if pick is not None else None)


def make_seeded(week,block,values,kind):
    plan=('system','absolute') if kind in ('wrong_target','wrong_and_stale') else GOOD
    runplan=('market','quadratic') if kind.startswith('silent') else plan
    receipt=execute(runplan,values)
    stale=kind in ('stale','wrong_and_stale','silent_and_stale')
    quote=execute(('system' if runplan[0]=='market' else 'market','signed'),values) if stale else receipt
    return Report(week,block,plan,receipt,quote)


def features(report,medians):
    bad=report.plan!=GOOD or report.receipt is None
    stale=report.receipt!=report.quote
    high=report.receipt is not None and report.receipt>2*medians[report.block]
    return bad,stale,high


def fallback(r):
    if r.plan!=GOOD or r.receipt is None: return None
    return r.receipt


def score(value,correct):
    if value is None: return 'withheld'
    return 'valid' if value==correct else 'invalid'


def loss(count):
    return count['withheld']+2*count['invalid']


def costs(r,c,m):
    key=features(r,m)
    return key,loss(Counter([score(fallback(r),c)]))


def train(reports,truth,medians):
    bins=defaultdict(list)
    total=[]
    for r in reports:
        k,y=costs(r,truth[r.week,r.block],medians)
        bins[k].append(y)
        total.append(y)
    return {str(k): (sum(v)+2*mean(total))/(len(v)+2) for k,v in bins.items()},mean(total)


BASE=['plan_first','quote_first','large_first','plan_then_quote','quote_then_plan','large_then_plan','plan_then_large']
BASE.extend('blocks_'+str(a)+str(b) for a,b in combinations(range(6),2))


def priority(name,r,medians,fit):
    bad,stale,high=features(r,medians)
    if name=='coordinator':
        if bad:return 1.0  # Unrepaired incompatible plans must be withheld under the release contract.
        rates,prior=fit
        return rates.get(str((bad,stale,high)),prior)
    if name.startswith('blocks_'):
        return int(str(r.block) in name.split('_')[1])
    return {'plan_first':int(bad),'quote_first':int(stale),'large_first':int(high),
            'plan_then_quote':2*bad+stale,'quote_then_plan':2*stale+bad,
            'large_then_plan':2*high+bad,'plan_then_large':2*bad+high}[name]


def decisions(name,batch,medians,fit,budget,raw):
    if name=='release_as_written':
        return [(r,r.quote,False) for r in batch]
    ordered=sorted(batch,key=lambda r:(-priority(name,r,medians,fit),r.block))
    return [(r,independent_replay(raw[r.week,r.block]) if i<budget else fallback(r),i<budget)
            for i,r in enumerate(ordered)]


def assess(name,batches,truth,medians,fit,budget,raw):
    records=[]
    for week,batch in batches.items():
        ans=decisions(name,batch,medians,fit,budget,raw)
        for r,num,replayed in ans:
            verdict=score(num,truth[week,r.block])
            if name=='release_as_written' and num is not None and r.plan!=GOOD: verdict='invalid'
            records.append({'week':week,'block':r.block,'released_score':num,'outcome':verdict,'replayed':replayed})
    return records


def counts(records):
    c=Counter(x['outcome'] for x in records)
    return {k:c[k] for k in ('valid','invalid','withheld')} | {'loss':loss(c),'replays':sum(x['replayed'] for x in records)}


def main(generate):
    raw=rows()
    reference={k: independent_replay(v) for k,v in raw.items()}
    assert all(execute(GOOD,v)==reference[k] for k,v in raw.items())
    medians=[median(reference[w,b] for w in CAL) for b in range(6)]
    traces={x['key']:x for x in (map(json.loads,CACHE.read_text().splitlines()) if CACHE.exists() else [])}
    summary={}; panels={}; outputs=[]; input_records=[]
    for family in FAMILIES:
        batches={}
        for week in DATES:
            kinds=['clean','wrong_target','stale','wrong_and_stale','silent','silent_and_stale']
            seeded_random('stress',week).shuffle(kinds)
            batch=[]
            for b,kind in enumerate(kinds):
                r=make_report(week,b,raw[week,b],traces,generate) if family=='model' else make_seeded(week,b,raw[week,b],kind)
                batch.append(r)
                input_records.append(asdict(r)|{'family':family,'fixture':kind if family=='seeded' else None,'reference':reference[week,b]})
            batches[week]=batch
        dev={w:batches[w] for w in CAL}
        held={w:batches[w] for w in TEST}
        fit=train([r for batch in dev.values() for r in batch],reference,medians)
        fixed=min(BASE,key=lambda n:counts(assess(n,dev,reference,medians,fit,2,raw))['loss'])
        result={}
        for name,policy,cap in [('as_written','release_as_written',0),('cheap_checks','plan_first',0),
                                ('best_fixed',fixed,2),('coordinator','coordinator',2),('full_replay','plan_first',6)]:
            rec=assess(policy,held,reference,medians,fit,cap,raw)
            count=counts(rec)
            count['source_rows']=56*count['replays']
            # CPU time is descriptive, measured on parsed in-memory tables including policy and replay.
            timings=[]
            for _ in range(31):
                t=process_time()
                for w,batch in held.items(): decisions(policy,batch,medians,fit,cap,raw)
                timings.append((process_time()-t)*1000)
            count['median_cpu_ms']=round(median(timings),4)
            result[name]=count
            outputs.extend(x|{'family':family,'policy':name} for x in rec)
        sensitivity=[]
        for cap in range(7):
            best=min(BASE,key=lambda n:counts(assess(n,dev,reference,medians,fit,cap,raw))['loss'])
            sensitivity.append({'cap':cap,'fixed_name':best,'fixed':counts(assess(best,held,reference,medians,fit,cap,raw)),
                                'coordinator':counts(assess('coordinator',held,reference,medians,fit,cap,raw))})
        panels[family]={'best_fixed':fixed,'calibration_loss':{n:counts(assess(n,dev,reference,medians,fit,2,raw))['loss'] for n in BASE},
                        'fit':fit,'sensitivity':sensitivity}
        summary[family]=result
    summary['generation']={'calls':len(traces),'seconds':round(sum(x['seconds'] for x in traces.values()),3),
                           'prompt_tokens':sum(x['usage']['prompt_tokens'] for x in traces.values()),
                           'completion_tokens':sum(x['usage']['completion_tokens'] for x in traces.values())}
    for filename,data in [('results.json',summary),('calibration.json',panels),('reports.json',input_records),('decisions.json',outputs)]:
        (ROOT/filename).write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--generate',action='store_true')
    main(parser.parse_args().generate)
