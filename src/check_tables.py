"""Reconcile the four numerical article tables, numerical examples and selected supplement tests."""
from pathlib import Path
import csv
import re
from math import prod
from scipy.optimize import brentq

ROOT=Path(__file__).resolve().parents[1]
man=(ROOT/'manuscript/Paper-A-v39.tex').read_text()
supp=(ROOT/'supplement/Paper-A-v39-Supplement.tex').read_text()
def rows(name,ext=True):
    p=ROOT/'extension' if ext else ROOT
    with (p/'results'/(name+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))
def check(s,txt=man):
    if s not in txt: raise ValueError(s)
def table(key):
    return man.split(r'\label{tab:'+key+'}')[1].split(r'\end{table}')[0]
def pct(v,n=2):
    return f'{float(v)*100:.{n}f}'
def euro(v):
    return f'{float(v):,.2f}'
def line(k,fields):
    check(' & '.join(fields)+r'\\',table(k))
dense=rows('dense')
sl=[r for r in dense if float(r['b'])==1/6]
assert len(sl)==243 and sum(bool(r['original']) for r in sl)==212
sub={float(r['Y']):r for r in sl if float(r['q'])==0}
assert len(sub)==81 and all(bool(z['original'])==(k<.64) for k,z in sub.items())
for r in rows('baseline'):
    y=float(r['Y']);m=sub[y]
    line('costs',[pct(y,0)+r'\%',pct(m['original']) if m['original'] else '---',pct(m['delayed']),pct(m['ret'],3),pct(r['opt_over_b0'])])
    assert abs(float(m['opt'])-float(r['NLP']))<6e-12
    if y==.5:
        for k in ('ret','original'):check(pct(m[k])+r'\%',man.split(r'\end{abstract}')[0])
        check(pct(m['bound'])+r'\%')
        # The article expresses the 50% example in units per 100 of initial value.
        opt, shifted = float(m['opt']), float(m['shift'])
        basic = opt*float(m['original'])
        for value in (basic,shifted,opt,shifted-basic):
            check(f'{100*value:.2f}')
        check(f'{100*(opt-shifted):.3f}')
        check(f"{100*float(r['max_price_diff']):.2f}"+'$ percentage points per offer')
    if y==.75:assert int(r['prefix'])==10
def after(c):
    return [1/(1+max(0,c+i/12)) for i in range(1,48)]
c=brentq(lambda c:.95*prod(1-.05*x for x in after(c))-.50,-48,200)
t=brentq(lambda t:.95*prod(1-.05*t/(t+i) for i in range(1,48))-.50,.01,1000)
for z in [after(c)[0],after(c)[-1],t/(t+1),t/(t+47)]:check(pct(z)+r'\%')
for key,label in [('dense','Terminal'),('multi','Mixed deadlines'),('strict','Strict deadlines'),('heterogeneous','Heterogeneous')]:
    row=next(r for r in rows('summary') if r['group']==key)
    line('sweep',[label,row['feasible']+'/'+row['total']]+[pct(row[k]) for k in ['ret_min','ret_p05','ret_median']])
    assert float(row['max_discrepancy'])<(3e-11 if key=='heterogeneous' else 8e-14)
    if key=='strict':assert int(row['need_piece'])==219
for row in rows('offsets',False):
    c=float(row['c'])
    values=[{-.5:'$-.5$',0.:'$0$',.5:'$.5$'}[c]]+[f'{float(row[k]):,.0f}' for k in ('deposits24','paid24','deposits96')]
    check(' & '.join(values)+r'\\',supp)
replay={row['rule']:row for row in rows('replay',False)
        if row['profile']=='historical' and float(row['T'])==12 and float(row['phase'])==.5}
assert set(replay)=={'constant','hyperbolic','exponential'}
for method,row in replay.items():
    assert abs(float(row['total_btc'])-float(replay['hyperbolic']['total_btc']))<1e-6
    check(f"{float(row['paid24_btc']):,.0f}",supp)
    line('replay',[method.capitalize()]+[f"{float(row[k]):,.0f}" for k in ('deposit24_btc','paid24_btc')]+[pct(row['last_share'])+r'\%'])
def relative(k):
    return float(replay['hyperbolic'][k])/float(replay['exponential'][k])
check(f"{float(replay['hyperbolic']['total_btc']):,.0f} BTC",man)
check(f"{float(replay['exponential']['half_months']):.2f}",man)
check(f"{100*(relative('paid24_btc')-1):.1f}"+r'\% more by month 24')
check(f"{relative('last_share'):.2f} times as large")
phone={(float(r['s']),r['method'],float(r['actual_s'])):r for r in rows('phone')}
for s in [.8,.9,.95]:
    a=phone[s,'shifted',s]
    line('phone',[f'{s:.2f}'[1:],f"{float(a['single_X4']):.2f}",euro(a['cost']),euro(phone[s,'exact',s]['cost'])])
    for k,v in [('X4',350),('X8',570)]:
        assert abs(float(a[k])-v)<1e-7
        if s!=.9:check(f"{float(phone[.9,'shifted',s][k]):.2f}")
for r in rows('phone_shape'):
    if r['method']=='frozen_piece' and float(r['perturb'])>=0:
        check(f"{float(r['radius']):.5f}"[1:])
for r in rows('frozen'):
    if r['method']=='shifted' and float(r['Y'])==.5 and float(r['p'])!=.05:
        check(pct(r['actual'])+r'\%')
assert len(rows('funding_gap',False))==562
assert max(float(r['diff']) for r in rows('audit_solver',False))<1e-9
assert len(rows('cap'))==108
assert len(rows('stress'))==648
assert len(rows('heterogeneous'))==600
assert max(float(r['ode_error']) for r in rows('radius_witness',False))<1e-10
assert len(rows('gain',False))==7
assert len(rows('gain_checks',False))==60
assert len(man.split(r'\begin{abstract}')[1].split(r'\end{abstract}')[0].split())<=250
for phrase in [r'\label{sec:sharp}',r'\section{Experimental design and implementation checks}','Fixed-flow replay']:check(phrase,supp)
abstract=man.split(r'\begin{abstract}')[1].split(r'\end{abstract}')[0]
opening = {(x['opening'], x['method']): x for x in rows('phone_opening')}
assert len(opening) == 4
for method in ('exact','shifted'):
    assert abs(float(opening['fixed',method]['cost'])-float(phone[.9,method,.9]['cost'])) < 1e-8
    check('EUR~'+euro(opening['free',method]['cost']))
opt = float(opening['fixed','exact']['cost'])
check('EUR '+euro(float(opening['fixed','shifted']['cost'])-opt), abstract)
check('EUR~'+euro(opt-float(opening['free','exact']['cost'])))
check('EUR~'+euro(10*float(opening['free','exact']['r1'])))
assert float(replay['constant']['paid24_btc']) > float(replay['hyperbolic']['paid24_btc']) > float(replay['exponential']['paid24_btc'])
check('month 24',abstract)
o=rows('offsets',False)
check('historical Bitcoin flows',abstract)
bitcoin=man.split(r'\subsection{Legacy claims during Bitcoin migration}')[1].split(r'\section{Discussion')[0]
for k,metric in [('paid24','two-year miner payments'),('deposits96','eight-year deposits')]:
    values=[float(r[k]) for r in o]
    check(f'{metric} by ${max(values)/min(values):.2f}$',bitcoin)
for method in ['exact','shifted']:
    assert round(350-float(phone[.9,method,.8]['X4']))==19
check('about 19 phones')
for actual in [.8,.9,.95]:
    v=[float(phone[.9,method,actual][key]) for key in ('X4','X8') for method in ('shifted','exact')]
    assert max(abs(v[0]-v[1]),abs(v[2]-v[3]))<.002
    check(' & '.join([f'{actual:.2f}'[1:]]+[f'{x:.3f}' for x in v])+r'\\',supp)
check('S5.3',supp)
assert r'S5.3.2' not in supp
assert len(re.findall(r'\\section\{',supp))==5


assert re.findall(r'\\label\{tab:([^}]+)\}', man)==['decisions','costs','sweep','phone','legacy','replay']
check('Table~4 of the article',supp)
check(r'\emph{grace period}')
check(r'\emph{floor period}')
assert man.count('Python plot using AI-assisted code')==4

# Recalculate the added sensitivity tables from the archived schedules.
import sys
sys.path.insert(0,str(ROOT/'extension'))
from cents import audit
from math import isclose
rounded=rows('cent_offers')
assert len(rounded)==7
for row,computed in zip(rounded,audit(rows("phone")),strict=True):
    for key,value in computed.items():
        if isinstance(value,str):
            assert row[key]==value
        else:
            assert isclose(float(row[key]),value,rel_tol=1e-11,abs_tol=1e-10)
    b=f"{computed['radius']:.6f}"[1:]
    if row['posting']=='nearest':
        assert max(abs(computed['X4']-350),abs(computed['X8']-570))<.12
        cells=[f"{computed['s']:.2f}"[1:],row['source'].capitalize(),b,
               f"${computed['X4']-350:+.3f}$",f"${computed['X8']-570:+.3f}$"]
        check(' & '.join(cells)+r'\\',supp)
    else:
        for val in (b,f"{computed['X4']:.4f}",f"{computed['X8']:.4f}",euro(computed['cost']),
                    ','.join(row[f'cent{i}'] for i in range(1,9))):
            check(val,supp)
replays=rows('construction')
assert len(replays)==54
for row in replays:
    da,ds,gap=map(float,(row['shifted'],row['exact'],row['gap']))
    assert 0<da<=ds and isclose(ds-da,gap,rel_tol=1e-10,abs_tol=1e-55)
    assert abs(float(row["relative_error"]))<1e-17
    if (row['gamma'],row['lam'],row['rho'],row['d'])==('1','0.08','1','6'):
        check(f"{100*da/ds:.4f}"+r'\%',supp)
        for val in (ds,gap):
            check(f"{val*1e26:.3f}"+r'\times10^{-26}',supp)
print('Article tables, supplementary checks, cent sensitivity and absolute gaps passed.')

# Evaluate frozen offers under both laws independently of the fitting script.
from cents import evaluate
for (s,method,actual),row in phone.items():
    offers = tuple(float(row[f'r{i}']) for i in range(1,9))
    planned = evaluate(s,offers)
    replay = evaluate(actual,offers)
    assert isclose(float(row['planning_radius']),planned['radius'],abs_tol=1e-12)
    assert isclose(float(row['replay_radius']),replay['radius'],abs_tol=1e-12)
    for key in ['X4','X8','cost']:
        assert isclose(float(row[key]),replay[key],rel_tol=1e-12)
    if s == .9 and method != 'b0' and actual in (.8,.9):
        check(f"{replay['radius']:.5f}"[1:],supp)
        if method == 'shifted':
            check(f"{replay['radius']:.5f}"[1:])
audit_rows = rows('band_audit')
assert {a['case'] for a in audit_rows}=={'depletion','feedback','deadline','plateau'}
for a in audit_rows:
    assert max(abs(float(a[k])) for k in ('cost_error','action_error'))<1e-12
    u,h,w=[float(a[k]) for k in ('u','h','w')]
    assert .2*u>=float(a['early_min'])-1e-12
    assert abs(1-(1-.2*u)*(1-.2*h)*(1-.2*w)-float(a['Y']))<1e-12
    assert abs(.2*(u*u+(1-.2*u)*(h*h+(1-.2*h)*w*w))-float(a['Q']))<1e-12
camp = {a['method']:a for a in rows('campaign')}
for key in ('exact','shifted','b0'):
    assert isclose(float(camp[key]['cost']),float(phone[.9,key,.9]['cost']),abs_tol=1e-9)
    if key!='b0':
        for col in ['early','joint']:
            check(pct(camp[key][col])+r'\%')
            check(f"{float(camp[key][col]):.5f}"[1:],supp)
zero,exact,shifted = [float(camp[k]['cost']) for k in ('b0','exact','shifted')]
for cost in [zero,exact-zero,shifted-exact]:
    check('EUR~'+euro(cost))
a=camp['shifted']
for d in range(1,4):
    check(f"{float(a['E'+str(d)]):.5f}"[1:],supp)
assert abs(1/(1+max(float(a['E'+str(d)]) for d in (1,2,3)))-float(a['bound']))<1e-12
assert abs((5700-shifted)/(5700-exact)-float(a['retention']))<1e-12
assert .9999<float(a['retention'])<=1
check(pct(a['bound'])+r'\%')
for k in ['bound','retention']:
    check(f"{float(a[k]):.5f}"[1:],supp)
print("Variable limits, frozen thresholds, reserve guarantee and campaign diagnostics passed.")

# Match both policies at the same maximum uptake, independently of the CSV generator.
from math import fsum, log2
stress = {(row["method"],row["scenario"]):row for row in rows("response_stress")}
assert len(stress)==6
for method in ("shifted","exact"):
    base = phone[.9,method,.9]
    r = [float(base[f"r{i}"]) for i in range(1,9)]
    for case,s5,s10 in (("planned",.57,.9),("fixed_eur5",.57,.8),("uniform",.57*8/9,.8)):
        report = stress[method,case]
        g = log2(s10/s5)
        count = [125*s5*(2*x)**g for x in r]
        P = [(1+1/g)*x for x in r]
        L = [x**(1+g)/g for x in r]
        radius = min((P[i-1]-P[i])/L[i] for i in range(2,8))
        expected = dict(p5=s5,p10=s10,gamma=g,X4=fsum(count[:4]),late=fsum(count[4:]),
                        X8=fsum(count),radius=radius)
        for k,value in expected.items():
            assert isclose(float(report[k]),value,abs_tol=1e-11,rel_tol=1e-13), (k,case)
        if case == 'uniform':
            assert abs(radius-float(base['planning_radius']))<1e-12
            for k,target in [('X4',350),('X8',570)]:
                assert abs(expected[k]-target*8/9)<1e-10
                check(f'{expected[k]:.2f}')
            assert round(350-expected['X4'])==39
            check(f'{s5:.5f}'[1:],supp)
        else:
            reference=phone[.9,method,s10]
            for k in ('X4','X8'):
                assert abs(float(reference[k])-expected[k])<1e-10
            assert abs(float(reference['replay_radius'])-radius)<1e-12
            if case=='fixed_eur5':
                assert all(x>0.5 for x in r[:4]) and all(x<0.5 for x in r[4:])
                assert abs(350-expected['X4']-(expected['late']-220)-(570-expected['X8']))<1e-10
                check(f"{expected['late']:.2f}")
assert float(phone[.9,'b0',.9]['planning_radius'])==0
assert float(a['E3'])==max(float(a[f'E{j}']) for j in (1,2,3))
check(f"{float(a['E3']):.5f}"[1:])
check(r'uptake at EUR~5 stays at 57\%',man)
print("Six scale and shape replays, threshold calculations and paper values passed.")

