"""Reconcile article tables and key reported counts with the exported CSVs."""
import csv
from collections import Counter
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / "results" / (name + ".csv")).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def check(phrase, source):
    if phrase not in source:
        raise ValueError("Missing or changed result: " + phrase)


def main():
    evaluation = (ROOT / "manuscript/evaluation.tex").read_text(encoding="utf-8")
    application = (ROOT / "supplement/replay.tex").read_text(encoding="utf-8")
    frontier = {(r["calendar"], r["fixed_first"], float(r["b"])): float(r["D"])
                for r in rows("robust_pool_frontier")}
    columns = [("H_terminal", "1"), ("H_quarterly", "1"),
               ("external_terminal", "0"), ("external_annual", "0")]
    levels = [(0, "0"), (.08, ".08"), (.12, ".12"), (1/6, "$1/6$"),
              (59/348, "$59/348$"), (.20, ".20")]
    matched = {float(z['b']):z for z in rows('robust_pool_frontier')
               if z['calendar']=='H_terminal' and z['fixed_first']=='1'}
    for b, label in levels:
        values = [f"{100 * frontier[c, f, b]:.4f}" for c, f in columns]
        ratio=100*float(matched[b]['H_D'])/float(matched[b]['D'])
        values.insert(2,f"{ratio:.2f}" if int(matched[b]['H_feasible']) else "n/a")
        check("&".join([label] + values) + r"\\", re.sub(r"\s+", "", evaluation))

    replay = {(int(r["T"]), r["rule"]): r for r in rows("replay")
              if r["profile"] == "historical" and float(r["phase"]) == .5}
    remaining = re.sub(r"\s+", "", application)
    for horizon in (12, 48):
        for rule in ("constant", "hyperbolic", "exponential"):
            row = replay[horizon, rule]
            phrase = (f"{rule.capitalize()}&{float(row['deposit24_btc']):,.0f}"
                      f"&{float(row['paid24_btc']):,.0f}&{float(row['mean_date']):.2f}" + r"\\")
            check(phrase, remaining)
            remaining = remaining.split(phrase, 1)[1]

    experiments=(ROOT / "supplement/experiments.tex").read_text()
    grid = rows("feedback_grid")
    scores = Counter(r["winner"] for r in grid)
    close = sum(float(r["gap"]) <= .01 for r in grid if r["winner"] != "infeasible")
    check(f"{len(grid):,} cases, {scores['infeasible']} are infeasible", experiments)
    check(f"other {len(grid)-scores['infeasible']} cases", experiments)
    check(f"most in {scores['C']}, the hyperbola in {scores['H']} and the exponential in {scores['E']}", experiments)
    check(f"In {close} cases the two highest deposits", experiments)
    ref = next(float(r["H_D"]) for r in rows("robust_pool_frontier") if r["calendar"] == "H_terminal")
    gap = [100 * (frontier["H_terminal", "1", b] - ref) for b in (0, 1/6)]
    article = (ROOT / "manuscript/article.tex").read_text(encoding="utf-8")
    abstract = article.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0]
    assert len(abstract.split()) <= 200
    retention=100*ref/frontier["H_terminal", "1", 1/6]
    targets = (ROOT / "manuscript/targets.tex").read_text()
    for piece in (abstract, evaluation, targets):
        check(rf"{retention:.2f}\%", piece)
    check(rf"{100*ref/frontier['H_terminal','1',0]:.2f}\%", evaluation)
    volume = 100 * float(matched[1/6]['X48'])
    check(rf"{volume:.4f}\%", evaluation)
    extra = rows('robust_pool_target_sensitivity')
    assert len(extra) == 9
    cases_by_target = {(float(r['q']), float(r['Y'])): r for r in extra}
    for q, label in [(0., '0'), (.10, '.10'), (.15, '.15')]:
        group = [cases_by_target[q, y] for y in (.25, .5, .75)]
        cells = [label, f"{100*float(group[0]['Y_max']):.2f}"]
        for row in group:
            assert float(row['p']) == .05 and float(row['b']) == 1/6
            assert float(row['diff']) < 1e-9 and float(row['violation']) < 1e-9
            assert int(row['success']) >= 1
            ok = float(row['radius']) >= 1/6
            assert ok == (float(row['Y']) <= float(row['Y_max'])) == bool(int(row['feasible']))
            if ok:
                ratio = float(row['D_H']) / float(row['D_star'])
                assert abs(ratio - float(row['retention'])) < 1e-12
                cells.append(f"{100*ratio:.2f}")
            else:
                assert not row['retention']
                cells.append('n/a')
        check('&'.join(cells) + r"\\", re.sub(r"\s+", "", targets))
    half = cases_by_target[0., .5]
    high_target = cases_by_target[0., .75]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    check(f"{retention:.2f}% of optimal deposits at {volume:.2f}% settlement", readme)
    check(f"settle half the pool, it retains {100*float(half['retention']):.2f}%", readme)
    for value in (half['T_max'], half['T'], high_target['T']):
        check(f"{float(value):.3f}", targets)
    for key in ('r1_H', 'r1_star'):
        check(rf"{100*float(half[key]):.2f}\%", targets)
    assert int(high_target['full_periods']) == 10
    check('first ten periods', targets)
    ceiling = {int(r['k']): float(r['Y_sup']) for r in rows('robust_pool_prefix_ceilings')}
    assert set(ceiling) == set(range(1, 48))
    assert all(ceiling[k] < ceiling[k+1] for k in range(1, 47))
    assert ceiling[9] < .75 < ceiling[10]
    check(rf"{100*ceiling[9]:.2f}\%", targets)
    for k in (9, 10):
        check(rf"{100*ceiling[k]:.4f}\%", (ROOT/'supplement/audit.tex').read_text())
    check(r'50\%', targets)
    check(r'75\%', targets)
    audit_text = (ROOT / "supplement/audit.tex").read_text()
    check(f"Of {sum(int(r['attempts']) for r in extra)} additional prefix solves, "
          f"{sum(int(r['success']) for r in extra)} met both criteria", audit_text)
    assert all(r == high_target or r['success'] == r['attempts'] for r in extra)
    check(rf"{100*ref:.4f}\%", evaluation)
    check(rf"{100*frontier['H_terminal','1',1/6]:.4f}\%", evaluation)
    monthly_bound = (1 + 47/12) * 46/12**2
    check(f"{monthly_bound:.3f}", (ROOT/'manuscript/gap.tex').read_text())
    check(rf"{100*ref/frontier['H_quarterly','1',1/6]:.2f}\%",evaluation)
    trace=rows("pooling_example")
    assert len(trace)==4
    for line in trace:
        assert abs(float(line["D"])-frontier["external_annual","0",1/6])<1.e-12
    pooling=(ROOT/'manuscript/pooling.tex').read_text()
    for level in (trace[0]['individual'],trace[1]['individual'],trace[0]['pooled']):
        check(f"{float(level):.5f}".lstrip('0'),pooling)
    check(rf"{100*float(trace[0]['x']):.3f}\%",pooling)
    discussion = (ROOT / "manuscript/closing.tex").read_text(encoding="utf-8")
    low, high = [100 * frontier["H_terminal", "1", b] for b in (0, 1/6)]
    check(rf"from ${low:.2f}\%$ to ${high:.2f}\%$", discussion)
    check(f"costs ${low - high:.2f}$ percentage points", discussion)
    check(f"from ${gap[0]:.2f}$ to ${gap[1]:.2f}$ points", discussion)
    from funding_gap import coefficient, A
    from math import log
    refinement = re.sub(r"\s+", "", (ROOT / "manuscript/refinement.tex").read_text())
    cases = {(int(r['n'])//48, float(r['factor'])): r for r in rows('funding_gap')
             if r['mode']=='stock' and float(r['gamma'])==1.}
    for m in [1,12,120,480]:
        z = cases[m,1.]
        g=100*float(z['gap'])
        x=100*float(z['target'])
        zero=100*float(cases[m,0.]['gap'])
        check(f"{m}&{x:.4f}&{g:.6f}&{m*g:.6f}&{zero:.4f}"+r"\\",refinement)
    y=1-5**(-A)
    zero=A/(1+A)*(1-5**(-A-1))-y*log(5)/4
    check(r"$\infty$&"+f"{100*y:.4f}&0&{100*coefficient(A)/12:.6f}&{100*zero:.4f}"+r"\\",refinement)
    for key in ('slack','convexity'):
        check(f"{100*float(cases[1,1.][key]):.6f}",refinement)
    audit=rows('audit_solver')
    assert len(audit)==30 and max(float(r['diff']) for r in audit)<1e-9
    sensitivity = re.sub(r"\s+", "", (ROOT/"manuscript/sensitivity.tex").read_text())
    gain = rows("gain")
    assert len(gain)==7
    check(r"10\%",sensitivity)
    for z in gain:
        assert float(z["volume"]) == .10
        g = float(z["gamma"])
        label = f"{g:.2f}".lstrip("0")
        line = "1.00&0&0" if g == 1 else f"{label}&{float(z['c_b'])*1e4:.3f}&{float(z['R'])*1e4:.6f}"
        check(line+r"\\",sensitivity)
        assert float(z["difference"])<1e-27
    checks = rows("gain_checks")
    assert len(checks)==60 and all(int(z['success']) and float(z['abs_diff'])<1e-6 for z in checks)
    for z in rows('crossing'):
        check(f"{float(z['mean']):.3f}",evaluation)
        check(f"{100*float(z['D']):.3f}",evaluation)
        for col in ['X12','X24']:
            check(f"{100*float(z[col]):.4f}",(ROOT/"supplement/gainchecks.tex").read_text())
    sharp=59/348
    check(rf"{100*ref/frontier['H_terminal','1',sharp]:.2f}\%",evaluation)
    local=rows('gain_local')
    details=(ROOT/"supplement/gainchecks.tex").read_text()
    for j,digits in [(0,8),(1,13),(3,13)]:
        check(f"{float(local[j]['gain_over_delta_squared']):.{digits}f}",details)
    check(f"{float(local[0]['limit']):.13f}",details)
    bitcoin=(ROOT/'manuscript/bitcoin.tex').read_text()
    for key in ('constant','hyperbolic'):
        check(f"{float(replay[12,key]['paid24_btc']):,.0f}",bitcoin)
    monthly = matched[1/6]
    check(rf"{100*float(monthly['X48']):.4f}\%",evaluation)
    check(f"{float(replay[12,'hyperbolic']['total_btc']):,.0f}",bitcoin)
    comparisons=rows('robust_pool_checks')
    assert sum(int(r["instances"]) for r in comparisons)==3180
    assert max(float(r["max_level_reward_disagreement"]) for r in comparisons)<1e-10
    assert max(float(r['ode_error']) for r in rows('radius_witness'))<1e-10
    assert len(rows('funding_gap'))==562
    check(f"{sum(int(r['attempts']) for r in audit)} prefix solves",(ROOT/'supplement/audit.tex').read_text())
    check(f"{sum(int(r['success']) for r in audit)} met both",(ROOT/'supplement/audit.tex').read_text())
    print("Verified table values, nine prescribed-volume cases, 60 gain checks, crossing paths, retention, pooling, diffusion counts, gap components, replay and solver agreement.")


if __name__ == "__main__":
    main()
