"""Continuous comparisons, a sharpness witness and grid error for the paper."""
import csv
from math import exp, expm1, log, sin, pi, sqrt
from pathlib import Path
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from figures import plt, navy, teal, rust, grey, save

ROOT = Path(__file__).resolve().parents[1]
H, T, Y = 48., 12., .5
RADIUS = 2/T
AREA = T*log(1+H/T)
RATE = log(2)/AREA


def save_rows(name, rows):
    with (ROOT/'results'/('radius_'+name+'.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def witness(beta, eps):
    """Affine M up to Y. Compare with an advance of integrated participation."""
    a = beta*Y/expm1(beta*AREA)
    def area(t):
        return T*log(1+t/T)+eps*sin(pi*t/H)**2
    def reward(t):
        return T/(T+t)+eps*pi/H*sin(2*pi*t/H)
    def state(t):
        return a/beta*expm1(beta*area(t))
    def rhs(t, pair):
        r = reward(t)
        flow = (a+beta*pair[0])*r
        return [flow, flow*(1-r)]
    dep = quad(lambda t: rhs(t, [state(t)])[1], 0, H, epsabs=1.e-13)[0]
    ode = solve_ivp(rhs, [0,H], [0.,0.], t_eval=[H/2,H], atol=2.e-15, rtol=2.e-13)
    err = max(abs(state(H/2)-ode.y[0,0]), abs(Y-ode.y[0,1]), abs(dep-ode.y[1,1]))
    return dict(beta=beta, eps=eps, intercept=a, X24=state(H/2), X48=state(H),
                deposits=dep, ode_error=err)


def frontier(beta):
    """Nominal depletion, nominal X(H)=1/2 and free initial reward."""
    # c here denotes the reciprocal intercept d = 1 + c_paper / 2.
    def area(t,c):
        if not beta:
            return t/c
        d = max(0.,min(t,2*(1-c)/beta))
        if d == t:
            return t
        return d+2/beta*log((c+t*beta/2)/(c+d*beta/2))
    c = brentq(lambda r: area(H,r)-AREA, 1-H*beta/2, 10.)
    plateau = max(0.,2*(1-c)/beta) if beta else 0.
    def f(t):
        r = 1/max(1,c+t*beta/2)
        return RATE*exp(-RATE*area(t,c))*r*(1-r)
    dep = quad(f,0,H,points=[plateau])[0]
    return dict(beta=beta, reciprocal_intercept=c, plateau=plateau,
                initial=1/max(c,1), last=1/(c+H*beta/2),
                X12=1-exp(-RATE*area(12,c)),X48=1-exp(-RATE*area(H,c)),deposits=dep)


def grid(h):
    a = h/T
    r,err = 1.,0.
    for i in range(1,round(H/h)+1):
        r = 2*r/(1+sqrt(1+4*a*r))
        err = max(err,r-1/(1+i*a))
    return dict(months_per_step=h,endpoint=r,max_abs_error=err,relative_error=r*(1+H/T)-1)


def plot():
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.12,2.60),layout='constrained')
    t=np.linspace(0,H,301)
    for b,co,ls,label in [(0,navy,'--','0'),(.12,'#80629a',':','0.12'),
                          (RADIUS,teal,'-','1/6'),(.3,rust,'-.','0.30')]:
        row=frontier(b)
        r=1/np.maximum(1.,row['reciprocal_intercept']+b*t/2)
        ax.plot(t,100*r,color=co,ls=ls,label=label,lw=1.8)
    ax.set(title='A   Revenue-maximizing schedules',xlabel='Months after grace',
           ylabel='Claimant share (%)',xticks=[0,12,24,36,48],xlim=[0,48],ylim=[0,105])
    ax.legend(loc='upper right',ncol=2,columnspacing=.9,handlelength=2.2,title='Required bound',title_fontsize=7)
    rows=[frontier(b) for b in np.linspace(0,.30,161)]
    x=[r['beta'] for r in rows]
    for field,co,ls,label,offset in [('deposits',navy,'-','Reserve at 48 months',-11),
                                     ('X12',teal,'--','Settled by 12 months',8)]:
        y=[100*r[field] for r in rows]
        bx.plot(x,y,color=co,ls=ls,label=label)
        pt=100*frontier(RADIUS)[field]
        bx.scatter([RADIUS],[pt],s=26,c=co,zorder=4,edgecolors='white',linewidth=.6)
        bx.annotate(f'{pt:.2f}%',(RADIUS,pt),xytext=(-37,offset),textcoords='offset points',
                    color=co,fontsize=7.4)
    bx.axvline(RADIUS,color=grey,linestyle=':',lw=1,zorder=1)
    bx.set(title='B   Funding and early settlement',xlabel=r'Required bound $\beta$ (per month)',
           ylabel='Opening pool (%)',xticks=[0,.1,RADIUS,.25,.3],xticklabels=['0','0.1','1/6','0.25','0.3'],
           xlim=[0,.3],ylim=[12,36])
    bx.legend(loc='upper left',ncol=1,fontsize=7.0,labelspacing=.2,borderaxespad=.25)
    save(fig,'radius')


def growth(t):
    """Rows give reserve odds and twice their derivative at matched endpoints."""
    t=np.asarray(t)
    return [(t/T,np.full_like(t,2/T,dtype=float)),
            (np.sqrt(1+t/2)-1,.5/np.sqrt(1+t/2)),
            (5**(t/H)-1,(2*log(5)/H)*5**(t/H))]


def matched_endpoints():
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.1,2.52),layout='constrained')
    t=np.linspace(0,H,301)
    for i,((k,y),co,ls,name) in enumerate(zip(growth(t),[teal,rust,navy],
                               ['-','-.','--'],['Hyperbolic','Inverse square root','Exponential'])):
        ax.plot(t,k,color=co,ls=ls,lw=1.85,label=name)
        bx.plot(t,y,color=co,ls=ls,lw=1.85)
        j=[141,-1,0][i]
        bx.scatter(t[j],y[j],s=31,c=co,edgecolors='white',linewidth=.55,zorder=3,clip_on=False)
        bx.annotate(f'{y[j]:.3f}',(t[j],y[j]),xytext=[(6,7),(-26,-13),(5,-10)][i],
                    textcoords='offset points',fontsize=7.7,color=co,weight='bold')
    ax.set(title='A   Same initial and final shares',ylabel='Reserve per unit retained',
           ylim=(0,4.12),yticks=np.arange(5))
    ax.legend(loc='upper left',labelspacing=.19,borderaxespad=.12,fontsize=7.1,handlelength=2.45)
    bx.set(title='B   The minimum sets the threshold',ylabel='Twice the slope (per month)',
           ylim=(0,.53),yticks=[0,.1,.2,.3,.4,.5])
    for panel in [ax,bx]:
        panel.set(xlim=(0,H),xticks=[0,12,24,36,48],xlabel='Months after grace')
    save(fig,'threshold')


if __name__=='__main__':
    matched_endpoints()
    save_rows('witness',[witness(b,e) for b in [.08,.12,RADIUS,.17,.2,.3] for e in [0.,1e-4,.15]])
    save_rows('frontier',[frontier(b) for b in [0.,.08,.12,RADIUS,.20,.30,1.]])
    save_rows('grid',[grid(h) for h in [1.,.25,1/30,1/4320]])
    plot()
