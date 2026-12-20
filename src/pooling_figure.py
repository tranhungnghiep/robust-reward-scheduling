"""Show the annual checkpoint example using the same solver as the frontier."""
import csv
from matplotlib.patches import FancyBboxPatch
from robust_pool import PowerPool
from figures import np,plt,save,ROOT,navy,teal,grey,rust

def example():
    pool=PowerPool([.05]*48,b=1/6)
    marks={12:.23,24:.36,36:.44,48:.50}
    pooled=pool.solve(marks)
    single=pool.solve({48:.50})
    direct=pool.solve(marks,direct=True)
    assert abs(direct.deposits-pooled.deposits)<1e-12
    assert [(l,r) for l,r,_ in pooled.blocks]==[(0,24),(24,48)]
    assert pooled.solves==6
    rows=[]
    for i,y in marks.items():
        v=pool._level(i-12,i,marks.get(i-12,0.),y)
        a,z,w=next(block for block in pooled.blocks if block[0]<i<=block[1])
        rows.append(dict(month=i,target=y,individual=v,begin=a,end=z,pooled=w,
                         x=pooled.path[i],x_terminal_only=single.path[i],
                         D=pooled.deposits,solves=pooled.solves))
    return rows

def main():
    rows=example()
    with (ROOT/'results'/'pooling_example.csv').open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.12,2.13),gridspec_kw={'width_ratios':[1.22,1]})
    fig.subplots_adjust(left=.01,right=.98,top=.82,bottom=.20,wspace=.32)
    ax.set_title('A   Merge adjacent intervals',pad=11)
    ax.set(xlim=(0,4),ylim=(0,1))
    ax.axis('off')
    def box(x,y,width,label,color,fill):
        ax.add_patch(FancyBboxPatch((x,y),width,.215,boxstyle='round,pad=0.008,rounding_size=0.023',
                                     edgecolor=color,facecolor=fill,linewidth=.8))
        ax.text(x+width/2,y+.108,label,ha='center',va='center',fontsize=8,color=color,weight='bold')
    for i,r in enumerate(rows):
        ax.text(i+.5,.936,'Year '+str(i+1),ha='center',va='center',color=grey,fontsize=7)
        box(i+.065,.61,.87,format(r['individual'],'.5f'),navy,'#f3f6fa')
        ax.annotate('',xy=(1+2*(i//2),.28),xytext=(i+.5,.60),
                    arrowprops=dict(arrowstyle='->',lw=1,color=grey,shrinkB=1))
    for i in (0,2):
        box(i+.065,.045,1.87,'v = '+format(rows[i]['pooled'],'.5f'),teal,'#e8f5f1')
    ax.text(2,.434,'refit',fontsize=7,color=grey,va='center',ha='center')
    ax.text(2,-.175,'Two blocks after six scalar solves',ha='center',va='center',fontsize=7.6,color=navy)
    bx.set_title('B   Settlement relative to targets',pad=11)
    xx=np.arange(4)
    bx.grid(False,axis='x')
    bx.axhline(0,lw=.8,color=grey)
    for key,name,col,mark in [('x_terminal_only','Final target only',rust,'x'),('x','Pooled',teal,'o')]:
        yy=100*np.array([row[key]-row['target'] for row in rows])
        xx2=xx+(-.065 if key=='x_terminal_only' else .065)
        bx.vlines(xx2,0,yy,lw=1.2,color=col)
        bx.plot(xx2,yy,ls='',marker=mark,markersize=5,mew=1.2,color=col,label=name)
    bx.set(xticks=xx,xticklabels=[str(r['month']) for r in rows],xlabel='Month',
           ylabel='Percentage points',ylim=(-.52,.30),yticks=[-.4,-.2,0,.2],xlim=(-.45,3.45))
    bx.legend(loc='lower right',borderaxespad=.06,handlelength=1.1,fontsize=7)
    for axx in (bx,):
        axx.tick_params(labelsize=7)
    save(fig,'pooling')

if __name__=='__main__':
    main()
