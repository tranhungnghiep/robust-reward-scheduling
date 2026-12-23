"""One redemption at different heights. Tiles are counts, not amounts."""
from figures import np, plt, navy, teal, grey, save
from matplotlib.patches import Rectangle

PWLR_CAP=.25
TICKS=(0,1,2,3,4,10)


def split(age):
    r=1/(1+np.asarray(age, dtype=float))
    return r, 1-r


def counts(k):
    if not isinstance(k,int) or k<0:
        raise ValueError("k is a nonnegative integer")
    return 1,k


def render():
    fig=plt.figure(figsize=(7.12,2.47))
    a=fig.add_axes([.056,.207,.447,.66])
    b=fig.add_axes([.55,.017,.45,.87])
    fig.text(.003,.95,'A   Division of recovered value',size=9.1,weight='bold',color=navy)
    fig.text(.55,.95,'B   One more reserve share per interval',size=8.85,weight='bold',color=navy)
    fig.add_artist(plt.Line2D([.53,.53],[.04,.997],transform=fig.transFigure,c='#c5d0d9',lw=.7))
    pale='#d5e5f3'
    x=np.r_[-1.65,np.linspace(0,10,2001)]
    y=split(np.maximum(x,0))[0]*100
    a.fill_between(x,0,y,color=teal,lw=0)
    a.fill_between(x,y,100,color=pale,lw=0)
    a.plot(x,y,color=navy,lw=1.25)
    a.axvline(0,ls=':',color='white',lw=1.)
    a.plot([0,10],[100*PWLR_CAP]*2,ls=(0,(4,2)),color='white',lw=2.1)
    a.plot([0,10],[100*PWLR_CAP]*2,ls=(0,(4,2)),color='#993c14',lw=1.35)
    a.text(9.85,30,'Fixed share (25%)',color='#83360c',ha='right',fontsize=7.3,weight='bold')
    for t,tx,ty,val in [(1,1.35,54,'50%'),(3,3.25,31,'25%'),(10,8.38,14,'9.1%')]:
        v=100*split(t)[0]
        a.scatter(t,v,s=15,color='white',edgecolor=navy,zorder=6,lw=1.,clip_on=False)
        a.text(tx,ty,val,fontsize=7.3,color=navy,weight='bold')
    a.text(-.825,73,'Grace',ha='center',va='center',rotation=90,color='white',fontsize=7.5,weight='bold')
    a.text(5.74,74,'Common reserve',ha='center',color=navy,weight='bold',fontsize=8.4)
    a.text(1.43,9,'Claimant',ha='center',color='white',weight='bold',fontsize=7.6)
    a.set(xlim=(x[0],10),ylim=(0,100),xticks=[0,1,3,5,7,10],xticklabels=['0','T','3T','5T','7T','10T'],
          yticks=[0,25,50,75,100],yticklabels=['0','25%','50%','75%','100%'])
    a.tick_params(length=2,pad=2,colors=grey,labelsize=7.2)
    a.set_xlabel('Time since the end of grace',fontsize=7.8,labelpad=3)
    a.grid(False)
    b.set(xlim=(0,1),ylim=(0,1))
    b.axis('off')
    def label(x,y,text,**kw):
        kw.setdefault('fontsize',7.5)
        kw.setdefault('color',navy)
        b.text(x,y,text,ha='center',va='center',**kw)
    for x,txt in [(.066,'Time'),(.395,'Share count'),(.74,'Claimant'),(.933,'Reserve')]:
        label(x,.93,txt,weight='bold',fontsize=7.15)
    for k in range(5):
        y=.806-.137*k
        owner,reserve=counts(k)
        label(.066,y,['0','T','2T','3T','4T'][k],weight='bold')
        for j in range(owner+reserve):
            b.add_patch(Rectangle((.153+j*.097,y-.052),.089,.104,
                        fc=teal if j==0 else pale,ec='none'))
        label(.74,y,'1' if k==0 else f'1/{k+1}',color=teal,weight='bold',fontsize=8)
        label(.933,y,'0' if k==0 else f'{k}/{k+1}',fontsize=8)
    for y in [.878,.19]:
        b.plot([.006,.996],[y,y],lw=.65,c='#b5c7d2')
    label(.066,.091,r'$kT$',fontsize=8.6)
    label(.39,.091,r'$1+k$',fontsize=8.6)
    label(.74,.091,r'$\frac{1}{k+1}$',fontsize=11.4,color=teal)
    label(.933,.091,r'$\frac{k}{k+1}$',fontsize=11.4)
    save(fig,'mechanism')


if __name__=='__main__':
    render()
