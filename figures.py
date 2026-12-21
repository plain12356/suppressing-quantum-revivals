"""Regenerate all figures and the plotted data. Times and energies are dimensionless."""
from scipy.optimize import brentq
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def rate(x, b, c, k):
    """Lower bound on the suppression rate of the construction, Sec. S3.1 of the Supplemental Material."""
    n = (x - np.pi / 2 - k / b) * (c*c + b*b) / c
    assert np.all(b > 0) and np.all(c > 0) and np.all(n > 0)
    attenuation = (np.pi - np.arctan((1+c)/b) + np.arctan((1-c)/b))/2 - np.arctan(b/c)
    return (2*n*attenuation + k*np.log1p(b**-2))/x

plt.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False,
                     'pdf.fonttype':42,'axes.labelcolor':'#142f43','axes.linewidth':.7})
blue,red,teal='#175492','#b44020','#007565'
x=np.geomspace(10,1e8,401)
h=x**(-1/3)
r=rate(x,h*h,1-h,1)
ceiling=np.pi*(1-1/x)
assert np.all((r>0)&(r<ceiling))
np.savetxt('rates.csv',np.c_[x,r,ceiling],delimiter=',',header='x,achieved_lower,upper',comments='')
fig,axes=plt.subplots(1,2,figsize=(6.8,2.35),layout='constrained')
a,b=axes
a.semilogx(x,ceiling,c=red,ls='--',label='Upper bound')
a.semilogx(x,r,c=blue,label='Explicit construction')
a.set(ylim=(0,3.45),xlabel=r'Mean energy $x$',ylabel=r'Rate $-\log\varepsilon_\infty^*(x)/x$',xticks=10.**np.arange(1,9,2))
a.legend(frameon=False,loc='lower right',fontsize=8)
for lam,co,ls in [(1,blue,'-'),(2,teal,'--'),(3,red,':')]:
    t=np.linspace(0,4,401)
    b.plot(t,np.minimum(lam,t),color=co,ls=ls,lw=1.8,label=fr'$\lambda={lam}$')
b.set(xlim=(0,4),ylim=(0,3.45),xlabel=r'Window exponent $\rho$',ylabel=r'Limit of $(\log d_{\min})/x$')
b.legend(frameon=False,loc='upper left',fontsize=8)
for ax,title in zip(axes,['(a)  Revival suppression','(b)  Occupied levels']):
    ax.set_title(title,loc='left',fontsize=10)
    ax.grid(axis='y',alpha=.24)
fig.savefig('rates.pdf')
# Dimensionless time. Evaluate single-register overlaps before taking powers.
def kernel(t,d):
    return (np.sinc(t)/np.sinc(t/d))**2
def peak(d):
    root=brentq(lambda z: np.cos(np.pi*z)*np.sin(np.pi*z/d)-np.sin(np.pi*z)*np.cos(np.pi*z/d)/d,1.01,1.99)
    return root,kernel(root,d)
def block(t,g):
    return np.prod(np.cos(np.outer(t,g)/2)**2,axis=1)
m=6
g=2*np.pi/2**np.arange(1,9)
control=np.r_[np.pi,np.repeat((g.sum()-np.pi)/7,7)]
assert np.allclose(g.sum(),control.sum())
t=np.linspace(1,16,15001)
p=block(t,g)**m
q=block(t,control)**m
same_grid=2*np.pi/256*np.array([1,2,3,4,5,6,106,128])
other=block(t,same_grid)**m
assert abs(other[1000]-.11402399195121424)<1e-13
assert np.max(abs(p-kernel(t,256)**m))<1e-20
assert np.isclose(q[13000],np.cos(np.pi/128)**84)
assert np.isclose(block([256],g)[0],1)
np.savetxt('returns.csv',np.c_[t,p,q,other],delimiter=',',header='time,dyadic,control,same_grid',comments='')
print('Control at 14',q[13000])
from scipy.optimize import minimize_scalar
for gaps,lo,hi,tp,vp in [(control,13.9,14.1,14.0136,.978061),(same_grid,2.1,2.25,2.16334,.236767)]:
    r=minimize_scalar(lambda s:-block([s],gaps)[0]**m,bounds=(lo,hi),method='bounded',options={'xatol':1e-12})
    assert abs(r.x-tp)<1e-4 and abs(-r.fun-vp)<1e-6
    assert -r.fun>=(block(t,gaps)**m).max()-1e-12
    print('Control peak time and value',r.x,-r.fun)
for d in (16,256):
    z,v=peak(d)
    print('D, peak time, register peak, full peak',d,z,v,v**m)
fig,a=plt.subplots(figsize=(3.43,2.3),layout='constrained')
a.plot(t,q,c=red,lw=1.5,label='Equal gaps (left)')
a.plot(t,other,c=teal,lw=1.6,ls=(0,(2.5,1.2)),label='Same energies (left)')
a.annotate('0.978',(t[q.argmax()],q.max()),xytext=(9.6,.86),arrowprops=dict(arrowstyle='->',color=red,lw=.8),fontsize=8,color=red)
a.annotate('0.237',(t[other.argmax()],other.max()),xytext=(3.4,.38),arrowprops=dict(arrowstyle='->',color=teal,lw=.8),fontsize=8,color=teal)
a.set(xticks=[1,4,8,12,16],xlim=(1,16),ylim=(0,1.1),xlabel=r'Time in units of $\tau$')
a.set_ylabel('Survival probability')
b=a.twinx()
b.spines['right'].set_visible(True); b.spines['top'].set_visible(False)
b.plot(t,p*1e8,c=blue,lw=1.3,label=r'Dyadic (right)')
b.set(ylim=(0,1.1*1.25))
b.set_ylabel(r'Survival probability ($10^{-8}$)')
b.annotate(r'$1.1\times10^{-8}$',(t[np.argmax(p[:2000])],p.max()*1e8),xytext=(2.6,1.15),arrowprops=dict(arrowstyle='->',color=blue,lw=.8),fontsize=8,color=blue)
h1,l1=a.get_legend_handles_labels(); h2,l2=b.get_legend_handles_labels()
fig.legend(h1+h2,l1+l2,frameon=False,loc='outside upper center',fontsize=7,ncol=3,handlelength=1.6,columnspacing=.9)
fig.savefig('comparison.pdf')
# Bound under static independent-site Hamiltonian and product-state assumptions.
eta=.02
delta=.005
s=np.linspace(1,2,25)
N=33000
alpha=.05
rng=np.random.default_rng(1729)
err=rng.uniform(-delta,delta,(m,8))
imb=rng.uniform(-eta,eta,(m,8))
data=[]
for k in range(4):
    angles=s[:,None,None]*(g*(1+err))[None,:,k:k+4]*2**(k-1)
    ps=np.prod(1-(1-imb[None,:,k:k+4]**2)*np.sin(angles)**2,axis=-1)
    cnt=rng.binomial(N,ps)
    for j,y in enumerate(s):
        for i in range(m):
            data.append([k,i,y,ps[j,i],cnt[j,i]])
np.savetxt('synthetic_counts.csv',data,delimiter=',',header='scale_index,register_index,rescaled_time,probability,successes',comments='')
term=np.sqrt(np.log(len(data)/alpha)/(2*N))
corr=(2*np.pi*1.005*15/16)**2/(8*24**2)
mx=np.max(np.array(data)[:,-1])/N
print('Largest simulated frequency, confidence margin, interpolation margin, simultaneous bound',mx,term,corr,(mx+term+corr)**m)
def upper(d):
    return (peak(16)[1]+2*np.pi*15/16*d+4*eta**2)**m
print('Static errors',upper(delta))
fig,(a,b)=plt.subplots(2,1,figsize=(3.43,3.65),layout='constrained')
ds=np.linspace(0,.015,201)
a.semilogy(ds*100,upper(ds),color=teal)
a.axhline(1e-6,ls='--',color=red,lw=1)
a.scatter([.5],[upper(.005)],color=teal,s=16)
a.set(xlabel='Maximum gap error (%)',ylabel='Upper bound',xlim=(0,1.5))
arr=np.array(data)
vals=arr[:,4].reshape(4,25,6).max(axis=(0,2))/N
b.plot(s,vals,'o',c=blue,ms=3,label='Synthetic maxima')
b.plot(s,vals+term+corr,c=teal,label='With margins')
b.axhline(.1,ls='--',color=red,lw=1)
b.set(xlim=(.99,2.01),ylim=(0,.11),xlabel='Rescaled time',ylabel='Block survival prob.')
b.legend(frameon=False,fontsize=7,loc='upper right',bbox_to_anchor=(1,.91))
for ax,title in zip((a,b),['(a)  Static calibration errors','(b)  Simulated four-spin tests']):
    ax.set_title(title,loc='left',fontsize=9)
    ax.grid(axis='y',alpha=.23)
fig.savefig('robust.pdf')
