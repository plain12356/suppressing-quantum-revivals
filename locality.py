"""Generate Fig. 3 (locality.pdf) and its data: three preparations of the same 48 spins on one energy grid.
Probabilities are computed from the energy weights. Times and energies are dimensionless.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import i0, roots_legendre
from scipy.optimize import minimize_scalar
from scipy.integrate import quad
plt.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False,
                     'pdf.fonttype':42,'axes.labelcolor':'#142f43','axes.linewidth':.7})
P=256
h=2*np.pi/P
x=6*np.pi*255/256
a=x-np.pi/2
M=round(2*a/h)
assert M==1402
def rounded(order):
    q,w=roots_legendre(order)
    s=(q+1)/2
    y=h*(np.arange(M)[:,None]+s)
    mass=h*w/2*i0(np.sqrt(np.maximum(0,y*(2*a-y))))/(2*np.sinh(a))
    p=np.zeros(M+1)
    p[:-1]=mass@(1-s)
    p[1:]+=mass@s
    return p
u=rounded(32)
assert np.max(abs(u-rounded(16)))<1e-15
p=(np.pad(u,(0,P//2))+np.pad(u,(P//2,0)))/2
y=np.arange(len(p))*h
v=np.ones(1)
for _ in range(6):
    v=np.convolve(v,np.ones(256)/256)
assert len(p)==len(v)==1531 and min(p)>0 and abs(sum(p)-1)<1e-13
assert abs(y@p-x)<1e-12 and abs(p@np.exp(-1j*y))<1e-14
np.savetxt('local_weights.csv',np.c_[y,v,p],delimiter=',',header='energy,product,correlated',comments='')
# Explicit 48-spin encoding. The first (highest gap) bit in each byte is first.
indices=np.arange(len(p))
registers=np.clip(indices[:,None]-255*np.arange(6),0,255).astype(np.uint8)
bits=np.unpackbits(registers,axis=1)
assert np.unique(bits,axis=0).shape==(1531,48)
assert np.max(abs(bits@np.tile(2*np.pi/2**np.arange(1,9),6)-y))<1e-12
with open("local_state.csv","w") as out:
    out.write("index,basis_bits,amplitude\n")
    for j,row in enumerate(bits):
        out.write(f"{j},"+"".join(map(str,row))+f",{np.sqrt(p[j]):.17g}\n")
def char(t):
    s=np.sqrt((a*a*(1-np.asarray(t)**2)).astype(complex))
    return np.exp(-1j*a*t)*np.sinc(1j*s/np.pi)*a/np.sinh(a)
# Alias check with independent Fourier sum.
k=np.arange(-300,301)
errors=[]
for t in [.5,1.,1.02,1.1,1.4,3.2,16.]:
    reconstructed=np.sum(np.sinc(t/P+k)**2*char(t+P*k))
    errors.append(abs(reconstructed-u@np.exp(-1j*y[:M+1]*t)))
assert max(errors)<1e-13
def prob(t):
    return abs(p@np.exp(-1j*y*t))**2
t=np.linspace(1,16,30001)
values=np.hstack([abs(np.exp(-1j*z[:,None]*y)@p)**2 for z in np.array_split(t,200)])
j=values.argmax()
opt=minimize_scalar(lambda t:-prob(t),bounds=(t[j-1],t[j+1]),method='bounded',options={'xatol':1e-12})
upper=1/(((1+2/np.pi)**2-1)*np.sinh(a)**2)
lower=np.exp(-2*x/(2/np.pi*np.arccos(1/16)))
assert -opt.fun<upper and -opt.fun>lower
print('W, K, mean',y[-1],len(y),y@p)
print('alias absolute residual',max(errors))
print('refined peak estimate',opt.x,-opt.fun,'rigorous bracket',lower,upper)
print('ratio of product peak to guaranteed upper',1.105076322690658e-8/upper)
for B in [1.2,2,16,1000]:
    measure=2/np.pi*quad(lambda z:1/np.cosh(z),0,np.arccosh(B))[0]
    assert np.isclose(measure,2/np.pi*np.arccos(1/B))
np.savetxt('local_trace.csv',np.c_[t,values],delimiter=',',header='time,correlated_probability',comments='')
fig,(ax,bx)=plt.subplots(1,2,figsize=(6.8,2.45),layout='constrained')
from scipy.signal.windows import chebwin
degree=len(p)-1
stretch=np.cos(np.pi/(2*degree))/np.cos(np.pi/P)
peak=1/np.cosh(degree*np.arccosh(stretch))**2
dolph=chebwin(len(p),-10*np.log10(peak))
dolph/=dolph.sum()
assert np.min(dolph)>0
for weights,label,c,ls in [(v,'Product','#b44020','--'),(dolph,'Chebyshev','#007565',':'),(p,'Kaiser','#175492','-')]:
    ax.semilogy(y,weights,label=label,c=c,ls=ls)
ax.legend(loc='lower center',frameon=False,fontsize=8)
ax.set(xlabel='Dimensionless energy',ylabel='Spectral weight',ylim=(1e-15,2e-2),xlim=(0,2*x))
mask=t<=3
bx.plot(t[mask],values[mask]*1e14,c='#175492',lw=1.2)
bx.set(xlabel=r'Time in units of $\tau$',ylabel=r'Survival prob. ($10^{-14}$)',xlim=(1,3),ylim=(0,-opt.fun*1e14*1.1))
for ax,title in [(ax,'(a)  Same 1,531 energies'),(bx,'(b)  Kaiser preparation')]:
    ax.grid(axis='y',alpha=.25)
    ax.set_title(title,fontsize=10,loc='left')
fig.savefig('locality.pdf')
