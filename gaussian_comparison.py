"""Mean duration of phase randomization: optimized shifted Gaussian versus the optimal leading term.
Times are in units of 1/Omega. Reproduces the values quoted in Sec. S3.2 and Sec. III B."""
import mpmath as mp
import numpy as np
mp.mp.dps=40

def conditioned_transform(w,s0,sig):
    """|E exp(-i w S)| for S normal with mean s0 and deviation sig, conditioned on S>=0."""
    z=(s0-1j*w*sig*sig)/(sig*mp.sqrt(2))
    return abs(mp.exp(-1j*w*s0-sig*sig*w*w/2)*mp.erfc(-z)/mp.erfc(-s0/(sig*mp.sqrt(2))))

def worst(s0,sig):
    grid=list(np.linspace(1,6,60))+list(np.geomspace(6,400,60))
    return max(conditioned_transform(w,s0,sig) for w in grid)

def conditioned_mean(s0,sig):
    a=s0/(sig*np.sqrt(2))
    return s0+sig*np.sqrt(2/np.pi)*float(mp.exp(-a*a)/mp.erfc(-a))

for eta in (1e-3,1e-6,1e-9):
    lam=np.log(1/eta)
    best=np.inf
    for k in np.linspace(1.0,1.35,15):
        sig=k*np.sqrt(2*lam)
        lo,hi=0.0,8*lam
        for _ in range(30):
            mid=(lo+hi)/2
            lo,hi=(lo,mid) if worst(mid,sig)<=eta else (mid,hi)
        best=min(best,conditioned_mean(hi,sig))
    print(f"eta={eta:g}: shifted Gaussian {best:.2f}, leading-order optimum {2*lam/np.pi:.2f}, ratio {best/(2*lam/np.pi):.2f}")

# Achievable schedules at finite eta, for comparison with the Gaussian.
from scipy.optimize import brentq, minimize

def construction_mean(lam):
    """Smallest mean of the continuous law F of Eq. (9), without the two-level factor,
    whose amplitude stays below exp(-lam) for all t>=1. Since |F(it)| decreases in t,
    the condition is 2*zeta*R(b,c)+log(1+b^-2) >= 2*lam."""
    def R(b,c):
        return 0.5*(np.pi-np.arctan((1+c)/b)+np.arctan((1-c)/b))-np.arctan(b/c)
    def mean(p):
        b,c=np.exp(p[0]),1/(1+np.exp(-p[1]))
        zeta=(2*lam-np.log1p(b**-2))/(2*R(b,c))
        return 1/b+max(zeta,0)*c/(c*c+b*b)
    starts=[(lb,lc) for lb in np.linspace(-5,1,13) for lc in np.linspace(-3,6,10)]
    return min(minimize(mean,s,method='Nelder-Mead',options={'xatol':1e-10,'fatol':1e-10,'maxiter':4000}).fun for s in starts)

def kaiser_mean(lam):
    """Mean a of the Kaiser law of Sec. S8, whose amplitude for t>=1 is at most a/sinh(a)."""
    return brentq(lambda a: np.log(a/np.sinh(a))+lam,0.5,200)

for eta in (1e-3,1e-6,1e-9):
    lam=np.log(1/eta)
    print(f"eta={eta:g}: construction of Eq. (9) {construction_mean(lam):.2f}, Kaiser {kaiser_mean(lam):.2f}")
