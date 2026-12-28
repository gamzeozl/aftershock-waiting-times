import numpy as np
from scipy import integrate, special, optimize
L = np.log
def run(a,d,k,nu,t):
    lg=special.gammaln
    def g_log(z):  # log of latent density, stable
        l0=L(1-d)+(k-1)*L(z)-z-lg(k); l1=L(d)+(k+t-1)*L(z)-z-lg(k+t)
        return np.logaddexp(l0,l1)
    GZ=lambda z:(1-d)*special.gammainc(k,z)+d*special.gammainc(k+t,z)
    Fy=lambda y: GZ(a*np.log1p(y)**nu)   # cdf evaluated at x=1+y
    # integrals on u = log z  (z = e^u); x = exp((z/a)^(1/nu)); dx f(x) = g(z) dz
    # (i) total mass from the x-scale density, written on w = log y, y = log x
    def mass_int(w):
        y=np.exp(w); z=a*y**nu
        return np.exp(L(a*nu)+(nu-1)*L(y)+g_log(z))*y   # f(e^y)e^y * dy/dw
    wlo=(L(1e-300/a)/nu); whi=L((800/a)**(1/nu))
    pts=np.linspace(wlo,whi,60)
    mass=sum(integrate.quad(mass_int,pts[i],pts[i+1],epsabs=0,epsrel=2e-14,limit=200)[0] for i in range(59))
    # (ii) quantiles
    qerr=0
    for p in [1e-3,1e-2,.1,.5,.9,.99,.999]:
        zq=np.exp(optimize.brentq(lambda u:GZ(np.exp(u))-p,-700,L(2000),xtol=1e-15,rtol=1e-15))
        y=np.expm1((zq/a)**(1/nu)); qerr=max(qerr,abs(Fy(y)-p))
    # (iii) mean: series (Prop. 5) vs latent quadrature
    j=np.arange(0,4000)
    lt=-j/nu*L(a)-lg(j+1)
    s=np.sum(np.exp(lt+L(1-d)+lg(k+j/nu)-lg(k)))+np.sum(np.exp(lt+L(d)+lg(k+t+j/nu)-lg(k+t)))
    def mean_int(u):
        z=np.exp(u); return np.exp((z/a)**(1/nu)+g_log(z)+u)
    up=np.linspace(-700,L(900),80)
    qm=sum(integrate.quad(mean_int,up[i],up[i+1],epsabs=0,epsrel=2e-14,limit=200)[0] for i in range(79))
    merr=abs(s-qm)/qm
    # (iv) Shannon entropy: Prop. 7 vs direct quadrature
    Elogg=sum(integrate.quad(lambda u:np.exp(g_log(np.exp(u))+u)*g_log(np.exp(u)),up[i],up[i+1],epsabs=0,epsrel=2e-14,limit=200)[0] for i in range(79))
    Elz=(1-d)*special.digamma(k)+d*special.digamma(k+t)
    EZ=(1-d)*np.exp(lg(k+1/nu)-lg(k))+d*np.exp(lg(k+t+1/nu)-lg(k+t))
    Hf=-Elogg-L(nu)-L(a)/nu+(1/nu-1)*Elz+a**(-1/nu)*EZ
    def Hint(w):
        y=np.exp(w); z=a*y**nu
        lfx=L(a*nu)+(nu-1)*L(y)+g_log(z)-y   # log f(x), x=e^y
        return -np.exp(lfx+y)*lfx*y
    Hd=sum(integrate.quad(Hint,pts[i],pts[i+1],epsabs=0,epsrel=2e-14,limit=200)[0] for i in range(59))
    return abs(mass-1),qerr,merr,abs(Hf-Hd)/abs(Hd),qm,Hd
cfg=[('A',(0.06,0.25,0.80,2.20,0.40)),('B',(0.04,0.55,1.20,2.80,1.00)),('C',(0.08,0.75,0.60,1.70,3.00)),
('D',(0.06,0.001,0.70,2.20,2.00)),('E',(0.06,0.999,0.70,2.20,2.00)),('F',(0.06,0.60,0.70,2.20,0.001)),
('G',(0.06,0.50,0.10,2.20,1.00)),('H',(0.06,0.50,6.00,2.20,1.00)),('I',(1.00,0.50,0.80,1.25,1.00)),
('J',(0.001,0.50,0.80,6.00,1.00)),('K',(5.00,0.40,0.50,1.50,8.00))]
for n,p in cfg:
    r=run(*p); print(n,p,' '.join(f'{v:.2e}' for v in r[:4]),f'mean={r[4]:.5g} H={r[5]:.5g}')
