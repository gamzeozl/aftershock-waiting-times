
#include <math.h>
static double Qg(double a,double x){ /* regularized upper incomplete gamma */
  if(x<=0) return 1; double lg=lgamma(a);
  if(x<a+1){ double ap=a,s=1/a,d=s; for(int i=0;i<2000;i++){ap+=1;d*=x/ap;s+=d;if(d<s*1e-16)break;} return 1-s*exp(-x+a*log(x)-lg);}
  double b=x+1-a,c=1e300,d=1/b,h=d; for(int i=1;i<2000;i++){double an=-i*(i-a);b+=2;d=an*d+b;if(fabs(d)<1e-300)d=1e-300;c=b+an/c;if(fabs(c)<1e-300)c=1e-300;d=1/d;double q=d*c;h*=q;if(fabs(q-1)<1e-15)break;}
  return exp(-x+a*log(x)-lg)*h; }
double qg(double a,double x){return Qg(a,x);}
/* eta = log sigma, logit delta, log kappa, log(nu-1), log tau ; density of Y=log X */
double ll(const double*e,const double*ly,int nE,double lyc,int nC){
  double nu=1+exp(e[3]),k=exp(e[2]),t=exp(e[4]);
  double lw1=-log1p(exp(-e[1])),lw0=-log1p(exp(e[1]));
  double c0=lw0-lgamma(k),c1=lw1-lgamma(k+t),ln=log(nu),s=0;
  for(int i=0;i<nE;i++){ double lz=nu*(ly[i]-e[0]),z=exp(lz); double u=c0+k*lz,v=c1+(k+t)*lz; double m=u>v?u:v,d=fabs(u-v);
    s+=ln-ly[i]-z+m+log1p(exp(-d)); }
  if(nC){ double z=exp(nu*(lyc-e[0])); double S=exp(lw0)*Qg(k,z)+exp(lw1)*Qg(k+t,z); s+=nC*log(S>1e-300?S:1e-300);}
  return s; }
double nllg(const double*e,const double*ly,int nE,double lyc,int nC,int p,double*g){
  double x[5]; for(int i=0;i<5;i++)x[i]=e[i];
  for(int j=0;j<p;j++){double h=1e-5; x[j]=e[j]+h;double a=ll(x,ly,nE,lyc,nC);x[j]=e[j]-h;double b=ll(x,ly,nE,lyc,nC);x[j]=e[j];g[j]=-(a-b)/(2*h);}
  return -ll(x,ly,nE,lyc,nC);}
void llmany(const double*E,long N,const double*ly,int nE,double lyc,int nC,double*out){
  for(long r=0;r<N;r++){ const double*e=E+5*r; double nu=1+exp(e[3]),k=exp(e[2]),t=exp(e[4]);
    double w1=1/(1+exp(-e[1])),w0=1/(1+exp(e[1])); double a=log(w0)-lgamma(k),b=log(w1)-lgamma(k+t),s=0;
    double ls=e[0];
    #pragma GCC ivdep
    for(int i=0;i<nE;i++){double lz=nu*(ly[i]-ls); double z=exp(lz); double u=a+k*lz,v=b+(k+t)*lz; double m=u>v?u:v,n=u>v?v:u; s+=m-z+log(1+exp(n-m));}
    s+=nE*log(nu); if(nC){double z=exp(nu*(lyc-ls));double S=w0*Qg(k,z)+w1*Qg(k+t,z); s+=nC*log(S>1e-300?S:1e-300);} out[r]=s;}
}