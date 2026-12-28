#include <math.h>
/* Summed log density excluding the duration Jacobian, which is parameter-free. */
double exact(int n,const double *w,double s,double d,double k,double v,double t) {
 double a=log1p(-d)-lgamma(k),b=log(d)-lgamma(k+t)-a,l=log(s),val=0;
 for(int i=0;i<n;i++) {
   double q=v*(w[i]-l),h=b+t*q;
   val+=k*q-exp(q)+fmax(h,0.)+log1p(exp(-fabs(h)));
 }
 return val+n*(log(v)+a);
}
