#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
extern "C" int balance(int n, int m, const double* c, const double* a,
                        const double* b, double eps, int limit, double tol,
                        double* p, double* f, double* g, double* residual) {
    if(n<1 || m<1 || !std::isfinite(eps) || eps<=0 || limit<1 || tol<=0) return -1;
    double sa=0,sb=0;
    for(int i=0;i<n;++i){if(!std::isfinite(a[i]) || a[i]<=0)return -1;sa+=a[i];}
    for(int j=0;j<m;++j){if(!std::isfinite(b[j]) || b[j]<=0)return -1;sb+=b[j];}
    if(!std::isfinite(sa) || !std::isfinite(sb) || std::abs(sa-sb)>1e-12*std::max(sa,sb))return -1;
    for(int k=0;k<n*m;++k)if(!std::isfinite(c[k]))return -1;
    std::fill(f,f+n,0);std::fill(g,g+m,0);
    auto lse=[&](bool row,int index) {
        double peak=-std::numeric_limits<double>::infinity();
        int count=row?m:n;
        for(int k=0;k<count;++k) {
            double v=row?(g[k]-c[index*m+k])/eps:(f[k]-c[k*m+index])/eps;
            peak=std::max(peak,v);
        }
        double mass=0;
        for(int k=0;k<count;++k) {
            double v=row?(g[k]-c[index*m+k])/eps:(f[k]-c[k*m+index])/eps;
            mass+=std::exp(v-peak);
        }
        return peak+std::log(mass);
    };
    for(int it=1;it<=limit;++it) {
        for(int i=0;i<n;++i)f[i]=eps*(std::log(a[i])-lse(true,i));
        for(int j=0;j<m;++j)g[j]=eps*(std::log(b[j])-lse(false,j));
        for(int i=0;i<n;++i)if(!std::isfinite(f[i]))return -2;
        for(int j=0;j<m;++j)if(!std::isfinite(g[j]))return -2;
        double shift=f[0];
        for(int i=0;i<n;++i)f[i]-=shift;
        for(int j=0;j<m;++j)g[j]+=shift;
        std::vector<double> rows(n),cols(m);
        for(int i=0;i<n;++i)for(int j=0;j<m;++j){
            double v=std::exp((f[i]+g[j]-c[i*m+j])/eps);
            if(!std::isfinite(v))return -2;
            p[i*m+j]=v;rows[i]+=v;cols[j]+=v;
        }
        *residual=0;
        for(int i=0;i<n;++i)*residual=std::max(*residual,std::abs(rows[i]-a[i]));
        for(int j=0;j<m;++j)*residual=std::max(*residual,std::abs(cols[j]-b[j]));
        if(!std::isfinite(*residual))return -2;
        if(*residual<=tol)return it;
    }
    return 0;
}

namespace {
// Same marginal, regularization and convergence rules as balance(): the only
// change is that the squared-distance cost is built from the point sets.
int check_marginals(int n,int m,const double* a,const double* b) {
    if(n<1 || m<1)return -1;
    double sa=0,sb=0;
    for(int i=0;i<n;++i){if(!std::isfinite(a[i]) || a[i]<=0)return -1;sa+=a[i];}
    for(int j=0;j<m;++j){if(!std::isfinite(b[j]) || b[j]<=0)return -1;sb+=b[j];}
    if(!std::isfinite(sa) || !std::isfinite(sb) || std::abs(sa-sb)>1e-12*std::max(sa,sb))return -1;
    return 0;
}
}

extern "C" int sinkhorn_points(int n,int m,int d,const double* x,const double* y,
                               const double* a,const double* b,double scale,double eps,
                               int limit,double tol,double* c,double* f,double* g,
                               double* residual) {
    if(d<1 || !std::isfinite(scale) || scale<=0)return -1;
    if(check_marginals(n,m,a,b)!=0)return -1;
    if(!std::isfinite(eps) || eps<=0 || limit<1 || !(tol>0.))return -1;
    for(int i=0;i<n;++i)for(int j=0;j<m;++j){
        double dist=0;
        for(int k=0;k<d;++k){
            double delta=x[i*d+k]-y[j*d+k];
            if(!std::isfinite(x[i*d+k]) || !std::isfinite(y[j*d+k]))return -1;
            dist+=delta*delta;
        }
        double cost=scale*dist;
        if(!std::isfinite(cost))return -2;
        c[i*m+j]=cost;
    }
    auto lse=[&](bool row,int index) {
        double peak=-std::numeric_limits<double>::infinity();
        int count=row?m:n;
        for(int k=0;k<count;++k) {
            double v=row?(g[k]-c[index*m+k])/eps:(f[k]-c[k*m+index])/eps;
            peak=std::max(peak,v);
        }
        double mass=0;
        for(int k=0;k<count;++k) {
            double v=row?(g[k]-c[index*m+k])/eps:(f[k]-c[k*m+index])/eps;
            mass+=std::exp(v-peak);
        }
        return peak+std::log(mass);
    };
    std::fill(f,f+n,0);std::fill(g,g+m,0);
    for(int it=1;it<=limit;++it) {
        for(int i=0;i<n;++i)f[i]=eps*(std::log(a[i])-lse(true,i));
        for(int j=0;j<m;++j)g[j]=eps*(std::log(b[j])-lse(false,j));
        for(int i=0;i<n;++i)if(!std::isfinite(f[i]))return -2;
        for(int j=0;j<m;++j)if(!std::isfinite(g[j]))return -2;
        double shift=f[0];
        for(int i=0;i<n;++i)f[i]-=shift;
        for(int j=0;j<m;++j)g[j]+=shift;
        std::vector<double> rows(n),cols(m);
        for(int i=0;i<n;++i)for(int j=0;j<m;++j){
            double v=std::exp((f[i]+g[j]-c[i*m+j])/eps);
            if(!std::isfinite(v))return -2;
            rows[i]+=v;cols[j]+=v;
        }
        *residual=0;
        for(int i=0;i<n;++i)*residual=std::max(*residual,std::abs(rows[i]-a[i]));
        for(int j=0;j<m;++j)*residual=std::max(*residual,std::abs(cols[j]-b[j]));
        if(!std::isfinite(*residual))return -2;
        if(*residual<=tol)return it;
    }
    return 0;
}

// Materializes one row block of the coupling from the converged potentials and
// folds it into the per-source barycenters. No full edge table crosses the API:
// the caller only receives block aggregates of the same objective/gradient.
extern "C" int consume_block(int n,int m,int d,const double* x,const double* y,
                             const double* a,const double* b,const double* c,
                             const double* f,const double* g,double scale,double eps,
                             int begin,int end,double* bary,double* block_value,
                             double* block_gradient,double* row_mass_error) {
    if(n<1 || m<1 || d<1 || begin<0 || end<begin || end>n)return -1;
    if(!std::isfinite(scale) || scale<=0 || !std::isfinite(eps) || eps<=0)return -1;
    (void)b;
    double value_part=0,gradient_part=0,worst=0;
    for(int i=begin;i<end;++i){
        double row_sum=0;
        for(int j=0;j<m;++j){
            double p=std::exp((f[i]+g[j]-c[i*m+j])/eps);
            if(!std::isfinite(p))return -2;
            row_sum+=p;
            for(int k=0;k<d;++k)bary[(i-begin)*d+k]+=p*y[j*d+k];
            double dist=0;
            for(int k=0;k<d;++k){double delta=x[i*d+k]-y[j*d+k];dist+=delta*delta;}
            value_part+=scale*dist*p;
            // Match the dense reference: edges with no mass contribute no entropy.
            if(p>0)value_part+=eps*p*(std::log(p)-1);
            gradient_part+=scale*dist*p;
        }
        worst=std::max(worst,std::abs(row_sum-a[i]));
        for(int k=0;k<d;++k){
            double v=bary[(i-begin)*d+k]/a[i];
            if(!std::isfinite(v))return -2;
            bary[(i-begin)*d+k]=v;
        }
    }
    *block_value=value_part;
    *block_gradient=gradient_part;
    *row_mass_error=worst;
    return 1;
}
