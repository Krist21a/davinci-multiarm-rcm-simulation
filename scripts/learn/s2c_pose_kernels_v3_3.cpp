#include <algorithm>
#include <cmath>
#include <vector>

namespace {

constexpr double PI_DEPTH_EPS = 1e-6;

inline bool finite3(const double* v) {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

inline void skew(const double w[3], double out[9]) {
    out[0] = 0.; out[1] = -w[2]; out[2] = w[1];
    out[3] = w[2]; out[4] = 0.; out[5] = -w[0];
    out[6] = -w[1]; out[7] = w[0]; out[8] = 0.;
}

inline void matmul(const double a[9], const double b[9], double out[9]) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            out[3*i+j] = a[3*i]*b[j] + a[3*i+1]*b[3+j] + a[3*i+2]*b[6+j];
        }
    }
}

inline void matvec(const double a[9], const double x[3], double out[3]) {
    out[0] = a[0]*x[0] + a[1]*x[1] + a[2]*x[2];
    out[1] = a[3]*x[0] + a[4]*x[1] + a[5]*x[2];
    out[2] = a[6]*x[0] + a[7]*x[1] + a[8]*x[2];
}

void rotation_map(const double w[3], double rot[9], double jac[9]) {
    const double theta2 = w[0]*w[0] + w[1]*w[1] + w[2]*w[2];
    const double theta = std::sqrt(theta2);
    if (theta < 1e-12) {
        for (int i = 0; i < 9; ++i) rot[i] = (i%4)==0 ? 1. : 0.;
        for (int i = 0; i < 9; ++i) jac[i] = (i%4)==0 ? 1. : 0.;
        return;
    }
    const double u[3] = {w[0]/theta,w[1]/theta,w[2]/theta};
    const double c = std::cos(theta), s = std::sin(theta), v = 1.-c;
    const double ux=u[0],uy=u[1],uz=u[2];
    rot[0] = c + ux*ux*v;      rot[1] = ux*uy*v - uz*s;  rot[2] = ux*uz*v + uy*s;
    rot[3] = uy*ux*v + uz*s;   rot[4] = c + uy*uy*v;      rot[5] = uy*uz*v - ux*s;
    rot[6] = uz*ux*v - uy*s;   rot[7] = uz*uy*v + ux*s;   rot[8] = c + uz*uz*v;

    double a,b;
    if (theta < 1e-4) {
        a = .5 - theta2/24.;
        b = 1./6. - theta2/120.;
    } else {
        a = (1.-c)/(theta2);
        b = (theta-s)/(theta2*theta);
    }
    double wmat[9],w2[9],t[9];
    skew(w,wmat);
    matmul(wmat,wmat,w2);
    for (int i = 0; i < 9; ++i) {
        const double eye = (i%4)==0 ? 1. : 0.;
        t[i] = eye + a*wmat[i] + b*w2[i];
        jac[i] = t[i];
    }
}

struct Evaluation {
    bool valid = false;
    double cost = 0.;
    std::vector<double> residual;
    std::vector<double> jacobian;
};

Evaluation evaluate_pose(const double* local,const double* image,int n,const double k[4],
                         const double r0[9],const double t[3],const double centre[3],
                         const double tcp0[3],const double x[6]) {
    Evaluation out;
    out.residual.assign(2*n,0.);
    out.jacobian.assign(2*n*6,0.);
    double dr[9],rj[9],m[9];
    rotation_map(x,dr,rj);
    matmul(dr,r0,m);
    out.valid = true;
    for (int i = 0; i < n; ++i) {
        const double q[3] = {local[3*i]-centre[0],local[3*i+1]-centre[1],local[3*i+2]-centre[2]};
        double rel[3];
        matvec(m,q,rel);
        const double xyz[3] = {rel[0]+tcp0[0]+x[3],rel[1]+tcp0[1]+x[4],rel[2]+tcp0[2]+x[5]};
        if (!(xyz[2]>PI_DEPTH_EPS) || !finite3(xyz)) {
            out.valid = false;
            return out;
        }
        const double uvx = xyz[0]/xyz[2], uvy = xyz[1]/xyz[2];
        const double rx = k[2] - k[0]*uvx - image[2*i];
        const double ry = k[3] - k[1]*uvy - image[2*i+1];
        if (!std::isfinite(rx) || !std::isfinite(ry)) {
            out.valid = false;
            return out;
        }
        out.residual[2*i] = rx;
        out.residual[2*i+1] = ry;
        double pj[3][3] = {};
        for (int c = 0; c < 3; ++c) {
            pj[0][c] = rel[2]*rj[3+c] - rel[1]*rj[6+c];
            pj[1][c] = rel[0]*rj[6+c] - rel[2]*rj[c];
            pj[2][c] = rel[1]*rj[c] - rel[0]*rj[3+c];
        }
        double full[3][6] = {};
        for (int c = 0; c < 3; ++c) {
            full[0][c] = pj[0][c]; full[1][c] = pj[1][c]; full[2][c] = pj[2][c];
        }
        full[0][3] = full[1][4] = full[2][5] = 1.;
        for (int c = 0; c < 6; ++c) {
            out.jacobian[(2*i)*6+c] = -k[0]/xyz[2]*(full[0][c]-uvx*full[2][c]);
            out.jacobian[(2*i+1)*6+c] = -k[1]/xyz[2]*(full[1][c]-uvy*full[2][c]);
        }
        out.cost += std::sqrt(1.+rx*rx)-1. + std::sqrt(1.+ry*ry)-1.;
    }
    return out;
}

bool solve6(const double ain[6][6],const double bin[6],double x[6]) {
    double a[6][7];
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) a[i][j] = ain[i][j];
        a[i][6] = bin[i];
    }
    for (int col = 0; col < 6; ++col) {
        int pivot = col;
        double best = std::abs(a[col][col]);
        for (int row = col+1; row < 6; ++row) {
            const double v = std::abs(a[row][col]);
            if (v > best) { best = v; pivot = row; }
        }
        if (!(best > 1e-14) || !std::isfinite(best)) return false;
        if (pivot != col) {
            for (int j = col; j < 7; ++j) std::swap(a[col][j],a[pivot][j]);
        }
        for (int row = col+1; row < 6; ++row) {
            const double f = a[row][col]/a[col][col];
            if (f == 0.) continue;
            for (int j = col; j < 7; ++j) a[row][j] -= f*a[col][j];
        }
    }
    for (int row = 5; row >= 0; --row) {
        double v = a[row][6];
        for (int j = row+1; j < 6; ++j) v -= a[row][j]*x[j];
        x[row] = v/a[row][row];
        if (!std::isfinite(x[row])) return false;
    }
    return true;
}

bool boundary_stationary(const double x[6],const double g[6]) {
    static constexpr double LO[6] = {-.65,-.65,-.65,-.006,-.006,-.006};
    static constexpr double HI[6] = {.65,.65,.65,.006,.006,.006};
    for (int i = 0; i < 6; ++i) {
        const bool lo = x[i] <= LO[i]+1e-13, hi = x[i] >= HI[i]-1e-13;
        if (!lo && !hi && std::abs(g[i]) > 1e-8) return false;
        if (lo && g[i] < -1e-8) return false;
        if (hi && g[i] > 1e-8) return false;
    }
    return true;
}

} // namespace

extern "C" __declspec(dllexport) void hits_roi_c(const double* uvq,const double* vertices,const int* faces,int nf,
                                                  const int* xx,const int* yy,int np,int sign,double factor,
                                                  double* best,double* side,double* zgeom,double* local) {
    if (!uvq || !vertices || !faces || !xx || !yy || !best || !side || !zgeom || !local || nf < 0 || np < 0) return;
    if (np == 0) return;
    int sxmin = xx[0],sxmax = xx[0],symin = yy[0],symax = yy[0];
    for (int j = 1; j < np; ++j) {
        sxmin = std::min(sxmin,xx[j]); sxmax = std::max(sxmax,xx[j]);
        symin = std::min(symin,yy[j]); symax = std::max(symax,yy[j]);
    }
    for (int i = 0; i < nf; i++) {
        const int ia=faces[3*i],ib=faces[3*i+1],ic=faces[3*i+2];
        const double *a=uvq+3*ia,*b=uvq+3*ib,*c=uvq+3*ic;
        if (!(a[2]>0&&b[2]>0&&c[2]>0)) continue;
        const double xmin=std::min({a[0],b[0],c[0]}),xmax=std::max({a[0],b[0],c[0]});
        const double ymin=std::min({a[1],b[1],c[1]}),ymax=std::max({a[1],b[1],c[1]});
        if (xmax<sxmin || xmin>sxmax || ymax<symin || ymin>symax) continue;
        const double bx=b[0]-a[0],by=b[1]-a[1],cx=c[0]-a[0],cy=c[1]-a[1],det=bx*cy-by*cx;
        if (std::abs(det)<=1e-9) continue;
        const double qb=b[2]-a[2],qc=c[2]-a[2];
        const double slope=std::max(std::abs((qb*cy-qc*by)/det),std::abs((qc*bx-qb*cx)/det));
        for (int j = 0; j < np; j++) {
            const double x=xx[j],y=yy[j];
            if (x<xmin||x>xmax||y<ymin||y>ymax) continue;
            const double dx=x-a[0],dy=y-a[1],u=(dx*cy-dy*cx)/det,v=(bx*dy-by*dx)/det;
            if (u<0||v<0||u+v>1) continue;
            const double q0=a[2]+u*qb+v*qc,qobs=q0-factor*slope;
            if (!(qobs>0)) continue;
            const double z=1./qobs;
            if (!(z<best[j])) continue;
            best[j]=z; side[j]=sign; zgeom[j]=1./q0;
            const double wa=(1-u-v)*a[2]/q0,wb=u*b[2]/q0,wc=v*c[2]/q0;
            for (int k=0;k<3;k++) local[3*j+k]=wa*vertices[3*ia+k]+wb*vertices[3*ib+k]+wc*vertices[3*ic+k];
        }
    }
}

extern "C" __declspec(dllexport) int refine_seed_c(const double* local,const double* image,int n,const double* kin,
                                                    const double* rin,const double* tin,double* out_A,double* out_b) {
    if (!local || !image || !kin || !rin || !tin || !out_A || !out_b || n < 4) return -1;
    double k[4],r0[9],t[3];
    for (int i = 0; i < 4; ++i) k[i] = kin[i];
    for (int i = 0; i < 9; ++i) r0[i] = rin[i];
    for (int i = 0; i < 3; ++i) t[i] = tin[i];
    if (!std::isfinite(k[0]) || !std::isfinite(k[1]) || !std::isfinite(k[2]) || !std::isfinite(k[3]) ||
        k[0] <= 0. || k[1] <= 0.) return -1;
    for (int i = 0; i < 9; ++i) if (!std::isfinite(r0[i])) return -1;
    if (!finite3(t)) return -1;

    double centre[3] = {};
    for (int i = 0; i < n; ++i) {
        if (!finite3(local+3*i) || !std::isfinite(image[2*i]) || !std::isfinite(image[2*i+1])) return -1;
        centre[0] += local[3*i]; centre[1] += local[3*i+1]; centre[2] += local[3*i+2];
    }
    centre[0] /= n; centre[1] /= n; centre[2] /= n;
    double rc[3],tcp0[3];
    matvec(r0,centre,rc);
    tcp0[0] = rc[0]+t[0]; tcp0[1] = rc[1]+t[1]; tcp0[2] = rc[2]+t[2];

    static constexpr double SCALE[6] = {.04,.04,.04,.002,.002,.002};
    static constexpr double LO[6] = {-.65,-.65,-.65,-.006,-.006,-.006};
    static constexpr double HI[6] = {.65,.65,.65,.006,.006,.006};
    double x[6] = {};
    int evaluations = 0;
    Evaluation cur = evaluate_pose(local,image,n,k,r0,t,centre,tcp0,x);
    ++evaluations;
    if (!cur.valid) return 0;

    double lambda = 1e-3;
    for (int iter = 0; iter < 120 && evaluations < 120; ++iter) {
        const int rows = 2*n;
        double gs[6] = {},hs[6][6] = {};
        for (int row = 0; row < rows; ++row) {
            const double r = cur.residual[row];
            const double gw = r/std::sqrt(1.+r*r);
            const double hw = 1./std::sqrt(1.+r*r);
            for (int c = 0; c < 6; ++c) {
                const double js = cur.jacobian[row*6+c]*SCALE[c];
                gs[c] += js*gw;
                for (int d = c; d < 6; ++d) hs[c][d] += js*(cur.jacobian[row*6+d]*SCALE[d])*hw;
            }
        }
        for (int c = 0; c < 6; ++c) for (int d = 0; d < c; ++d) hs[c][d] = hs[d][c];
        double ginfinity = 0.;
        for (int c = 0; c < 6; ++c) ginfinity = std::max(ginfinity,std::abs(gs[c]));
        if (ginfinity <= 1e-9 || boundary_stationary(x,gs)) {
            double dr[9],rj[9],a[9];
            rotation_map(x,dr,rj); matmul(dr,r0,a);
            for (int i = 0; i < 9; ++i) out_A[i] = a[i];
            double ac[3]; matvec(a,centre,ac);
            out_b[0] = tcp0[0]+x[3]-ac[0]; out_b[1] = tcp0[1]+x[4]-ac[1]; out_b[2] = tcp0[2]+x[5]-ac[2];
            return 1;
        }

        bool accepted = false;
        for (int attempt = 0; attempt < 12 && evaluations < 120; ++attempt) {
            double damped[6][6],rhs[6],du[6] = {};
            for (int i = 0; i < 6; ++i) {
                rhs[i] = -gs[i];
                for (int j = 0; j < 6; ++j) damped[i][j] = hs[i][j];
                damped[i][i] += lambda*std::max(hs[i][i],1e-12);
            }
            for (int i = 0; i < 6; ++i) {
                const bool fixed = (x[i]<=LO[i]+1e-13 && gs[i]>0.) || (x[i]>=HI[i]-1e-13 && gs[i]<0.);
                if (!fixed) continue;
                for (int j = 0; j < 6; ++j) damped[i][j] = damped[j][i] = 0.;
                damped[i][i] = 1.;
                rhs[i] = 0.;
            }
            if (!solve6(damped,rhs,du)) {
                lambda *= 10.;
                continue;
            }
            double trial[6],step[6];
            for (int i = 0; i < 6; ++i) {
                step[i] = SCALE[i]*du[i];
                trial[i] = x[i]+step[i];
                if (trial[i] < LO[i]) trial[i] = LO[i];
                if (trial[i] > HI[i]) trial[i] = HI[i];
                step[i] = trial[i]-x[i];
                du[i] = step[i]/SCALE[i];
            }
            double stepinf = 0.;
            for (int i = 0; i < 6; ++i) stepinf = std::max(stepinf,std::abs(step[i]/SCALE[i]));
            if (!(stepinf > 0.)) {
                if (boundary_stationary(x,gs)) {
                    double dr[9],rj[9],a[9];
                    rotation_map(x,dr,rj); matmul(dr,r0,a);
                    for (int i = 0; i < 9; ++i) out_A[i] = a[i];
                    double ac[3]; matvec(a,centre,ac);
                    out_b[0] = tcp0[0]+x[3]-ac[0]; out_b[1] = tcp0[1]+x[4]-ac[1]; out_b[2] = tcp0[2]+x[5]-ac[2];
                    return 1;
                }
                return 0;
            }
            Evaluation next = evaluate_pose(local,image,n,k,r0,t,centre,tcp0,trial);
            ++evaluations;
            if (!next.valid || !std::isfinite(next.cost)) {
                lambda *= 10.;
                continue;
            }
            double predicted = 0.;
            for (int i = 0; i < 6; ++i) {
                predicted -= gs[i]*du[i];
                double hi = 0.;
                for (int j = 0; j < 6; ++j) hi += hs[i][j]*du[j];
                predicted -= .5*du[i]*hi;
            }
            const double actual = cur.cost-next.cost;
            const double ratio = predicted>0. ? actual/predicted : (actual>0. ? 1. : 0.);
            if (actual > 0. && ratio > 1e-4) {
                const double oldcost = cur.cost;
                for (int i = 0; i < 6; ++i) x[i] = trial[i];
                cur = std::move(next);
                accepted = true;
                lambda = std::max(1e-12,lambda*std::max(1./3.,1.-std::pow(2.*std::min(1.,ratio)-1.,3.)));
                const double ftol = 1e-10*std::max(1.,oldcost);
                if (stepinf <= 1e-9 || actual <= ftol) {
                    double dr[9],rj[9],a[9];
                    rotation_map(x,dr,rj); matmul(dr,r0,a);
                    for (int i = 0; i < 9; ++i) out_A[i] = a[i];
                    double ac[3]; matvec(a,centre,ac);
                    out_b[0] = tcp0[0]+x[3]-ac[0]; out_b[1] = tcp0[1]+x[4]-ac[1]; out_b[2] = tcp0[2]+x[5]-ac[2];
                    return 1;
                }
                break;
            }
            lambda *= 4.;
        }
        if (!accepted) return 0;
    }
    return 0;
}
