#include <algorithm>
#include <cmath>

// Pixel-centre coordinates. Perspective window depth is affine in inverse axial z.
extern "C" __declspec(dllexport) void draw_jaw(const double* uvz, const int* faces,
    int count, int w, int h, double factor, double* buffer) {
    for (int i=0; i<count; ++i) {
        const double *a=uvz+3*faces[3*i], *b=uvz+3*faces[3*i+1], *c=uvz+3*faces[3*i+2];
        if (!(a[2]>0 && b[2]>0 && c[2]>0)) continue;
        const double bx=b[0]-a[0], by=b[1]-a[1], cx=c[0]-a[0], cy=c[1]-a[1];
        const double det=bx*cy-by*cx;
        if (std::abs(det)<1e-9) continue;
        const int xl=static_cast<int>(std::ceil(std::clamp(std::min({a[0],b[0],c[0]}),0.,double(w)))),
                  xr=static_cast<int>(std::floor(std::clamp(std::max({a[0],b[0],c[0]}),-1.,double(w-1)))),
                  yl=static_cast<int>(std::ceil(std::clamp(std::min({a[1],b[1],c[1]}),0.,double(h)))),
                  yr=static_cast<int>(std::floor(std::clamp(std::max({a[1],b[1],c[1]}),-1.,double(h-1))));
        const double qb=b[2]-a[2], qc=c[2]-a[2];
        const double slope=std::max(std::abs((qb*cy-qc*by)/det),std::abs((qc*bx-qb*cx)/det));
        for (int y=yl;y<=yr;++y) for (int x=xl;x<=xr;++x) {
            const double dx=x-a[0], dy=y-a[1];
            const double s=(dx*cy-dy*cx)/det, t=(bx*dy-by*dx)/det;
            if (s<0 || t<0 || s+t>1) continue;
            const double q=a[2]+s*qb+t*qc-factor*slope;
            if (q>0) buffer[y*w+x]=std::min(buffer[y*w+x],1./q);
        }
    }
}
