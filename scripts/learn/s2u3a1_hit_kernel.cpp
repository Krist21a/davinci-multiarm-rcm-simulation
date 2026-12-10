#include <algorithm>
#include <cmath>

extern "C" __declspec(dllexport) void recover_hits(const double* uvq,const double* vertices,const int* faces,int nf,const int* xx,const int* yy,int np,int sign,double factor,double* best,double* side,double* zgeom,double* local){
 for(int i=0;i<nf;i++){
  const int ia=faces[3*i],ib=faces[3*i+1],ic=faces[3*i+2];const double *a=uvq+3*ia,*b=uvq+3*ib,*c=uvq+3*ic;
  if(!(a[2]>0&&b[2]>0&&c[2]>0))continue;
  const double xmin=std::min({a[0],b[0],c[0]}),xmax=std::max({a[0],b[0],c[0]}),ymin=std::min({a[1],b[1],c[1]}),ymax=std::max({a[1],b[1],c[1]});
  const double bx=b[0]-a[0],by=b[1]-a[1],cx=c[0]-a[0],cy=c[1]-a[1],det=bx*cy-by*cx;if(std::abs(det)<=1e-9)continue;
  const double qb=b[2]-a[2],qc=c[2]-a[2],slope=std::max(std::abs((qb*cy-qc*by)/det),std::abs((qc*bx-qb*cx)/det));
  for(int j=0;j<np;j++){
   const double x=xx[j],y=yy[j];if(x<xmin||x>xmax||y<ymin||y>ymax)continue;
   const double dx=x-a[0],dy=y-a[1],u=(dx*cy-dy*cx)/det,v=(bx*dy-by*dx)/det;if(u<0||v<0||u+v>1)continue;
   const double q0=a[2]+u*qb+v*qc,qobs=q0-factor*slope;if(!(qobs>0))continue;const double z=1./qobs;if(!(z<best[j]))continue;
   best[j]=z;side[j]=sign;zgeom[j]=1./q0;const double wa=(1-u-v)*a[2]/q0,wb=u*b[2]/q0,wc=v*c[2]/q0;
   for(int k=0;k<3;k++)local[3*j+k]=wa*vertices[3*ia+k]+wb*vertices[3*ib+k]+wc*vertices[3*ic+k];
  }
 }
}
