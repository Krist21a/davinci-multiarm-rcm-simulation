#version 330
uniform sampler2D hdr, zbuf, surround, glass, travel;
// Exposure response, airborne vapour, wet fraction and downward travel.
uniform vec4 history;
uniform float last_level;
uniform vec2 size_px;
uniform float focal, exposure, phase, focus_mm;
uniform float distortion;
uniform bool fast;
in vec2 st;
layout(location=0) out vec4 rgb;
layout(location=1) out float z_m;

float mm(vec2 uv){return 1900./(380.-375.*texture(zbuf,uv).r);}
float lum(vec3 x){return dot(x,vec3(.27,.59,.14));}
float rnd(vec2 p){
    vec3 q=fract(p.xyx*vec3(.1031,.11369,.13787));
    q+=dot(q,q.yzx+19.19);
    return fract((q.x+q.y)*q.z);
}
vec3 filmic(vec3 x){return clamp(x*(2.51*x+.03)/(x*(2.43*x+.59)+.14),0.,1.);}
void main(){
    vec2 p=(st-.5)*vec2(2.,1.125);
    float r2=dot(p,p);
    vec2 at=.5+(st-.5)*(1.+distortion*(r2-1.34));
    float z=mm(at);
    z_m=z*.001;
    vec2 px=1./size_px;
    vec4 source=texture(hdr,at);
    vec3 col=source.rgb;
    if(fast){
        // Same axial depth and actual shaded field, no PSF, shutter
        // convolution, cosmetic glass, scatter, colour fringing or noise.
        vec3 signal=max(col,vec3(0.))*history.x*exposure;
        rgb=vec4(pow(filmic(signal),vec3(.454545)),1.);
        return;
    }
    float transmittance=smoothstep(.03,.95,source.a);
    vec2 aberration=p*r2*px*.61;
    col.r=mix(col.r,texture(hdr,at+aberration).r,.73);
    col.b=mix(col.b,texture(hdr,at-aberration).b,.73);
    vec3 a=texture(hdr,at+vec2(0.,1.)*px).rgb;
    vec3 b=texture(hdr,at-vec2(0.,1.)*px).rgb;
    vec3 c=texture(hdr,at+vec2(1.,0.)*px).rgb;
    vec3 d=texture(hdr,at-vec2(1.,0.)*px).rgb;
    vec3 soft=.25*(a+b+c+d);
    float edges=abs(lum(soft-col))/(.054+lum(col));
    col=mix(col,soft,.27+.27*smoothstep(.07,.52,edges));
    float seed=rnd(gl_FragCoord.xy);
    float shot=rnd(gl_FragCoord.xy+vec2(.613,1.37)*phase);
    vec2 dir=vec2(cos(seed*6.28),sin(seed*6.28));
    vec3 halo=vec3(0.);
    const int samples=10;
    const float inv=1./float(samples);
    vec3 diffuse=vec3(0.);
    float mass=0.;
    float occ=0.;
    float scale=focal/max(z,1.);
    // Project the entrance pupil onto the sensor. Work in output pixels
    // regardless of the internal supersampling rate. The depth ray stays put.
    float blur=min(5.6*size_px.x/1280.,1.32*focal*abs(1./z-1./focus_mm));
    blur*=.55+.45*transmittance;
    float width=(.16+.71*r2)*size_px.x/1280.+blur;
    // Short shutter, integrated in the existing aperture samples. Use only
    // motion between consecutive simulation steps and reject depth jumps.
    vec2 sweep=texture(travel,at).rg*size_px*.29;
    float distancePx=length(sweep);
    sweep*=min(1.,.0055*size_px.x/max(.0001,distancePx));
    float moving=smoothstep(.49,3.6,distancePx)*(.38+.62*transmittance);
    float accepted=0.;
    vec3 defocus=vec3(0.);
    for(int i=0;i<samples;i++){
        float q=(float(i)+.6)*inv;
        float radius=.19+q*q*9.;
        vec2 samp=at+px*dir*radius*scale;
        float dz=z-mm(samp);
        float shadow=smoothstep(.09,1.41,(dz-.046)/radius);
        occ+=shadow*(1.-smoothstep(.72,3.1,dz/(1.+radius)));
        float weight=exp(-.9*abs(dz)-.28*radius);
        vec3 sampleRGB=texture(hdr,samp).rgb;
        diffuse+=min(vec3(.89),sampleRGB)*weight;
        mass+=weight;
        // Reuse the near scatter taps for flare, with a much shorter tail.
        // The stop clips the radial part of an off-axis highlight. The
        // tangential skirt persists a little farther across the sensor.
        float axial=dot(p,dir);
        halo+=clamp(sampleRGB-.43,0.,4.2)*exp(-(.79+.31*axial*axial)*radius);
        vec2 aperture=dir-.22*p*dot(p,dir);
        float shutter=fract(float(i)*.3+.035*seed);
        float scan=.13*(.5-at.y);
        vec2 ray=at+px*(aperture*sqrt(q)*width+sweep*(shutter-.17+scan));
        float gap=mm(ray)-z;
        float keep=1.-.94*smoothstep(1.1,6.,abs(gap));
        keep*=1.-moving*.33*(2.*shutter-1.)*(2.*shutter-1.);
        defocus+=texture(hdr,ray).rgb*keep;
        accepted+=keep;
        dir=mat2(-.7374,.6755,-.6755,-.7374)*dir;
    }
    col=mix(col,defocus/accepted,clamp(.11+.38*r2+.29*blur*1280./size_px.x+.76*moving,0.,.97));
    // Lateral scattering is longer in red and stops at the depth boundary.
    float isTissue=smoothstep(.004,.07,col.r-col.b*.86);
    vec3 spread=(diffuse+col)/(mass+1.);
    col+=vec3(.28,.115,.046)*isTissue*(spread-min(vec3(.89),col));
    col*=exp(-vec3(1.36,1.96,2.16)*occ*transmittance*inv);
    // Finite entrance pupil halo and low-amplitude red backscatter.
    float meter=textureLod(surround,vec2(.5),last_level).a;
    // Log average of the actual illuminated field, excluding tools and smoke.
    float gain=clamp(exp2(.22*(-3.90-meter))*history.x,.74,1.28);
    vec3 stray=textureLod(surround,at,3.6).rgb;
    col+=(.256+.174*history.y)*halo*inv+vec3(.0014,.00055,.00095);
    col+=.015*stray;
    col=mix(col,soft,.14+.06*r2);
    col+=vec3(.029,.008,.003)*lum(col)*min(1.,occ*.17);
    if(history.z>.001){
        // Partial coverage of the entrance pupil. The central ray still
        // measures opaque depth. Only the scattered rays are refracted.
        vec2 coord=st-vec2(.19,1.)*history.w*(.55+.62*st.y);
        vec4 bead=texture(glass,clamp(coord,.002,.998));
        float wet=history.z;
        float cap=smoothstep(.065,.72,bead.z*(.52+wet))*wet;
        float rim=min(1.,length(bead.xy))*(.18+cap)*wet;
        vec2 shift=bead.xy*vec2(.023,.041)*(.36+.7*wet);
        vec2 q=clamp(at-shift,vec2(.002),vec2(.998));
        vec3 softRay=textureLod(surround,q,2.5).rgb;
        vec3 bend=mix(texture(hdr,q).rgb,softRay,.39+.34*cap);
        col=mix(col,bend,clamp(.72*cap+.35*rim,0.,.83));
        float reflection=pow(clamp(dot(bead.xy,vec2(-.53,-.85)),0.,1.),3.);
        col+=vec3(.18,.168,.151)*rim*(.16+.64*reflection);
        float fog=wet*bead.w+.13*history.y;
        col=mix(col,.95*stray+vec3(.069,.072,.077),.36*fog);
        col+=vec3(.0036,.004,.0047)*history.y;
    }
    col*=gain*exposure*vec3(1.013,.970,1.018)*max(.124,1.-.328*r2-.181*r2*r2);
    col*=.966+.027*dot(p,vec2(-.32,.86));
    vec3 enc=pow(filmic(col),vec3(.454545));
    enc+=.0062*(seed-.5)+(.007+.006*enc.g)*(shot-.5)+.004*(rnd(gl_FragCoord.yx)-.5);
    // The sensor clips the core of a specular before the shoulder.
    enc=mix(vec3(lum(enc)),enc,1.02);
    // Dark toe and a short, bright shoulder for the endoscope light guides.
    float signal=lum(enc);
    enc+=.117*smoothstep(.38,.875,signal)-.022*(1.-smoothstep(.09,.30,signal));
    enc+=.024*smoothstep(.59,1.32,lum(col));
    enc+=vec3(.003,.001,.011)*(1.-smoothstep(.06,.38,enc.g));
    enc=enc*.978+vec3(.011,.008,.009);
    rgb=vec4(enc,1.);
}
