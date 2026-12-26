#version 330
in vec3 in_pos;
in vec3 in_n;
in vec2 in_uv;
in vec4 in_mat;
uniform mat4 parts[16],viewproj,sun;
uniform sampler2D wall_pos,wall_n,strands;
uniform sampler2D bed_state,wall_state,fracture;
uniform sampler2D layers;
uniform sampler2D insertion;
uniform vec4 bounds;
#ifndef SHADOW
uniform bool quick;
uniform mat4 previous_vp,prior_parts[16];
uniform sampler2D prior_wall,prior_bed;
noperspective out vec2 travelUV;
#endif
out vec4 wallLayer;
uniform float lift;
out float compressed;
out vec3 conditioning;
out vec3 tether;
out vec3 toolCoord, grindAxis;
vec2 bed(vec2 xy){
    return textureLod(bed_state,.5+xy.yx*(2./161.),0.).rg;
}
out vec3 pos,n0;
out vec4 shadow,mat;
out vec2 uv;
// Shared centreline for the parent fibre and both ends of a lateral tie.
vec3 centreline(vec3 root, vec3 span, float x, float u, float gather, float seed,
                float tension, float material, float folded, float d, float kick,
                float singe, bool upper, bool fibre){
    float rand=fract(17.17*seed);
    float bow=sin(3.14159265*u);
    float wave=sin(40.*x+1.7*u+1.12*gather);
    vec3 wiggle=vec3(.20*wave+.064*sin(106.*x-3.*u),.12*wave,.19+.15*cos(47.*x+u));
    float lateral=sin(19.*x+2.*u+sin(17.*x))+.64*sin(59.*x-2.*u);
    float slack=(1.-.84*tension)*(1.-folded);
    // Narrow collagen fans twist into common insertions. The two half
    // spans stop sharing a path once their attachment fails.
    float sector=x*12.+.37*sin(26.*x)+.19*material;
    float fan=sin(6.283*sector+1.2*u+1.74*material);
    float neck=sin(3.141593*u);
    float split=.67*fan+.46*sin(22.*x+8.*u+2.*material);
    float curlPhase=18.*x+6.*material;
    float spanWidth=clamp(length(span)*.067,.31,1.42);
    vec3 mid=root+u*span+bow*slack*(wiggle+vec3(.74*lateral,.36*wave,.38*sin(28.*x+u)));
    float curl=2.*d*folded;
    mid+=d*kick*vec3(.86*fan,.54*wave,upper?1.27:-1.27);
    mid+=curl*curl*vec3(.48*sin(11.*d+7.*material+rand),.36*cos(7.*d+3.*rand),-.62*rand);
    float tangle=sin(3.14159265*u);
    vec3 shear=vec3(.52*sin(4.77*material+6.8*u+seed),
                    .28*cos(8.8*u+material*5.),.24*sin(8.*u+seed));
    mid+=tangle*(1.-.88*tension)*shear*(1.-folded);
    mid+=neck*spanWidth*(.84-.65*tension)*(1.-folded)*
            vec3(1.62*split,.73*fan+.29*sin(8.*u+curlPhase),.91*cos(curlPhase+5.*u));
    mid+=curl*vec3(.74*material,.66*sin(9.*d+curlPhase),-.53*rand);
    mid+=singe*curl*vec3(.68*sin(16.*d+curlPhase),-.41*fan,.42*cos(19.*d+curlPhase));
    mid+=folded*d*vec3(.46*wave,.68*sin(9.*d+x*45.),.51*cos(7.*d+x*46.));
    // Convergent tracts share both end points with the mechanics.
    // Tension straightens the centre, free edges retain the local lay.
    float fork=sin(3.141593*u)*(.78-.44*tension);
    float sway=sin(6.28*u+6.8*material+1.76*gather);
    float fascicle=gather*(.92+.33*sway)+.29*material*sway;
    mid+=fork*vec3(fascicle,.62*gather+.21*sway,.46*abs(gather)*sway);
    if(fibre)
        mid+=bow*(.11+.89*slack)*vec3(1.12*seed+.23*sin(7.*u+seed),.78*seed,.81*(rand-.34));
    return mid;
}
vec3 pinched(vec3 p, vec3 root, vec3 span, int ix, float u, float age){
    vec4 bend=texelFetch(fracture,ivec2(ix,4),0);
    if(bend.w<=0.)return p;
    float w=clamp(min(u/bend.w,(1.-u)/(1.-bend.w)),0.,1.);
    float keep=exp(-.27*max(0.,age-1.));
    // Retain a finite filament width and brighten a gathered wet fold.
    return mix(p,root+u*span,.90*w*w*w*keep)+w*keep*bend.xyz;
}
vec3 junction(vec3 root, int ix, float u){
    root.z+=bed(root.xy).r;
    vec3 span=texelFetch(strands,ivec2(ix,0),0).xyz-root;
    vec4 crack=texelFetch(fracture,ivec2(ix,0),0);
    vec2 lay=texelFetch(fracture,ivec2(ix,3),0).xy;
    vec3 p=centreline(root,span,float(ix/8)/135.,u,lay.x,lay.y,smoothstep(.025,.115,crack.z),
                      crack.w,0.,0.,0.,0.,false,true);
    return pinched(p,root,span,ix,u,0.);
}
// Continuously wrapped 420179 insulation. Adjacent cylinders meet on
// the bisector of their actual FK axes. The same map drives shutter and Z.
vec3 sleeve(mat4 shaft, mat4 link, mat4 jaw, vec3 p, out mat3 frame) {
    mat3 roll=mat3(shaft), mid=mat3(link[2].xyz,link[0].xyz,link[1].xyz), tip=mat3(jaw);
    vec3 corner=mid[1];
    float lengthMM=length(jaw[3].xyz-shaft[3].xyz);
    frame=p.y<0. ? roll : (p.y<=lengthMM ? mid : tip);
    vec3 r=frame*vec3(p.x,0.,p.z);
    float c0=1.+dot(roll[1],corner), c1=1.+dot(tip[1],corner);
    if(p.y<0.) {
        float s=p.y-(1.+p.y/6.8)*dot(r,corner)/c0;
        return shaft[3].xyz+roll[1]*s+r;
    }
    if(p.y<=lengthMM) {
        float s=p.y-mix(dot(r,roll[1])/c0,dot(r,tip[1])/c1,p.y/lengthMM);
        return shaft[3].xyz+corner*s+r;
    }
    float t=p.y-lengthMM;
    float shift=-dot(r,corner)/c1;
    // Leave space at maximum deflection without reversing the inside rim.
    float s=t+shift*(1.-t/max(2.22,abs(shift)+.75));
    return jaw[3].xyz+tip[1]*s+r;
}
void main(){
    int id=int(in_mat.x+.5);
    pos=in_pos;
    mat=in_mat;
    uv=in_uv;
    n0=in_n;
    compressed=0.;
    conditioning=vec3(0.);
    wallLayer=vec4(0.,0.,1.,0.);
    toolCoord=in_pos;
    grindAxis=normalize(vec3(.88,-.44,-.22));
    tether=vec3(0.);
    if(id==0||id==7){
        vec2 state=bed(pos.xy);
        pos.z+=state.r;
        vec2 sx=vec2(.5,0.);
        vec2 slope=vec2(bed(pos.xy+sx).r-bed(pos.xy-sx).r,bed(pos.xy+sx.yx).r-bed(pos.xy-sx.yx).r);
        n0=normalize(n0-vec3(slope*n0.z,0.));
        compressed=state.g;
        conditioning.yz=textureLod(bed_state,.5+pos.yx*(2./161.),0.).ba;
        if(id==7){
            vec4 strip=textureLod(insertion,(pos.xy-bounds.xy)/bounds.zw,0.);
            float opened=strip.r*strip.g;
            // Short remnants curl away and dry back at their own insertion.
            if(in_mat.z>=2.){
                pos.z-=.89*opened*(in_mat.z-2.);
                mat.w*=1.-.96*opened;
                n0=normalize(mix(n0,vec3(0.,0.,1.),.31*opened));
            }else{
                pos.z+=opened*(.22+.21*in_mat.z)*in_mat.w;
                mat.w*=.56+.81*opened;
            }
        }
    }else if(id==1){
        ivec2 q=ivec2(in_uv.yx*vec2(158.,224.)+.5);
        pos=texelFetch(wall_pos,q,0).xyz;
        n0=texelFetch(wall_n,q,0).xyz;
        vec4 state=texelFetch(wall_state,q,0);
        wallLayer=texelFetch(layers,q,0);
        compressed=state.x;
        conditioning=state.yzw;
    }else if(id==19){
        // Rebuilt exterior, rolled cut edge and recessed inner lining.
        // Positions already follow the moving material edge intersections.
        vec2 q=(in_uv.yx*vec2(158.,224.)+.5)/vec2(159.,225.);
        vec4 state=textureLod(wall_state,q,0.);
        wallLayer=textureLod(layers,q,0.);
        compressed=state.x;
        conditioning=state.yzw;
        mat.x=1.;
        mat.w=1.;
        tether.y=in_mat.w;
    }else if(id==12){
        mat3 frame;
        pos=sleeve(parts[15],parts[6],parts[7],in_pos,frame);
        n0=frame*in_n;
        grindAxis=frame[1];
    }else if(id>=10&&id!=13){
        mat4 tr=parts[int(in_mat.z+.5)];
        pos=(tr*vec4(pos,1.)).xyz;
        n0=mat3(tr)*n0;
        grindAxis=id==11?tr[2].xyz:tr[1].xyz;
    }else if(id==9 && in_mat.y<0.){
        int ix=int(in_mat.z-1.5);
        vec3 link=texelFetch(fracture,ivec2(ix,2),0).xyz;
        if(link.z<0.){
            gl_Position=vec4(2.,2.,2.,1.);
            return;
        }
        vec3 a=junction(in_pos,ix,link.x);
        vec3 b=junction(in_n,ix+8,link.y);
        float t=in_uv.y;
        float phase=float(ix)*1.371;
        float bow=sin(3.141593*t);
        vec3 dir=normalize(b-a+vec3(0.,.0001,0.));
        vec3 side=normalize(cross(dir,abs(dir.z)<.94?vec3(0.,0.,1.):vec3(1.,0.,0.)));
        pos=mix(a,b,t)+bow*(1.-link.z)*vec3(.18*sin(phase+t*4.),.13*cos(phase-t*5.),-.19);
        pos+=in_uv.x*(.019+.009*sin(phase))*(1.-.5*bow)*side;
        n0=cross(side,dir);
        mat.y=.93;
        mat.z=.46*sin(phase);
        mat.w*=.72+.34*link.z+.33*(1.-bow);
        tether=vec3(mix(in_pos.xy,in_n.xy,t),mix(link.x,link.y,t));
        uv=vec2((float(ix/8)+t)/135.,.61*tether.z);
    }else if((id==8||id==9)&&in_mat.z>=2.){
        int ix=int(in_mat.z-1.5);
        vec4 data=texelFetch(strands,ivec2(ix,0),0);
        float folded=abs(data.w), t=uv.y;
        bool upper=t>0.5;
        float d=upper?1.-t:t;
        float rand=fract(17.17*in_n.x);
        vec4 crack=texelFetch(fracture,ivec2(ix,0),0);
        float at=crack.x<0.?.5:crack.x;
        float material=crack.w;
        if(id==8){
            // A lamina varies across a tract, not independently per vertex.
            float row=float(ix%8);
            material=.53+.26*sin(28.*uv.x+row*.91)+.12*cos(83.*uv.x+row);
            rand=.39+.26*cos(87.4*uv.x+row)+.17*sin(109.*uv.x-1.63*row);
        }
        float fatigue=crack.y;
        float tension=smoothstep(.025,.115,crack.z);
        if(id==8){
            int other=int(in_mat.y-1.5);
            float neighbour=abs(texelFetch(strands,ivec2(other,0),0).w);
            if((neighbour>0.)!=(folded>0.)){
                gl_Position=vec4(2.,2.,2.,1.);
                return;
            }
            mat.y=.91;
        }
        float stump=clamp(.28+.17*material+.22*rand+.063*sin(41.*uv.x),.085,.66);
        // Shortening and twist follow the measured break position. Only
        // powered contacts have a positive clock on a separated strand.
        float singe=smoothstep(.01,.99,data.w);
        stump*=1.-.43*singe;
        vec4 detached=texelFetch(fracture,ivec2(ix,1),0);
        float age=detached.w;
        // A taut strand recoils earlier. Neighbours with a common lay
        // separate in small groups and settle at their own attachments.
        float rate=.235+.29*tension+.064*clamp(in_n.y,-1.,1.);
        float recoil=1.-exp(-rate*age);
        float kick=exp(-.25*age)*sin(age*(.77+.23*tension))*(.26+.74*tension);
        float local=2.*d*(upper?1.-at:at)*mix(1.,stump,recoil);
        float u=upper?1.-local:local;
        tether=vec3(pos.xy,upper&&folded>0.?1.:u);
        mat.w*=1.-.36*fatigue;
        pos.z+=bed(pos.xy).r;
        vec3 span=data.xyz-pos;
        if(age>0.){
            span=detached.xyz;
            if(upper)pos=data.xyz-span;
        }
        vec3 mid=centreline(pos,span,uv.x,u,in_n.y,in_n.x,tension,material,folded,d,kick,singe,upper,id==9);
        float gather=in_n.y;
        float wave=sin(40.*uv.x+1.7*u+1.12*gather);
        float neck=sin(3.141593*u);
        float curl=2.*d*folded;
        float curlPhase=18.*uv.x+6.*material;
        conditioning.yz=vec2(4.*singe*(1.-singe),singe)*smoothstep(.20,.49,d);
        if(id==9) {
            // The severed tip turns back as the two cut surfaces separate.
            float tip=curl*curl*curl*recoil;
            mid+=tip*(1.-singe)*vec3(.32*cos(curlPhase+22.*d),.21*sin(17.*d+rand),-.28*rand);
            float width=(1.18-.53*abs(gather))*(.68+.44*sin(9.*u+curlPhase)+.69*(1.-neck))*(1.-.82*curl);
            mid+=in_n.z*(1.-.31*tension)*width*vec3(1.,.19*wave,.17);
            n0=normalize(vec3(0.,-span.z,span.y)+vec3(.16*wave,0.,0.));
        }else{
            float bow=neck;
            float slack=(1.-.84*tension)*(1.-folded);
            float fan=sin(6.283*(uv.x*12.+.37*sin(26.*uv.x)+.19*material)+1.2*u+1.74*material);
            float split=.67*fan+.46*sin(22.*uv.x+8.*u+2.*material);
            mid+=bow*slack*vec3(.14*sin(21.*uv.x),-.58,.66+.45*sin(38.*uv.x+u));
            n0=normalize(vec3(.32*wave,-span.z,span.y)+
                         vec3(3.4*fan,1.6*split,2.8*cos(8.*u+curlPhase)));
        }
        pos=pinched(mid,pos,span,ix,u,age);
        mat.z=in_n.x;
        mat.w*=mix(.57,1.06,smoothstep(7.,16.,length(span)))*(.89+.25*material);
        mat.w*=1.-.48*curl;
        float group=.54+.46*cos(104.*uv.x+3.*sin(29.*uv.x)+3.3*material+4.*u);
        mat.w*=id==8?.56+.97*group:.19+.91*group*group;
        mat.w*=mix(1.46,.68,tension);
        mat.w*=mix(.61,1.47,1.-smoothstep(.05,1.43,abs(gather)));
        mat.w*=1.+.64*singe+.33*fatigue;
        vec4 bend=texelFetch(fracture,ivec2(ix,4),0);
        if(bend.w>0.){
            float gatherWeight=exp(-9.*abs(u-bend.w)-.42*age)*smoothstep(.025,.78,length(bend.xyz));
            mat.w*=1.+gatherWeight*(id==8?.64:1.35);
        }
        if(id==8)mat.w*=1.-smoothstep(.31,.90,fract(2.7*material+rand))*.54;
        if(data.w>0. && d>.29+.13*rand)mat.z=-3.-d*folded;
        compressed=folded;
        uv=vec2(in_uv.x*.91+in_n.x*(id==8?.001:.017),u*.61+.096*material);
    }
    shadow=sun*vec4(pos,1.);
#ifdef SHADOW
    gl_Position=shadow;
#else
    gl_Position=viewproj*vec4(pos,1.);
    if(quick){
        if(id==1)tether.x=texelFetch(prior_wall,ivec2(in_uv.yx*vec2(158.,224.)+.5),0).w;
        travelUV=vec2(0.);
        gl_Position.z+=lift*.00000001;
        return;
    }
    vec3 old=pos;
    if(id==1){
        ivec2 q=ivec2(in_uv.yx*vec2(158.,224.)+.5);
        vec4 history=texelFetch(prior_wall,q,0);
        old=history.xyz;
        tether.x=history.w;
    }else if(id==19){
        vec2 q=(in_uv.yx*vec2(158.,224.)+.5)/vec2(159.,225.);
        old+=textureLod(prior_wall,q,0.).xyz-textureLod(wall_pos,q,0.).xyz;
    }else if(id==0){
        old.z=in_pos.z+textureLod(prior_bed,.5+pos.yx*(2./161.),0.).r;
    }else if(id==12){
        mat3 frame;
        old=sleeve(prior_parts[15],prior_parts[6],prior_parts[7],in_pos,frame);
    }else if(id>=10&&id!=13&&id!=16){
        old=(prior_parts[int(in_mat.z+.5)]*vec4(in_pos,1.)).xyz;
    }
    vec4 prev=previous_vp*vec4(old,1.);
    travelUV=.5*(prev.xy/max(5.,prev.w)-gl_Position.xy/max(5.,gl_Position.w));
#endif
    gl_Position.z+=lift*.00000001;
}
