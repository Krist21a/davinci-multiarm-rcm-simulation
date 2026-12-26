#version 330
uniform vec3 eye, lamp;
uniform sampler2D micro, sac_layer, liver_layer;
uniform bool spilled;
uniform bool quick;
uniform sampler2D surround,collagen,residue;
uniform sampler2D capsule,insertion,backing,stroma;
uniform vec4 bounds;
in vec3 conditioning;
in vec4 wallLayer;
uniform vec2 pixel;
uniform vec3 cam_x,cam_y;
in vec3 toolCoord, grindAxis;
in float compressed;
in vec3 tether;
uniform sampler2D pattern, capillary, slopes;
uniform sampler2DShadow shadow_map;
in vec3 pos,n0;
in vec4 shadow,mat;
in vec2 uv;
noperspective in vec2 travelUV;
layout(location=0) out vec4 beauty;
layout(location=1) out vec2 movement;

float sat(float x){return clamp(x,0.,1.);}
float sq(float x){return x*x;}
// Quadratic B-spline reconstruction before taking screen derivatives. The
// optical normal stays continuous across half-millimetre film cells.
vec4 bedFilm(vec2 at){
    vec2 ix=at*161.;
    vec2 f=fract(ix);
    vec2 c=(floor(ix)+.5)/161.;
    vec2 right=.5*f*f;
    vec2 lo=c-.5*(1.-f)*(1.-f)/((1.-right)*161.);
    vec2 hi=c+1./161.;
    return mix(mix(texture(liver_layer,lo),texture(liver_layer,vec2(hi.x,lo.y)),right.x),
               mix(texture(liver_layer,vec2(lo.x,hi.y)),texture(liver_layer,hi),right.x),right.y);
}
float sheen(float nh, float width){
    float r2=width*width;
    return sq(r2/(1.000003+(r2-1.)*nh*nh));
}
float vis(vec3 n,vec3 l) {
    vec3 at=.5*(shadow.xyz/shadow.w+1.);
    float bias=(.064+.27*(1.-abs(dot(n,l))))*5./sq(shadow.w);
    at.z-=bias;
    vec2 tx=1./vec2(textureSize(shadow_map,0));
    float v=0.;
    vec2 dir=vec2(.2,.13);
    int count=quick?3:9;
    for(int i=0;i<count;i++){
        v+=texture(shadow_map,at+vec3(dir*sqrt(float(i)+.3)*tx*(quick?5.8:6.75),0.));
        dir=mat2(-.7374,.6755,-.6755,-.7374)*dir;
    }
    return v/float(count);
}
vec3 tissueNormal(vec3 n,vec2 slope) {
    vec3 dx=dFdx(pos),dy=dFdy(pos);
    vec2 a=dFdx(uv),b=dFdy(uv);
    vec3 t=dx*b.y-dy*a.y, s=dy*a.x-dx*b.x;
    float flip=sign(a.x*b.y-a.y*b.x);
    t/=max(length(t),1.e-9);
    s/=max(length(s),1.e-9);
    return normalize(n-flip*(t*slope.x+s*slope.y));
}
// Invert the current tangent metric to locate a deeper sample on the
// deformed wall. The denominator stays finite at poles and silhouettes.
vec2 subsurfaceUV(vec3 n,vec3 v,float distanceMM){
    vec3 a=dFdx(pos), b=dFdy(pos);
    vec3 ra=cross(b,n), rb=cross(n,a);
    float det=dot(a,ra);
    vec2 duv=dFdx(uv)*dot(v,ra)+dFdy(uv)*dot(v,rb);
    vec2 shift=-distanceMM*duv*sign(det)/max(abs(det),.000001);
    return uv+shift*min(1.,.008/max(.00001,length(shift)));
}
// Elliptic highlight in the local grinding frame. The two roughnesses
// set the apparent length and width of the scope reflection.
float brushedLobe(vec3 h,vec3 n,vec3 t,vec3 b,float along,float across){
    float nh=sat(dot(n,h));
    float denom=sq(dot(t,h)/along)+sq(dot(b,h)/across)+nh*nh;
    return nh*nh/max(.001,denom*denom);
}
vec3 metal(int id,vec3 n,vec3 v,vec3 l,vec4 f,float ao){
    vec3 axis=normalize(grindAxis);
    vec3 crossAxis=cross(n,axis);
    if(dot(crossAxis,crossAxis)<.00001)
        crossAxis=cross(n,abs(n.z)<.9?vec3(0,0,1):vec3(1,0,0));
    vec3 b=normalize(crossAxis), t=cross(b,n);
    vec3 h=normalize(l+v);
    vec2 screen=gl_FragCoord.xy*pixel;
    // Attachment-local machining marks remain fixed during roll and closure.
    vec2 mm=vec2(toolCoord.y,toolCoord.z+.39*toolCoord.x);
    if(id==11)mm=toolCoord.zx+.28*toolCoord.y;
    if(id==13)mm=vec2(15.*uv.x,1.95*uv.y);
    vec4 grain=texture(pattern,mm*vec2(.0051,.113));
    vec4 pits=texture(pattern,mm*.061);
    vec4 streak=texture(collagen,mm.yx*vec2(.092,.0064));
    float polish=smoothstep(.18,.85,.53*grain.g+.47*streak.g+.28*(pits.r-.5));
    float scratch=smoothstep(.62,.85,streak.g+.45*(grain.b-.5));
    float wear=.28*(pits.g-.5)+.25*(grain.g-.5)+.25*(streak.g-.5);
    float width=.74+.45*(1.-polish)+.37*scratch;
    float bevel=id==13?0.:mat.w;
    width*=1.-.37*bevel;
    n=normalize(n+b*(.049*wear+.038*(grain.b-.5))+.009*(pits.b-.5)*t);
    float nv=sat(dot(n,v)), nh=sat(dot(n,h));
    float fres=pow(1.-nv,4.);
    vec3 r=reflect(-v,n);
    vec2 tilt=vec2(dot(r,cam_x),dot(r,cam_y));
    vec2 probe=clamp(screen+tilt*.36,.012,.988);
    vec2 bend=vec2(dot(b,cam_x),dot(b,cam_y))*.038*width;
    vec3 field=.58*textureLod(surround,probe,1.8+width).rgb;
    field+=.21*(textureLod(surround,probe-bend,2.4).rgb+textureLod(surround,probe+bend,2.4).rgb);
    // A dark lens barrel and two off-centre light guides interrupt the warm
    // field at grazing incidence. Their orientation follows the ECM roll.
    float front=dot(r,v);
    float bands=tilt.y+.36*tilt.x+.013*wear;
    float slit=exp(-sq((bands+.28)/.071))+.68*exp(-sq((bands-.37)/.033));
    float barrel=smoothstep(.82,.962,front);
    vec3 white=vec3(1.01,.982,.943);
    float broad=brushedLobe(h,n,t,b,.136*width,.246*width);
    float narrow=brushedLobe(h,n,t,b,.033*width,.086*width);
    float spark=2.1*broad+10.3*narrow;
    vec3 env=mix(field,vec3(dot(field,vec3(.35,.48,.17))),.31);
    if(id==17){
        float path=(.76+.53*bevel+.16*wear)/max(.28,nv);
        vec2 shift=vec2(dot(n,cam_x),dot(n,cam_y))*path*.0019;
        vec4 under=texture(backing,screen-shift);
        // Reject displaced taps through nearer opaque surfaces.
        if(under.a+.24<1./gl_FragCoord.w)under=texture(backing,screen);
        vec3 tint=exp(-vec3(.14,.34,.61)*path);
        float fog=smoothstep(.35,.77,.68*pits.r+.32*f.g);
        float glint=4.8*sheen(nh,.064)+11.2*sheen(nh,.027);
        vec3 shell=vec3(.089,.041,.012)*(.29+.52*fog+.32*bevel);
        vec3 pass=tint*under.rgb*(.91-.32*fres);
        return pass+ao*(shell*(1.-tint)+(.059+.38*fres)*env
            +white*(.17*fres+.33*glint+.046*slit+.017*scratch*nv+.056*bevel));
    }
    if(id==11||id==12||id==18){
        float gloss=id==11?.071:(id==12?.099:.118);
        vec3 dielectric=id==11?vec3(.006,.005,.006):vec3(.009,.009,.013);
        float collar=id==18?exp(-sq((toolCoord.y-8.52)/.108)):0.;
        float seam=id==18?exp(-sq((toolCoord.y-8.69)/.055)):0.;
        return ao*((1.+.52*wear)*dielectric+.036*field
            +white*(gloss*(.71*broad+1.58*narrow)+.011*slit+.043*fres+.016*seam))*(1.-.72*collar);
    }
    float ring=smoothstep(.63,.87,front)*(1.-barrel);
    float contour=exp(-sq((tilt.x-.17*tilt.y-.38)/.13));
    float cool=smoothstep(-.42,.51,front-.33*tilt.y);
    float guide=exp(-sq((bands-.032)/.095))+.66*exp(-sq((tilt.x+.53)/.059));
    float grey=.038+.034*cool+.032*tilt.x-.021*tilt.y;
    grey+=.151*slit+.076*contour+.189*ring+.094*fres;
    grey*=1.-.69*barrel;
    float reflectivity=id==13?.79:(id==15?1.04:.94);
    vec3 steel=grey*mix(vec3(.94,.78,.72),vec3(.91,.98,1.045),cool);
    steel+=env*(.39+.54*fres)*(1.-.85*barrel);
    steel*=1.-.54*guide;
    steel*=max(.25,1.+.89*wear+.13*(f.r-.5));
    steel+=white*(.065*scratch*(.37+.73*slit)+spark*(.59+.27*polish));
    steel+=bevel*(.029+.176*fres+.41*slit+.26*ring+.17*contour)*white;
    if(id==10 && int(mat.z+.5)==7){
        // Circular machining marks are confined to the two pivot end caps.
        float r=length(toolCoord.xy);
        float cap=smoothstep(4.21,4.24,abs(toolCoord.z))*(1.-smoothstep(.77,.81,r));
        float cut=exp(-sq((r-.59)/.055))+.73*exp(-sq(r/.145));
        float facet=exp(-sq((r-.704)/.059))+.49*exp(-sq((r-.501)/.037));
        float rings=sin(73.*r)*max(0.,1.-13.*fwidth(r));
        steel*=1.+cap*(.13*rings-.81*cut);
        steel+=cap*facet*white*(.041+.36*sat(.51+.82*toolCoord.x-.67*toolCoord.y));
    }
    if(id==14||id==15){
        // Edge grinding catches a thin, colder image of the fibre light.
        float flash=brushedLobe(h,n,t,b,.027,.29);
        steel+=vec3(.84,.94,1.07)*bevel*(.072+.44*slit+1.46*flash);
    }
    if(id==13){
        float edge=abs(cos(6.283185*uv.y));
        float rim=smoothstep(.54,.86,edge);
        float line=exp(-sq((edge-.51)/.11));
        steel=steel*(.78+.32*rim-.26*line)+white*(.029+.22*slit)*rim;
    }
    return steel*reflectivity*ao;
}
void main(){
    movement=travelUV;
    int id=int(mat.x+.5);
    if(id==16){
        vec2 line=abs(fract(uv/2.+.5)-.5)/fwidth(uv/2.);
        vec2 bounds=abs(uv)-vec2(6.,4.);
        float edge=max(bounds.x,bounds.y);
        vec3 base=mix(vec3(.006,.027,.046),vec3(.007,.099,.123),1.-step(0.,edge));
        base+=(1.-smoothstep(.18,1.,min(line.x,line.y)))*vec3(.014,.038,.047);
        base+=(1.-smoothstep(.025,.115,abs(edge)))*vec3(.093,.41,.31);
        beauty=vec4(length(uv)<.21?vec3(.97,.38,.015):base,1.);
        return;
    }
    vec3 v=normalize(eye-pos);
    vec3 l=normalize(lamp-pos);
    vec3 n=normalize(n0);
    if(dot(v,n)<0.)n=-n;
    float visibility=vis(n,l);
    vec2 sensor=(gl_FragCoord.xy*pixel-.5)*vec2(1.9,1.24);
    vec2 offset=sensor-vec2(.031,-.065);
    float rad=19150./max(2500.,dot(lamp-pos,lamp-pos));
    rad*=.61+.55*exp(-1.82*dot(offset,offset));
    float ao=mat.y, tone=mat.z, alpha=mat.w;
    vec4 f=texture(pattern,uv);
    vec4 g=texture(pattern,uv*2.61+vec2(.54,.72));
    vec4 b=texture(capillary,uv+.0038*(g.rg-.5)+.008*(f.rg-.5));
    vec4 fine=texture(capillary,uv*1.77+.0017*(f.gb-.5)+vec2(.137,.584));
    vec4 pert=texture(slopes,uv)-.5;
    if(id>=10){
        // Transmission through the two interfaces is approximated once.
        if(id==17&&dot(v,n0)<0.)discard;
        vec3 steel=metal(id,n,v,l,f,ao);
        if(id==17){
            beauty=vec4(steel,.88);
            return;
        }
        int slot=int(mat.z+.5);
        if(id==14 || id==15 || (id==10 && slot==7)) {
            vec2 coord=vec2((toolCoord.y-6.)*5.5,23.5+5.25*(toolCoord.z+.39*toolCoord.x));
            vec2 tap=(clamp(coord,vec2(0.),vec2(95.,47.))+vec2(.5,48.*float(slot)+.5))/vec2(96.,768.);
            vec4 film=texture(residue,tap);
            vec4 flakes=texture(collagen,.013*coord+.151*float(slot));
            vec4 swarf=texture(pattern,.022*coord+.29*flakes.rg);
            float breakup=.55+.85*flakes.g+.49*(swarf.r-.5);
            vec4 opacity=smoothstep(vec4(.054,.025,.025,.044),vec4(.67,.47,.43,.54),film*breakup);
            float spark=pow(sat(dot(n,normalize(l+v))),81.);
            vec3 smear=mix(vec3(.31,.139,.064),vec3(.72,.55,.37),flakes.r);
            steel=mix(steel,smear+.37*steel,.51*opacity.r);
            steel=mix(steel,vec3(.041,.013,.006)+.14*smear*flakes.g+.034*steel,.95*opacity.a);
            // Mobile blood and bile glaze the fixed protein/char. A changing
            // meniscus bends the reflection along the wet edge of the blade.
            float wetting=sat(opacity.b+opacity.g);
            vec3 tint=mix(vec3(.185,.002,.005),vec3(.173,.138,.006),
                          film.b/max(.001,film.b+film.g));
            steel=mix(steel,tint+.18*steel,.87*wetting);
            vec2 slope=vec2(dFdx(wetting),dFdy(wetting))/max(pixel.y*1180.,.36);
            vec3 edge=normalize(n+.23*(cam_x*(flakes.r-.5)+cam_y*(swarf.g-.5))
                                 -.69*(cam_x*slope.x+cam_y*slope.y));
            float bead=sheen(sat(dot(edge,normalize(l+v))),.049);
            float meniscus=sat(4.*length(slope));
            steel+=vec3(.63,.59,.51)*(spark*(.46*opacity.r+.68*wetting)+3.1*bead*wetting
                                      +meniscus*(.046+.46*spark+.91*bead));
        }
        beauty=vec4(steel*(.38+.62*visibility)*rad,1.);
        return;
    }
    vec2 tex=uv+.021*(f.rg-.5)+.0037*(g.gb-.5);
    vec4 layer=texture(micro,tex);
    vec4 cells=texture(micro,1.93*tex+.18);
    vec4 coat=texture(collagen,tex+vec2(.19,.39));
    vec4 marrow=texture(collagen,1.61*tex+.019*layer.rg);
    vec2 lobules=layer.ba-.5;
    float large=f.r-.5, mottling=f.g-.5, pores=f.b-.5;
    float vein=b.r,flush=b.b;
    float wet=.97, wrap=.28, rough=.067, relief=.155;
    float translucency=0., glaze=0.;
    vec3 color=vec3(.31,.066,.047);
    vec3 scatter=vec3(.96,.42,.26);
    if(id==0){
        color=mix(vec3(.049,.0069,.011),vec3(.159,.052,.063),
                    sat(.44+.77*large+.36*mottling-.31*tone+.12*pores));
        color*=.93+.108*cells.r+.068*(layer.r-.5);
        color+=vec3(.012,.006,.009)*smoothstep(.47,.87,layer.r+large*.5);
        color*=1.-vec3(.14,.23,.24)*(1.-smoothstep(.11,.58,cells.r));
        color*=1.+.11*pores+.081*(g.b-.5)+.13*(g.g-.5);
        color*=1.-.15*smoothstep(.68,.94,g.b);
        color*=1.-vec3(.064,.086,.087)*smoothstep(.49,.74,g.a+.18*g.b);
        color*=mix(vec3(.80,.66,.74),vec3(1.1,1.07,.98),sat(.58+large+.33*mottling+.33*(cells.r-.5)));
        vein=.58*vein+.35*fine.g; flush=.47*flush+.32*fine.a; wet=.85; relief=.122; rough=.049;
        // The capsule uses arc length around the rolled edge. Both sides
        // share the same material frame as the deforming bed.
        float arc=68.*uv.y-.18*pos.x;
        vec4 network=texture(capsule,.5+vec2(pos.x,arc)/120.);
        float plexus=network.r*(.62+.44*coat.r+.32*mottling);
        float septa=network.g-.5;
        float veil=smoothstep(.31,.85,.53*coat.r+.47*layer.r+.29*large+.33*septa);
        color*=vec3(2.94,3.04,2.49)*(1.+.24*septa+.16*(coat.r-.4)+.11*(marrow.g-.5));
        color=mix(color,vec3(.24,.093,.082),.28*veil);
        color*=exp(-plexus*vec3(.53,1.09,.88));
        vein=.44*vein+.42*plexus;
        flush=.34*flush+.18*plexus;
        lobules+=2.4*(network.ba-.5);
        wet=.48+.26*veil+.21*plexus;
        rough=.034+.014*(1.-veil);
        relief=.079;
        // Uneven clear coat over the shallow lobular network. Break up the
        // broad white strip without detaching the pattern from the capsule.
        float slick=smoothstep(.27,.78,coat.g+.29*large+.23*septa);
        wet*=.73+.47*slick;
        rough+=.009*(1.-slick);
        color*=1.+.33*(cells.r-.5)+.12*(g.r-.5);
        // The exposed plane is a union of real insertion fans. Each sample
        // tracks footprint, separated share, torn share and powered share.
        vec2 bedUV=(pos.xy-bounds.xy)/bounds.zw;
        vec4 root=texture(insertion,bedUV);
        float plate=root.r*smoothstep(-10.,-6.,arc);
        vec2 track=vec2(.047*pos.x-.0089*pos.y,.013*pos.y)+.019*f.gr+.012*layer.rg;
        vec4 tract=texture(collagen,track);
        vec4 lobule=texture(micro,track*vec2(.72,1.58)+.012*tract.rg);
        float fat=smoothstep(.31,.83,.74*lobule.r+.36*tract.r+.42*large+.27*mottling);
        float fibre=smoothstep(.16,.76,tract.g+.51*pores+.38*mottling+.3*(lobule.g-.5));
        float opened=smoothstep(.05,.96,root.g+root.g*(1.-root.g)*(.97*pores+.61*septa));
        float torn=root.b;
        float sealed=root.a*smoothstep(.3,.92,tract.g+.39*septa+.31*large);
        float intact=plate*(1.-opened);
        vec3 lipid=mix(vec3(.34,.133,.061),vec3(.69,.404,.174),.35+.56*lobule.r);
        vec3 veilColor=mix(vec3(.317,.102,.079),vec3(.575,.358,.285),fibre);
        color=mix(color,mix(veilColor,lipid,fat),intact*(.71+.29*fat));
        // Uneven wet stroma and short pale remnants. Liquid is applied
        // separately from the transported film, never inferred from colour.
        float fringe=smoothstep(.36,.84,.71*tract.g+.49*lobule.r+.43*mottling+.29*pores);
        vec3 raw=mix(vec3(.203,.036,.024),vec3(.464,.158,.104),.16+.66*lobule.g+.34*large);
        raw=mix(raw,vec3(.631,.427,.321),fringe*(.31+.62*fibre)*(1.-.78*torn));
        raw=mix(raw,vec3(.46,.284,.171),.53*sealed);
        raw*=1.-vec3(.13,.38,.29)*torn;
        raw*=.85+.23*tract.g+.31*septa+.28*pores;
        color=mix(color,raw,plate*opened);
        lobules+=plate*(1.19*(lobule.ba-.5)+1.46*(tract.ba-.5));
        vein=vein*(1.-.69*plate)+.67*plate*fine.r;
        flush*=1.-.67*plate;
        relief+=plate*(.084+.109*opened+.065*torn);
        rough+=plate*(.017+.014*fringe+.029*sealed);
        wet+=plate*(.37*opened+.11*fibre-.29*sealed);
        // The new plane exposes small lobules, the branching vascular
        // bed underneath, and patches of disrupted connective tissue.
        vec4 detail=texture(stroma,bedUV);
        float island=smoothstep(.058,.553,detail.g+.044*mottling);
        float partition=smoothstep(.28,.79,tract.r+.21*mottling+.18*large);
        float surface=plate*opened;
        float perfused=detail.r*plate*(.37+.63*opened)*(1.-.81*sealed);
        vec3 pad=mix(vec3(.455,.197,.081),vec3(.815,.536,.248),sat(.32+.64*lobule.g+.32*pores));
        vec3 wound=mix(vec3(.148,.021,.019),vec3(.531,.205,.136),sat(.37+.52*partition+.47*mottling));
        wound=mix(wound,vec3(.645,.405,.326),fringe*.58*(1.-torn));
        wound=mix(wound,pad,island*(1.-.63*sealed));
        color=mix(color,wound,surface*(.58+.23*partition));
        color*=exp(-perfused*vec3(.61,2.4,1.89));
        vein+=.76*perfused;
        lobules+=(detail.ba-.5)*plate*(.59+2.26*opened);
        wet+=surface*(.35+.33*partition-.49*sealed);
        rough+=.014*surface*island;
    } else if(id==1){
        float olive=sat(.31+.42*tone+.23*large+.16*mottling+.066*pores);
        color=mix(vec3(.128,.161,.132),vec3(.409,.311,.171),olive);
        float serosa=sat(.21+.49*tone+.23*large+.23*(g.r-.5)+.17*mottling+.062*pores);
        color=mix(color,vec3(.54,.304,.218),.78*serosa);
        color+=vec3(.031,.036,.049)*smoothstep(.24,.97,uv.x);
        color=mix(color,vec3(.49,.411,.352),sat(.092+.26*large+.13*(g.r-.5)));
        color*=1.+.081*pores+.095*(g.g-.5)+.08*(g.r-.5);
        scatter=vec3(.83,.68,.34);
        vein=b.g*(.69+.46*mottling)+.61*fine.r; flush=b.a*.76+.56*fine.b;
        // Tangential bundles and a serosal layer partly covering the
        // darker, fluid-filled body. Avoid a uniform opaque green balloon.
        float side=abs(uv.y-.5);
        float margin=.72*smoothstep(.126,.252,side+.045*large+.021*mottling);
        float drape=smoothstep(.42,.86,.53*tone+.28*margin+.25+large+.29*(g.r-.5)+.23*mottling);
        float line=texture(micro,tex.yx*vec2(1.21,.47)+.04*f.rb).g;
        float cord=smoothstep(.25,.84,line+.38*mottling+.27*large);
        vec3 jade=mix(vec3(.056,.085,.066),vec3(.196,.257,.202),
                    sat(.48+.97*large+.4*mottling+.22*(layer.r-.5)));
        jade=mix(jade,vec3(.106,.141,.167),.43*smoothstep(.27,.67,g.r+.51*mottling));
        color=mix(color,jade,.81*(1.-sat(.68*tone+.24*margin+.48*large)));
        color=mix(color,vec3(.56,.295,.19),drape*(.42+.21*cord));
        color+=vec3(.091,.072,.064)*margin*cord;
        color+=vec3(.019,.013,.015)*(line-.5);
        color=mix(color,vec3(.54,.357,.196),.50*margin*smoothstep(.35,.84,layer.r+.68*large+.34*mottling));
        vein=(.80*vein+.16*fine.g)*(.64+.46*layer.r-.36*drape);
        flush=.74*flush+.17*fine.a;
        float velvet=smoothstep(.3,.91,g.r+.36*large+.37*mottling+.17*pores);
        float pigment=smoothstep(.12,.98,layer.r-.22*pores+.31*(g.g-.5));
        color=mix(color,vec3(.37,.188,.144),.31*velvet);
        color=mix(color,vec3(.089,.126,.139),.24*pigment*(1.-serosa));
        vein*=.61+.34*velvet;
        flush*=.91;
        // Diffuse color of deeper contents is visible through a variably
        // opaque serosa with small superficial lipid islands.
        float wax=smoothstep(.36,.86,coat.r+.19*layer.g+.4*large+.12*margin);
        float shield=sat(.45*serosa+.49*margin+.31*drape+.56*wax);
        vec3 core=mix(vec3(.138,.097,.122),vec3(.09,.113,.107),
                      smoothstep(.42,.85,g.r+.52*large));
        core*=.96+.32*mottling+.17*pores;
        color=mix(.64*core+.36*color,vec3(.475,.209,.151),shield*.68);
        color+=vec3(.046,.021,.026)*velvet+.13*vec3(.7,.65,.79)*(line-.5);
        color=mix(color,vec3(.64,.427,.232),.51*wax*shield);
        color*=vec3(.83,.763,.867)*(1.+.16*(marrow.g-.5));
        color*=vec3(1.67,1.68,1.58);
        // Lipid islands share material coordinates with the actual raised
        // lobules. Fine vessels disappear underneath their thicker cores.
        float apron=smoothstep(.14,1.03,conditioning.x*(.63+.66*layer.r+.48*mottling+.21*pores));
        float septum=smoothstep(.20,.83,coat.r+.37*marrow.r+.24*large);
        vec3 lobule=mix(vec3(.383,.124,.047),vec3(.76,.492,.266),.46*septum+.44*layer.r);
        color=mix(color,lobule,.83*apron);
        color+=vec3(.033,.018,.011)*apron*large;
        lobules*=1.+1.39*apron;
        vein*=(1.11+.42*velvet)*(1.-.69*apron);
        flush*=1.-.64*apron;
        // An optically thin outer layer, branching vessels beneath it,
        // and attenuated light returning from the contents. Optical depth
        // varies with stretch, viewing angle and local fat coverage.
        float mucosa=smoothstep(.16,.86,.41*layer.r+.32*f.g+.27*coat.r+.44*large);
        float thickness=wallLayer.z*(.59+.69*shield+.41*apron+.24*mucosa);
        float optical=thickness*(1.+.49*sq(1.-sat(dot(n,v))));
        vec2 below=subsurfaceUV(n,v,.31*thickness);
        vec4 trunk=texture(capillary,below+.0038*(g.rg-.5)+.008*(f.rg-.5),.65);
        vec4 body=texture(pattern,below*1.23+.022*coat.rg);
        vec3 tau=exp(-optical*vec3(1.14,.89,.91));
        float window=(1.-.74*apron)*(1.-.67*margin)*(1.-.82*compressed);
        translucency=window*tau.g;
        vec3 lumen=mix(vec3(.051,.111,.106),vec3(.134,.173,.128),
                       sat(.63*body.r+.42*layer.r+.36*large));
        lumen*=.78+.36*body.g+.12*cord;
        color=mix(color,lumen,tau*window*.93);
        float arbor=sat(.93*trunk.g+.49*trunk.a);
        color*=exp(-arbor*translucency*vec3(.54,1.21,.97));
        color+=vec3(.026,.009,.004)*(1.-tau)*mucosa;
        vein=vein*.64+window*(.29*trunk.g+.12*fine.g);
        flush=flush*.64+window*(.21*trunk.a+.078*trunk.g);
        // Small venules under a translucent, striated outer sheath. Pale
        // lipid lobules interrupt the network and the underlying green tint.
        vec2 localUV=uv.yx*vec2(1.78,.61)+.014*layer.rg+.021*f.rb;
        vec4 silk=texture(collagen,localUV);
        vec4 twigs=texture(capillary,2.19*uv+.009*silk.rg+.38);
        float strands=smoothstep(.38,.83,silk.g+.28*(coat.g-.5)+.27*mottling);
        float fatEdge=apron*(1.-apron)*3.8;
        float veinlet=(.47*twigs.g+.38*twigs.r)*(.55+.67*strands)*(1.-.83*apron);
        vec3 waxy=mix(vec3(.431,.211,.109),vec3(.74,.503,.255),septum);
        color=mix(color,waxy,.52*fatEdge*strands);
        color=mix(color,vec3(.118,.161,.098),.42*window*(1.-strands));
        color+=(strands-.42)*vec3(.075,.059,.047)*(.42+.58*window);
        color*=exp(-veinlet*vec3(.59,1.57,1.22));
        float umber=smoothstep(.24,.84,body.r+.31*mottling+.37*(silk.r-.5));
        color=mix(color,vec3(.205,.12,.064),.31*umber*window);
        vein+=.84*veinlet;
        lobules+=(.67+.72*fatEdge)*(silk.ba-.5)+.62*(twigs.ba-.5)*veinlet;
        // Held teeth blanch the ridge. The relief fades before the
        // capillary bed returns to its resting colour after release.
        float mark=wallLayer.x, pale=wallLayer.y;
        float refill=max(0.,pale-1.08*compressed);
        color=mix(color,vec3(.65,.414,.293),.49*mark+.29*pale);
        color*=1.-vec3(.034,.29,.21)*refill;
        vein*=1.-.86*pale;
        flush*=1.-.78*pale;
        // The unloaded lip of an imprint is pushed out through a jaw
        // window. Its wet coat stays clear while the adjacent ridge blanches.
        float bulge=smoothstep(.015,.26,tether.x);
        color=mix(color,vec3(.382,.119,.086),bulge*(.22+.26*mucosa));
        color*=1.-vec3(.072,.21,.18)*bulge*sat(.41+.69*pores);
        vein*=1.+.19*bulge;
        glaze=smoothstep(.20,.85,.47*coat.r+.32*g.g+.21*layer.g+.33*large);
        glaze*=1.-.92*wallLayer.w;
        relief=.119-.062*glaze; rough=.052-.028*glaze; wrap=.37+.21*translucency;
        wet=(.57+.95*glaze)*(1.-.49*wallLayer.w)+.57*bulge;
    } else if(id==2){
        color=mix(vec3(.431,.172,.072),vec3(.769,.514,.271),
                  sat(.53+.49*large+.33*mottling+.36*tone+.09*pores));
        color*=1.+.14*pores+.1*(g.g-.5);
        scatter=vec3(1.,.67,.21);
        float cover=sat(.37+.62*mottling+.33*large+.29*(g.g-.5));
        color=mix(color,vec3(.644,.331,.211),.61*cover);
        float septum=1.-smoothstep(.17,.72,layer.r+.12*mottling);
        color=mix(color,vec3(.717,.428,.148),.26+.23*large);
        color=mix(color,vec3(.291,.081,.039),.19*septum+.076*(1.-cells.r));
        color+=vec3(.11,.106,.081)*smoothstep(.56,.82,layer.r+.24*pores);
        vein=1.12*vein+.45*fine.g; flush=.84*flush+.76*fine.a; rough=.053; wet=.99; relief=.186;
        color*=vec3(.77,.63,.57)*(1.+.34*(marrow.r-.4));
        color=mix(color,vec3(.38,.107,.093),.46*smoothstep(.31,.77,coat.g+.65*large));
        color*=vec3(1.71,2.14,2.38);
        float bright=smoothstep(.12,.89,layer.r+.37*tone+.36*mottling);
        color=mix(color,vec3(.60,.316,.133),.34*bright);
        color=mix(color,vec3(.253,.051,.027),.31*septum*(1.-bright));
        lobules*=1.18;
        // A finer membrane bridges many small adipose lobules. Bands cross
        // the grooves, and the warmer lipid core shows between the septa.
        vec4 fascia=texture(collagen,uv.yx*vec2(.91,.31)+.024*f.gr+.009*g.bg);
        float band=smoothstep(.52,.81,fascia.g+.27*large-.23*mottling);
        float pad=smoothstep(.29,.77,coat.r+.28*septum+.37*mottling);
        color=mix(color,vec3(.696,.414,.219),.35*pad);
        color=mix(color,vec3(.549,.251,.192),.62*band);
        color*=1.+.32*(cells.g-.5)+.23*(marrow.g-.5);
        vein+=.33*fine.r+.43*band*b.r;
        wet*=.61+.51*pad;
        color+=vec3(.093,.081,.071)*band*smoothstep(.28,.75,marrow.g);
        lobules+=.81*(fascia.ba-.5);
        rough*=1.-.49*band;
        wet*=.72+.3*bright+.62*band;
        float tethered=smoothstep(-1.21,.32,tone+.47*(fascia.g-.5));
        float web=smoothstep(.36,.77,fascia.r+.38*(cells.g-.5)+.21*mottling);
        color=mix(color,vec3(.322,.112,.071),.54*(1.-tethered));
        color=mix(color,vec3(.611,.394,.31),web*(.49-.32*pad));
        color*=.88+.19*tethered;
        vein*=1.37-.54*bright;
        lobules+=.31*(cells.ba-.5)*web;
    } else if(id==3||id==4){
        color=mix(vec3(.379,.133,.088),vec3(.659,.343,.204),sat(.52+large+.72*mottling));
        color*=id==3?.83:.57;
        rough=.085; wet=.79; scatter=vec3(.92,.55,.41);
    } else if(id==5||id==6){
        color=id==5?vec3(.298,.043,.028):vec3(.359,.182,.093);
        vec4 sheath=texture(collagen,uv*vec2(2.4,3.8)+.031*g.gr);
        float weave=smoothstep(.25,.82,sheath.g+.56*mottling+.29*pores);
        float cuff=smoothstep(.17,.79,sheath.r+.71*large+.42*weave+.39*abs(tone));
        color=mix(color,vec3(.57,.292,.179),.58*cuff);
        color*=1.+.45*large+.36*mottling+.24*pores+.34*(sheath.g-.53);
        color=mix(color,vec3(.248,.064,.041),max(0.,tone)*(.28+.48*weave));
        vein=.61*vein+.37*fine.r; relief=.174;
        lobules+=1.23*(sheath.ba-.5);
        wet=.76+.43*weave; rough=.042;
    } else if(id==7){
        vec4 root=texture(insertion,(pos.xy-bounds.xy)/bounds.zw);
        vec4 anatomy=texture(stroma,(pos.xy-bounds.xy)/bounds.zw);
        float exposed=root.r*root.g;
        color=mix(vec3(.293,.081,.054),vec3(.653,.443,.284),sat(.44+large+.7*mottling+tone+.39*pores));
        color=mix(color,vec3(.74,.547,.48),exposed*(.27+.58*coat.g));
        color*=1.-vec3(.13,.41,.38)*root.b;
        alpha*=.56+.73*coat.g+.39*exposed;
        relief=.21+.12*exposed; wet=.54+.52*exposed;
        float lipid=smoothstep(.055,.47,anatomy.g+.049*pores);
        float vessel=anatomy.r*root.r*(1.-.84*root.a);
        color=mix(color,vec3(.75,.439,.166),.67*lipid*root.r);
        color*=exp(-vessel*vec3(.53,1.94,1.6));
        lobules+=1.87*root.r*(anatomy.ba-.5);
        alpha*=1.-.37*exposed*(1.-lipid);
        if(tone>=2.){
            float fibre=smoothstep(.16,.85,coat.g+.37*mottling+.29*large);
            color=mix(vec3(.24,.066,.033),vec3(.663,.362,.15),.43*layer.r+.36*fibre+.32*(tone-2.));
            color=mix(color,vec3(.57,.281,.179),.64*marrow.r);
            wet=.61+.51*layer.g; relief=.136; rough=.041;
            vein=.89*vein+.32*fine.r;
            alpha*=.66+.52*fibre;
            color*=exp(-vessel*vec3(.5,1.73,1.42));
            vein+=vessel*.74;
        }
    } else if(id==8){
        float ridges=texture(pattern,uv*vec2(2.6,.29)).g;
        color=mix(vec3(.42,.171,.116),vec3(.86,.68,.49),sat(.48+large+.6*mottling+1.28*(ridges-.5)));
        color=mix(color,vec3(.625,.37,.22),.26);
        color+=vec3(.19,.16,.13)*(layer.g-.5);
        wet=1.32; relief=.096; wrap=.65;
        float veil=texture(micro,vec2(uv.x*.52+.014*f.r,uv.y*.31)).g;
        float lace=smoothstep(.26,.64,coat.g+.41*large-.27*mottling);
        float poresWide=smoothstep(.09,.57,marrow.r+.31*coat.g+.3*(g.r-.5));
        color=mix(color,vec3(.53,.327,.316),.32);
        alpha*=lace*(.35+1.18*poresWide);
        if(alpha<.009)discard;
        alpha*=.35+1.22*smoothstep(.19,.81,veil+.75*large-.23*mottling);
        color=mix(color,vec3(.605,.392,.358),.45*layer.r);
        alpha*=.44+.85*smoothstep(.18,.70,layer.g+.24*mottling);
        alpha*=smoothstep(.07,.62,.55+large+.3*mottling+.71*(ridges-.5));
    } else {
        color=mix(vec3(.373,.162,.131),vec3(.86,.72,.55),.47+.40*tone);
        wet=.91; relief=.023; wrap=.72; vein=0.; flush=0.;
    }
    if(id==8||id==9){
        // The reflected tissue behind a mesh tints its hydrated layers.
        vec2 fieldUV=gl_FragCoord.xy*pixel;
        vec3 bed=textureLod(surround,fieldUV,1.55).rgb;
        // Perforation, opal transmission and glints follow material UVs.
        vec2 at=vec2(.93*uv.x+.04*uv.y,.47*uv.y+.07*uv.x)+.029*f.gr;
        vec4 fleece=texture(collagen,at+.018*texture(pattern,at).rg);
        vec4 thin=texture(micro,at*1.28+.016*fleece.rg);
        float density=smoothstep(.23,.86,fleece.g+.31*(thin.g-.5)+.23*mottling);
        float ridge=smoothstep(.14,.8,thin.g+.24*(fleece.r-.5));
        float knots=smoothstep(.25,.87,.62*thin.r+.38*coat.g+.33*large);
        float opacity=id==8?.056+.41*density:.22+.82*density;
        opacity*=.51+.81*knots;
        color=mix(color,vec3(.63,.34,.21),.43*(1.-knots));
        alpha*=opacity*(.45+.72*ridge);
        if(id==8)alpha=min(alpha,.23+.12*knots);
        float strand=smoothstep(.24,.71,marrow.g+.46*large+.54*(fleece.r-.5));
        alpha*=.59+.61*strand;
        if(alpha<.002)discard;
        float fill=smoothstep(.052,.41,bed.r);
        color*=vec3(.86,.75,.78)*(.73+.38*ridge+.16*fill);
        color=mix(color,vec3(.65,.467,.337),.29*density+.32*thin.r);
        color+=.26*min(bed,vec3(.46,.18,.13));
        color*=.82+.31*knots;
        relief+=.091*ridge;
        wet*=.74+.7*ridge;
    }
    // INSERT_STAIN
    float activeHeat=conditioning.y;
    float set=conditioning.z;
    float denature=smoothstep(.021,.52,set*(.88+.54*mottling+.62*pores));
    float charred=smoothstep(.60,.97,set*(1.00+.31*large+.35*(layer.r-.5)));
    float coverage=denature*(1.-.72*liquid)*(.62+.38*set);
    vec3 cooked=mix(vec3(.39,.169,.09),vec3(.77,.564,.38),sat(.49+large+.57*mottling));
    color=mix(color,cooked,.87*coverage);
    color=mix(color,vec3(.081,.018,.007)*(.97+.86*pores),charred*(1.-.64*liquid));
    vein*=1.-coverage;
    flush*=1.-coverage;
    wet*=1.-.71*coverage;
    rough+=.069*coverage;
    relief+=.155*coverage;
    if(id==1 && tether.y>0.){
        float band=tether.y+.18*pores+.29*(coat.g-.5);
        float lip=smoothstep(.08,1.4,band);
        float inner=smoothstep(1.92,3.44,band);
        float lumen=smoothstep(3.3,4.89,band);
        vec3 rim=mix(vec3(.442,.116,.057),vec3(.731,.488,.276),sat(.27+.51*coat.g+pores));
        rim=mix(rim,vec3(.199,.046,.019),inner);
        rim=mix(rim,vec3(.215,.161,.014),liquid*.84);
        color=mix(color,rim,lip);
        color=mix(color,vec3(.057,.044,.007)*(.82+.63*mottling),lumen);
        ao*=1.-.68*inner;
        wet=mix(wet,1.74-.91*inner+.35*opening,lip);
        rough=mix(rough,.031,lip);
        vein*=1.-lip;
        flush*=1.-lip;
        scatter*=1.-inner;
        translucency*=1.-inner;
        relief*=1.-.73*inner;
    }
    vec2 bump=pert.rg+.43*(texture(slopes,uv*2.61+vec2(.54,.72)).rg-.5);
    if(id==1)bump+=.88*pert.ba;
    if(id<8 && id!=5 && id!=6){
        float pale=smoothstep(.04,.91,compressed);
        color=mix(color,vec3(.643,.459,.313),pale*(id==1?.33:.32));
        vein*=1.-.87*pale;
        flush*=1.-.72*pale;
    }
    bump+=1.11*lobules+.52*(cells.ba-.5);
    bump+=.98*(coat.ba-.5)+.66*(marrow.ba-.5);
    if(id==1)bump+=.44*pert.ba*(1.-.86*wallLayer.y);
    n=tissueNormal(n,bump*relief);
    float nv=sat(dot(n,v)), nl=dot(n,l);
    vec3 h=normalize(v+l);
    float nh=sat(dot(n,h));
    vec3 vascular=mix(vec3(.412,.053,.032),vec3(.127,.013,.011),b.a);
    vec3 deep=vec3(.11,.037,.033);
    color=mix(color,deep,sat(.34*flush+.052*fine.a));
    color=mix(color,vascular,sat(.55*vein+.22*flush));
    color*=1.-vec3(.13,.39,.31)*vein;
    // Broad underlying sheen and a narrow fluid film under a finite aperture.
    rough*=.34+.45*f.g+.23*g.b+.37*coat.r;
    rough=clamp(rough,.015,.169);
    float glossMap=smoothstep(.26,.7,marrow.g+.3*large+.38*(layer.r-.5));
    wet*=.24+.76*glossMap+.21*coat.r;
    // Two offset highlights from a finite light guide, softened by the
    // thin wet coating. Preserve a broader warm reflection beneath them.
    float fres=.034+.65*pow(1.-nv,4.);
    float nh2=sat(dot(n,normalize(h+vec3(.028,-.009,.002))));
    float nh3=sat(dot(n,normalize(h-vec3(.025,-.012,.006))));
    float filmwidth=clamp(.014+.028*(cells.r+.55*large),.009,.045);
    if(id==1)filmwidth*=1.29-.48*glaze;
    float spec=wet*(.09*sheen(nh,.31)+(3.32+.84*pores)*sheen(nh,rough)
                +18.8*sheen(nh2,filmwidth)+14.3*sheen(nh3,filmwidth*.77))*.5*(.6+14.*fres);
    float speck=1.-smoothstep(.06,.29,abs(layer.b-.53)+abs(layer.a-.42));
    spec+=wet*(.01+.25*speck)*sheen(nh,.157)*smoothstep(.62,.89,cells.r);
    float diff=sat((nl+wrap)/(1.+wrap));
    vec3 transmitted=.078*scatter*pow(1.-nv,2.7);
    transmitted+=translucency*vec3(.108,.137,.080)*(.34+sq(1.-nv))*(1.-liquid);
    transmitted+=vec3(.093,.024,.012)*sat(.38-nl)*(.26+.74*visibility);
    if(id==8||id==9)transmitted+=vec3(.19,.09,.041)*pow(1.-nv,1.7);
    // Thin film glints concentrated along uneven capillary ridges.
    float beads=smoothstep(.784,1.,g.b+.21*(f.g-.5)+.064*b.a);
    spec+=beads*wet*(.007+.21*sheen(nh,.22))*sat(nl*1.4)*smoothstep(.26,.76,f.r);
    float wetEdge=clamp(liquid*.86+smoothstep(.14,.59,length(liquidSlope)),0.,1.);
    spec+=wetEdge*(.068*sheen(nh,.31)+5.8*sheen(nh3,.034));
    spec+=contactLine*(.059*sheen(nh,.29)+1.9*sheen(nh2,.068));
    if(wetEdge>.01){
        // The extended emitter stretches along the local meniscus.
        vec2 axis=liquidSlope/max(.02,length(liquidSlope));
        float streak=abs(dot(axis,vec2(dot(n,cam_x),dot(n,cam_y))));
        spec+=wetEdge*(.31+.92*streak)*sheen(nh2,.088+.071*streak);
    }
    float breakup=smoothstep(.51,.77,coat.g+.26*pores+.22*(cells.r-.5));
    spec+=wet*breakup*(.21*sheen(nh,.125)+.061*sheen(nh,.24));
    vec3 incident=color*(diff*diff*.81+.038)+transmitted*.44;
    vec3 fill=color*(vec3(.105,.059,.054)+.045*scatter*(1.-diff));
    vec3 lit=ao*rad*((incident+vec3(1.,.98,.95)*spec)*(.21+.79*visibility)+fill);
    if(id==7||id==8||id==9)lit+=vec3(.028,.021,.022)*rad;
    if(id==0||id==7||id==1){
        float pool=smoothstep(.036,.81,liquid);
        lit*=mix(vec3(1.),vec3(.83,.62,.56),pool);
    }
    lit+=ao*rad*(.035+.08*wet)*fres*vec3(.83,.66,.56);
    if(id==8||id==9){
        lit+=vec3(.023,.019,.019)*(.62*layer.g+.38*pores);
        lit+=vec3(.20,.174,.138)*wet*smoothstep(.56,.91,layer.g+.34*pores)*sheen(nh,.39);
    }
    if(spilled&&(id==8||id==9)&&dot(tether.xy,tether.xy)>0.){
        vec2 root=tether.xy+.49*(layer.rg-.5);
        vec2 dep=texture(liver_layer,.5+root.yx*(2./161.)).rg;
        vec2 stain=texture(bed_wet,.5+root/96.).rg;
        float blood=max(stain.r,1.-exp(-9.*dep.x));
        float reach=.12+.33*blood+.23*layer.g+.23*mottling;
        float wick=blood*(1.-smoothstep(.012,reach,tether.z));
        lit=mix(lit,(vec3(.191,.0027,.005)+.24*spec)*rad,.93*wick);
        alpha*=1.+.55*wick;
    }
    lit+=vec3(.21,.113,.042)*activeHeat*(.54+.8*pores)*rad;
    beauty=vec4(lit,clamp(alpha,0.,1.));
}
