#version 330
uniform vec3 eye, lamp;
uniform sampler2D micro, sac_layer, liver_layer;
uniform bool spilled;
uniform sampler2D surround,collagen,residue;
in vec3 conditioning;
uniform vec2 pixel;
uniform vec3 cam_x,cam_y;
in vec3 toolCoord;
in float compressed;
in vec3 tether;
uniform sampler2D pattern, capillary, slopes;
uniform sampler2DShadow shadow_map;
in vec3 pos,n0;
in vec4 shadow,mat;
in vec2 uv;
out vec4 beauty;

float sat(float x){return clamp(x,0.,1.);}
float sq(float x){return x*x;}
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
    for(int i=0;i<12;i++){
        v+=texture(shadow_map,at+vec3(dir*sqrt(float(i)+.3)*tx*5.85,0.));
        dir=mat2(-.7374,.6755,-.6755,-.7374)*dir;
    }
    return v/12.;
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
vec3 metal(int id,vec3 n,vec3 v,vec3 l,vec4 f,float ao){
    vec3 r=reflect(-v,n);
    float fres=pow(1.-sat(dot(n,v)),4.);
    float direct=sat(dot(n,normalize(l+v)));
    float up=dot(r,normalize(vec3(.16,.91,.34)));
    float crossbar=dot(r,normalize(vec3(.81,.47,-.32)));
    float strip=dot(r,normalize(vec3(-.22,.62,.71)));
    float s1=smoothstep(.28,.44,up)*(1.-smoothstep(.59,.75,up));
    float s2=smoothstep(.85,.97,strip)+.43*smoothstep(.49,.59,-strip);
    float s3=exp(-sq((crossbar-.33)/.091))+.71*exp(-sq((up+.38)/.035));
    float spec=1.78*sheen(direct,.175)+18.*sheen(direct,.049);
    vec2 screen=gl_FragCoord.xy*pixel;
    vec2 bounce=vec2(dot(r,cam_x),dot(r,cam_y));
    vec3 reflected=textureLod(surround,clamp(screen+.32*bounce,.025,.975),2.3).rgb;
    float reflectedSpec=smoothstep(.08,.66,dot(reflected,vec3(.49,.35,.16)));
    vec2 mm=vec2(toolCoord.y,toolCoord.z+.17*toolCoord.x);
    float machining=texture(pattern,mm*vec2(.0065,.19)).b;
    vec3 base=vec3(.034,.029,.028)+vec3(.07,.038,.021)*(.64-.6*r.y);
    vec3 tinted=vec3(.93,.98,1.03);
    if(id==17){
        float wall=.29+.64*sat(dot(n,l))+.053*(f.g-.5);
        float linkage=sin(uv.y*25.13+1.2*sin(uv.x*11.6))*.5+.5;
        float sheath=.66+.23*cos(uv.y*18.85)+.082*(machining-.5);
        vec3 amber=vec3(.074,.034,.009)*wall*sheath+vec3(.014,.007,.003);
        amber+=linkage*vec3(.026,.014,.006)*(.56+.36*cos(uv.x*34.));
        return amber+.15*reflected+tinted*(.022*s1+.029*s2+.014*s3+spec*.47+.16*fres);
    }
    if(id==18){
        return vec3(.008,.009,.012)+tinted*(.015*s1+.017*s2+.022*s3+spec*.124+.05*fres);
    }
    if(id==11||id==12){
        base=(id==11?vec3(.007,.006,.007):vec3(.014,.014,.017));
        return (base+.037*reflected+(.012*s1+.013*s2+.011*s3+spec*.12+.043*fres)*tinted)*ao;
    }
    float steel=id==13?.63:(id==15?.33:.26);
    vec3 env=base+tinted*(.092+.124*up+.41*s1+.31*s2+.35*s3+.27*fres);
    env+=vec3(.082,.029,.015)*smoothstep(-.1,.32,-r.y);
    float brushed=texture(pattern,mm*vec2(.008,.105)).g;
    env*=1.+.39*(machining-.5)+.156*(f.b-.5)+.163*(brushed-.5);
    // Warmer reflected surroundings in the lower facets, a narrow bright
    // edge in cold steel and subdued streaking along the shaft axis.
    env*=mix(vec3(.83,.64,.56),vec3(1.05,1.04,1.06),smoothstep(-.6,.38,r.z+.33*r.y));
    env+=vec3(.168,.028,.016)*pow(sat(1.-abs(.46+up)),6.);

    float polished=.45+.43*smoothstep(.34,.77,brushed+.25*machining);
    float lightStrip=pow(sat(direct),85.)*(.12+polished*.52);
    vec3 steelEnv=mix(vec3(dot(reflected,vec3(.3,.55,.15))),reflected,.49)*(.28+.44*fres);
    float nick=smoothstep(.75,.88,texture(pattern,mm*vec2(.047,.22)).g+.21*(brushed-.5));
    vec3 edge=vec3(.88,.93,1.)*(.071*nick+.38*reflectedSpec+.13*s3);
    return ao*(env*steel*(.67+.51*polished)+steelEnv+edge+
               vec3(.99,.976,.947)*(lightStrip+spec*(.62+.19*polished)));
}
void main(){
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
        float shell=id==17?.64+.31*pow(1.-sat(dot(n,v)),1.8):1.;
        vec3 steel=metal(id,n,v,l,f,ao);
        int slot=int(mat.z+.5);
        if(id==14 || id==15 || (id==10 && slot==7)) {
            vec2 coord=vec2((toolCoord.y-6.)*5.5,23.5+5.25*(toolCoord.z+.39*toolCoord.x));
            vec2 tap=(clamp(coord,vec2(0.),vec2(95.,47.))+vec2(.5,48.*float(slot)+.5))/vec2(96.,768.);
            vec4 film=texture(residue,tap);
            vec4 flakes=texture(collagen,.013*coord+.151*float(slot));
            vec4 swarf=texture(pattern,.022*coord+.29*flakes.rg);
            float breakup=.55+.85*flakes.g+.49*(swarf.r-.5);
            vec4 opacity=smoothstep(vec4(.062),vec4(.691),film*breakup);
            float spark=pow(sat(dot(n,normalize(l+v))),81.);
            vec3 smear=mix(vec3(.31,.139,.064),vec3(.72,.55,.37),flakes.r);
            steel=mix(steel,smear+.37*steel,.51*opacity.r);
            steel=mix(steel,vec3(.22,.126,.005)+.27*steel,.84*opacity.b);
            steel=mix(steel,vec3(.146,.002,.005)+.09*steel,.94*opacity.g);
            steel=mix(steel,vec3(.041,.013,.006)+.14*smear*flakes.g+.034*steel,.95*opacity.a);
            steel+=vec3(.63,.59,.51)*spark*(opacity.r+.62*opacity.g+.49*opacity.b);
        }
        beauty=vec4(steel*(.44+.56*visibility)*rad,shell);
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
        // Continuous fibrous floor at the exposed end of the fossa. Its edge
        // inherits the tissue pattern instead of a uniform, drawn outline.
        vec2 q=vec2((pos.x+3.7)/23.,(pos.y+8.73-.092*pos.x+1.02*sin(.21*pos.x))/6.9);
        float plate=(1.-smoothstep(.53,1.12,length(q)+.21*mottling+.21*large+.13*pores))
                    *smoothstep(-18.,-11.1,pos.z);
        vec4 strands=texture(pattern,vec2(.052*pos.x-.011*pos.y,.022*pos.y)+.036*f.rg);
        vec3 bed=mix(vec3(.32,.123,.084),vec3(.646,.518,.419),
                 sat(.57+.49*large+.3*mottling+.83*(strands.g-.5)+.41*(strands.b-.5)));
        vec4 tissue=texture(micro,vec2(.028*pos.x-.0093*pos.y,.018*pos.y)+.022*f.gr+.016*layer.rg);
        float raw=smoothstep(.29,.95,tissue.g+.35*pores+.53*mottling+.28*(g.r-.5));
        bed=mix(bed,vec3(.241,.038,.026),raw*.78);
        bed=mix(bed,vec3(.77,.601,.461),smoothstep(.45,.94,tissue.r+.58*large)*.55);
        color=mix(color,bed*vec3(.73,.64,.69),plate*.82);
        lobules+=plate*(tissue.ba-.5)*1.66;
        color*=1.+.21*(coat.r-.4)+.14*(marrow.g-.5);
        wet*=.49-.12*plate;
        rough*=.76;
        color*=mix(vec3(2.87,3.47,3.05),vec3(1.28,1.26,1.23),plate);
        relief+=plate*.123;
        rough+=plate*.046;
        vein+=.59*plate*fine.r;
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
        relief=.098; rough=.039; wrap=.41; wet=1.06;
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
        lobules*=.93;
    } else if(id==3||id==4){
        color=mix(vec3(.379,.133,.088),vec3(.659,.343,.204),sat(.52+large+.72*mottling));
        color*=id==3?.83:.57;
        rough=.085; wet=.79; scatter=vec3(.92,.55,.41);
    } else if(id==5||id==6){
        color=id==5?vec3(.389,.096,.052):vec3(.42,.311,.201);
        color*=1.+.61*large+.41*mottling+.28*pores;
        vein*=.28; relief=.116;
    } else if(id==7){
        color=mix(vec3(.281,.088,.062),vec3(.62,.442,.32),sat(.46+large+.73*mottling+tone+.39*pores));
        relief=.28; wet=.7;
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
        vec2 at=vec2(.031*pos.x-.011*pos.y,.012*pos.y+.004*pos.z);
        vec4 fleece=texture(collagen,at+.018*texture(pattern,at).rg);
        vec4 thin=texture(micro,at*1.28+.016*fleece.rg);
        float density=smoothstep(.23,.86,fleece.g+.31*(thin.g-.5)+.23*mottling);
        float ridge=smoothstep(.14,.8,thin.g+.24*(fleece.r-.5));
        float opacity=id==8?.16+.66*density:.37+.95*density;
        alpha*=opacity*(.45+.72*ridge);
        if(alpha<.002)discard;
        float fill=smoothstep(.052,.41,bed.r);
        color*=vec3(.86,.75,.78)*(.73+.38*ridge+.16*fill);
        color=mix(color,vec3(.62,.39,.246),.29*density+.32*thin.r);
        color+=.26*min(bed,vec3(.46,.18,.13));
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
    vec2 bump=pert.rg+.43*(texture(slopes,uv*2.61+vec2(.54,.72)).rg-.5);
    if(id==1)bump+=.88*pert.ba;
    if(id<8 && id!=5 && id!=6){
        float pale=smoothstep(.04,.91,compressed);
        color=mix(color,vec3(.643,.459,.313),pale*(id==1?.60:.32));
        vein*=1.-.87*pale;
        flush*=1.-.72*pale;
    }
    bump+=1.11*lobules+.52*(cells.ba-.5);
    bump+=.98*(coat.ba-.5)+.66*(marrow.ba-.5);
    if(id==1)bump+=.44*pert.ba;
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
    float spec=wet*(.09*sheen(nh,.31)+(3.32+.84*pores)*sheen(nh,rough)
                +18.8*sheen(nh2,filmwidth)+14.3*sheen(nh3,filmwidth*.77))*.5*(.6+14.*fres);
    float speck=1.-smoothstep(.06,.29,abs(layer.b-.53)+abs(layer.a-.42));
    spec+=wet*(.01+.25*speck)*sheen(nh,.157)*smoothstep(.62,.89,cells.r);
    float diff=sat((nl+wrap)/(1.+wrap));
    vec3 transmitted=.078*scatter*pow(1.-nv,2.7);
    transmitted+=vec3(.093,.024,.012)*sat(.38-nl)*(.26+.74*visibility);
    if(id==8||id==9)transmitted+=vec3(.19,.09,.041)*pow(1.-nv,1.7);
    // Thin film glints concentrated along uneven capillary ridges.
    float beads=smoothstep(.784,1.,g.b+.21*(f.g-.5)+.064*b.a);
    spec+=beads*wet*(.007+.21*sheen(nh,.22))*sat(nl*1.4)*smoothstep(.26,.76,f.r);
    float wetEdge=clamp(liquid*.86+smoothstep(.14,.59,length(liquidSlope)),0.,1.);
    spec+=wetEdge*(.08*sheen(nh,.31)+7.*sheen(nh3,.034));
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
        lit+=vec3(.031,.027,.027)*(.62*layer.g+.38*pores);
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
