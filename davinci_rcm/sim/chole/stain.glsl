// Optical depth from the transported film. Only the residual pigment
// sticks to the UV map. Both are sampled in tissue space.
    float liquid=0.;
    float opening=0.;
    float contactLine=0.;
    vec2 liquidSlope=vec2(0.);
    if(spilled&&(id==0||id==1||id==7)){
        bool sac=id==1;
        vec2 q=sac?uv:.5+pos.xy/96.;
        vec2 warp=.004*vec2(mottling+large,pores-mottling);
        vec4 m=sac?texture(wall_wet,q+warp*.55):texture(bed_wet,q+warp);
        opening=sac?m.a:0.;
        vec2 xy=sac ? (uv.yx*vec2(158.,224.)+.5)/vec2(159.,225.) : .5+pos.yx*(2./161.);
        vec4 bedLayer=bedFilm(xy);
        vec2 dep=sac?vec2(0.,texture(sac_layer,xy).r):bedLayer.rg;
        if(!sac)dep*=1.-step(40.,max(abs(pos.x),abs(pos.y)));
        float h=dep.x+dep.y;
        float green=(dep.y+.013*m.g)/max(.00001,h+.013*(m.g+m.r));
        // Longer oblique rays and wetting over small ridges discolour the
        // substrate before the deep part of a pool obscures it.
        float path=h*max(.28,1.+.42*mottling+.28*pores+.63*(layer.r-.5));
        path*=1.+.56*sq(1.-sat(dot(n,v)));
        contactLine=smoothstep(.003,.026,path)-smoothstep(.048,.12,path);
        float cover=1.-exp(-17.*path);
        liquid=1.-exp(-6.1*path);
        float pigment=smoothstep(.095,.97,max(m.r,m.g));
        vec3 extinction=mix(vec3(4.6,38.,27.),vec3(7.1,4.1,23.),green);
        vec3 tau=exp(-extinction*(path+.046*pigment));
        vec3 plasma=mix(vec3(.302,.003,.005),vec3(.068,.0007,.002),1.-exp(-6.2*path));
        vec3 bile=mix(vec3(.33,.269,.012),vec3(.063,.094,.003),1.-exp(-3.6*path));
        vec3 spill=mix(plasma,bile,green);
        color=mix(color,vec3(.079,.025,.011),m.b*(sac?.33:.72));
        color=tau*color+(1.-tau)*spill*(.91+.33*mottling);
        // A thin amber edge and a darker red core follow the advancing
        // front, independent of the old stain left behind in material UV.
        color+=contactLine*mix(vec3(.025,.002,.001),vec3(.062,.041,.004),green);
        float coverage=max(.52*pigment,cover);
        wet=mix(wet,1.14+.65*contactLine,coverage);
        rough=mix(rough,mix(.047,.024,green)+.014*contactLine,coverage);
        vein*=1.-coverage;
        scatter*=1.-coverage*.84;
        relief*=1.-coverage*.83;
        float wave=sac?0.:bedLayer.z*cover;
        float depth=.48*(1.-exp(-2.*h))+wave+(.024-.008*green)*contactLine+.022*opening;
        vec3 dx=dFdx(pos),dy=dFdy(pos);
        vec3 u=cross(dy,n),w=cross(n,dx);
        float det=dot(dx,u);
        vec3 slope=(u*dFdx(depth)+w*dFdy(depth))*sign(det)/max(.000001,abs(det));
        liquidSlope=vec2(dot(slope,cam_x),dot(slope,cam_y));
        n=normalize(n-slope*min(1.,.84/max(.001,length(slope))));
    }
    if((id==8||id==9)&&tone<-2.){
        color=mix(vec3(.085,.024,.006),vec3(.32,.145,.051),.47+pores);
        scatter*=.26;
        wet=.35;
    }
