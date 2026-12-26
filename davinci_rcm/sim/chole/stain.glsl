// Optical depth from the transported film. Only the residual pigment
// sticks to the UV map. Both are sampled in tissue space.
    float liquid=0.;
    vec2 liquidSlope=vec2(0.);
    if(spilled&&(id==0||id==1||id==7)){
        bool sac=id==1;
        vec2 q=sac?uv:.5+pos.xy/96.;
        vec2 warp=.004*vec2(mottling+large,pores-mottling);
        vec3 m=(sac?texture(wall_wet,q+warp):texture(bed_wet,q+warp)).rgb;
        vec2 xy=sac ? (uv.yx*vec2(158.,224.)+.5)/vec2(159.,225.) : .5+pos.yx*(2./161.);
        vec2 dep=sac?vec2(0.,texture(sac_layer,xy).r):texture(liver_layer,xy).rg;
        if(!sac)dep*=1.-step(40.,max(abs(pos.x),abs(pos.y)));
        float h=dep.x+dep.y;
        float green=(dep.y+.013*m.g)/max(.00001,h+.013*(m.g+m.r));
        float path=h*(1.+.42*mottling+.28*pores+.58*(layer.r-.5));
        float rim=smoothstep(.009,.06,path)-smoothstep(.08,.18,path);
        float cover=1.-exp(-14.*path);
        liquid=1.-exp(-4.7*path);
        float residue=smoothstep(.11,.94,max(m.r,m.g));
        vec3 plasma=mix(vec3(.269,.001,.0025),vec3(.065,.0006,.002),1.-exp(-8.*path));
        vec3 bile=mix(vec3(.271,.214,.012),vec3(.069,.072,.003),1.-exp(-3.4*path));
        vec3 spill=mix(plasma,bile,green);
        vec3 filterRgb=mix(vec3(1.,.17,.19),vec3(.83,.96,.38),green);
        color=mix(color,vec3(.052,.016,.008),m.b);
        color*=mix(vec3(1.),filterRgb,max(cover,residue));
        float coverage=max(.97*residue,cover);
        color=mix(color,spill*(.91+.35*mottling),.94*coverage);
        wet=mix(wet,.98+.43*rim,coverage);
        rough=mix(rough,.031,coverage);
        vein*=1.-coverage;
        scatter*=1.-coverage*.84;
        relief*=1.-coverage*.83;
        float depth=1.-exp(-2.*h);
        liquidSlope=vec2(dFdx(depth),dFdy(depth))*6.5;
        if(!sac && h>.0001){
            vec2 du=vec2(1./161.,0.);
            vec2 dy=texture(liver_layer,xy+du).rg-texture(liver_layer,xy-du).rg;
            vec2 dx=texture(liver_layer,xy+du.yx).rg-texture(liver_layer,xy-du.yx).rg;
            vec3 slope=vec3(dx.r+dx.g,dy.r+dy.g,0.);
            n=normalize(n-.73*slope);
        }
        n=normalize(n+mat3(normalize(dFdx(pos)),normalize(dFdy(pos)),n)*
                      vec3(-clamp(liquidSlope,vec2(-.61),vec2(.61)),0.));
    }
    if((id==8||id==9)&&tone<-2.){
        color=mix(vec3(.085,.024,.006),vec3(.32,.145,.051),.47+pores);
        scatter*=.26;
        wet=.35;
    }
