#version 330
in vec2 st;
uniform sampler2D thickness,field;
out vec4 beauty;
float level(vec2 off) {
    float t=texture(thickness,st+off).w;
    return 1.-exp(-.61*t);
}
void main(){
    vec4 t=texture(thickness,st);
    if(t.w<.093)discard;
    vec2 px=1./vec2(textureSize(thickness,0));
    vec2 dx=vec2(px.x,0.);
    vec2 dy=vec2(0.,px.y);
    vec2 slope=vec2(level(dx)-level(-dx),level(dy)-level(-dy));
    vec3 n=normalize(vec3(-slope.x,slope.y,.32));
    vec3 dye=(t.x*vec3(.132,.0018,.0021)+t.y*vec3(.148,.114,.0051)+
              t.z*vec3(.43,.004,.006))/max(.001,t.w);
    float l=clamp(dot(n,normalize(vec3(-.27,.34,.93))),0.,1.);
    float h=max(0.,dot(n,normalize(vec3(-.24,.23,.94))));
    float second=max(0.,dot(n,normalize(vec3(.14,.29,.96))));
    float gloss=3.14*pow(h,171.)+.084*pow(h,18.)+.84*pow(second,212.);
    float bile=t.y/max(t.w,.001);
    float meniscus=pow(1.-n.z,2.);
    dye*=mix(vec3(1.),vec3(.72,.62,.87),bile*smoothstep(.5,4.,t.w));
    vec2 bend=px*vec2(-n.x,n.y)*(4.+min(9.,t.w*9.));
    vec3 behind=textureLod(field,clamp(st+bend,.001,.999),0.).rgb;
    // Light entering the middle of the drop has a longer path in the
    // absorbing liquid. Keep the reflected highlights outside the dye.
    float path=t.w*(1.+.37*meniscus);
    vec3 extinction=mix(vec3(1.8,7.9,6.7),vec3(.61,.46,4.3),bile);
    vec3 tau=exp(-extinction*path);
    vec3 color=mix(dye*(.39+.57*l),behind,tau*(.36+.52*bile));
    color+=vec3(.092,.073,.007)*bile*exp(-2.2*path);
    color+=vec3(.99,.974,.91)*gloss;
    color+=vec3(.12,.075,.046)*meniscus+vec3(.48,.37,.22)*meniscus*behind;
    float opacity=mix(.99,.89,bile)+min(.27,gloss*.54);
    beauty=vec4(color,clamp(opacity,0.,1.)*(1.-exp(-1.56*t.w))*smoothstep(.08,.29,t.w));
}
