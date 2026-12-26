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
    float gloss=3.3*pow(h,171.)+.072*pow(h,18.);
    float bile=t.y/max(t.w,.001);
    float meniscus=pow(1.-n.z,2.);
    dye*=mix(vec3(1.),vec3(.72,.62,.87),bile*smoothstep(.5,4.,t.w));
    vec2 bend=px*vec2(-n.x,n.y)*(4.+min(9.,t.w*9.));
    vec3 behind=textureLod(field,clamp(st+bend,.001,.999),0.).rgb;
    vec3 transmitted=behind*exp(-vec3(.59,.84,5.3)*t.w);
    vec3 color=mix(dye*(.45+.47*l),transmitted,.57*bile);
    color+=vec3(.99,.974,.91)*gloss;
    color+=vec3(.12,.075,.046)*meniscus;
    float opacity=mix(.99,.89,bile)+min(.27,gloss*.54);
    beauty=vec4(color,clamp(opacity,0.,1.)*(1.-exp(-1.56*t.w))*smoothstep(.08,.29,t.w));
}
