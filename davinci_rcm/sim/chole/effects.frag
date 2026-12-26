#version 330
in vec2 local;
flat in float species,life;
uniform sampler2D grain;
out vec4 beauty;
void main(){
    float d=dot(local,local);
    if(d>1.)discard;
    if(species>4.5){
        vec2 q=local*vec2(.97,1.08+.09*life);
        d=dot(q,q);
        if(d>1.)discard;
        vec3 n=normalize(vec3(q,sqrt(max(0.,1.-d))));
        float rim=smoothstep(.32,.91,d);
        float glint=pow(max(0.,dot(n,normalize(vec3(-.26,.32,.90)))),32.);
        vec3 wall=mix(vec3(.09,.043,.022),vec3(.48,.32,.18),rim);
        float a=(.15+.42*rim+.78*glint)*(1.-smoothstep(.62,.98,life));
        beauty=vec4(wall+glint*2.28,min(1.,a)*(1.-smoothstep(.85,1.,d)));
    }else if(species>3.5){
        float tag=(species-4.)/.44;
        vec2 q=local*vec2(.24,.16)+vec2(.31*tag+.18*life,.34*tag-.29*life);
        vec2 flow=texture(grain,q*.79).rg-.5;
        q+=vec2(flow.y,-flow.x)*(.059+.123*life);
        vec3 eddy=texture(grain,q).rgb;
        vec3 wisps=texture(grain,q*1.87+.039*eddy.gr).rgb;
        float w=eddy.r+.53*wisps.g+.19*eddy.b;
        float density=smoothstep(.42,1.26,w)*pow(1.-d,1.61);
        float opticalDepth=.132*density*smoothstep(.01,.18,life)*pow(1.-life,1.64);
        vec3 scatter=mix(vec3(.275,.222,.181),vec3(.46,.447,.427),.26+.68*wisps.g);
        beauty=vec4(scatter,1.-exp(-opticalDepth));
    }else discard;
}
