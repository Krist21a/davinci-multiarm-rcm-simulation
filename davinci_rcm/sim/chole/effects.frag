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
        vec2 q=local*.23+vec2(life*.23,-life*.37);
        vec2 flow=texture(grain,q*.67).rg-.5;
        q+=vec2(flow.y,-flow.x)*(.048+.057*life);
        float w=texture(grain,q).r+.55*texture(grain,q*1.83).g;
        float density=smoothstep(.35,1.28,w)*pow(1.-d,1.53);
        beauty=vec4(.49,.462,.414,.088*density*sin(3.14*life));
    }else discard;
}
