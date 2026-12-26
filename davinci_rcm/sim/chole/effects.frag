#version 330
in vec2 local;
flat in float species,life;
uniform sampler2D grain;
out vec4 beauty;
void main(){
    float d=dot(local,local);
    if(d>1.)discard;
    if(species>3.5){
        vec2 q=local*.23+vec2(life*.23,-life*.37);
        vec2 flow=texture(grain,q*.67).rg-.5;
        q+=vec2(flow.y,-flow.x)*(.048+.057*life);
        float w=texture(grain,q).r+.55*texture(grain,q*1.83).g;
        float density=smoothstep(.35,1.28,w)*pow(1.-d,1.53);
        beauty=vec4(.49,.462,.414,.088*density*sin(3.14*life));
    }else discard;
}
