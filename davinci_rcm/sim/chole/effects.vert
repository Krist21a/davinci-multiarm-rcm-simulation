#version 330
in vec3 center;
in float radius,kind,age;
uniform mat4 vp;
uniform vec3 horiz,vert;
out vec2 local;
flat out float species, life;
void main(){
    local=vec2((gl_VertexID&1)*2-1,(gl_VertexID/2)*2-1);
    species=kind;
    life=age;
    vec3 p=center+radius*(horiz*local.x+vert*local.y);
    gl_Position=vp*vec4(p,1.);
}
