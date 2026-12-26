#version 330
in vec3 center,velocity;
in float radius,kind;
uniform mat4 vp;
uniform vec3 horiz,vert;
out vec2 local;
out float stretch;
flat out float species;
void main(){
    local=vec2((gl_VertexID&1)*2-1,(gl_VertexID/2)*2-1);
    species=kind;
    // Swept droplet footprint aligned with the projected local flow.
    vec2 u=vec2(dot(velocity,horiz),dot(velocity,vert));
    float speed=length(u);
    u=speed>.00001?u/speed:vec2(0.,1.);
    vec2 side=vec2(u.y,-u.x);
    stretch=smoothstep(.14,1.1,speed);
    float reach=min(speed*.95,3.4*radius);
    vec2 p=radius*(u*local.y+side*local.x*(1.-.16*stretch))+reach*u*(local.y-.61);
    gl_Position=vp*vec4(center+horiz*p.x+vert*p.y,1.);
}
