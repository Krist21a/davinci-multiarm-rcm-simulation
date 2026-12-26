#version 330
in vec3 center,velocity;
in float radius,kind,bridge;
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
    stretch=.72*smoothstep(.16,1.3,speed);
    // The shutter integrates only part of the travel between 30 Hz steps.
    float reach=min(speed*.31,.88*radius);
    vec2 p=radius*(u*local.y+side*local.x*(1.-.10*stretch))+reach*u*(local.y-.72);
    if(bridge>.5){
        stretch=0.;
        p=side*local.x*radius+u*local.y*max(radius,1.31*speed);
    }
    gl_Position=vp*vec4(center+horiz*p.x+vert*p.y,1.);
}
