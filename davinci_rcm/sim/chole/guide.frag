#version 330
// Sample the current tissue before insertion of metal, fluids and smoke.
// Alpha stores log luminance for the scope meter. RGB supports live reflections.
uniform sampler2D frame;
uniform vec2 dx;
in vec2 st;
out vec4 reading;
void main(){
    vec3 c=texture(frame,st+.41*dx).rgb+texture(frame,st-.41*dx).rgb+
           texture(frame,st+.41*vec2(-dx.x,dx.y)).rgb+texture(frame,st-.41*vec2(-dx.x,dx.y)).rgb;
    c*=.25;
    float y=dot(c,vec3(.25,.6,.15));
    reading=vec4(min(c,vec3(2.8)),log2(clamp(y,.009,.41)));
}
