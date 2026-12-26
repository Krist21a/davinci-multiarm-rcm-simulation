#version 330
in vec2 local;
in float stretch;
flat in float species;
uniform sampler2D scene_z;
uniform vec2 viewport;
out vec4 density;
void main(){
    if(species>3.5)discard;
    float width=mix(1.,.65+.34*local.y,stretch);
    float d=dot(local/vec2(width,1.),local/vec2(width,1.));
    if(d>=1.)discard;
    float z=texture(scene_z,gl_FragCoord.xy/viewport).r;
    if(gl_FragCoord.z>z+.00007)discard;
    float w=(exp(-2.7*d)-.0672)*(1.04+.82*stretch*local.y);
    vec3 layer=species>2.5?vec3(0.,0.,1.):(species>1.5?vec3(0.,1.,0.):vec3(1.,0.,0.));
    density=vec4(w*layer,w);
}
