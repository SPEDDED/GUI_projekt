// Prostokąt na cały ekran (dwa trójkąty). Każdy piksel w środku uruchomi shader fragmentów.
#version 330 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = 0.5 * (in_pos + 1.0);
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
