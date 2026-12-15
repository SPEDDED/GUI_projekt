// Wyświetla gotowy obraz (teksturę) na ekranie aplikacji, rozciągając go do rozmiaru okna.
#version 330 core
in vec2 v_uv;
out vec4 wyjscie;
uniform sampler2D u_obraz;
void main() {
    wyjscie = vec4(texture(u_obraz, v_uv).rgb, 1.0);
}
