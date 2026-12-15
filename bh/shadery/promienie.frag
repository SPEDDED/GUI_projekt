// Ray tracing czarnej dziury Schwarzschilda na karcie graficznej.
//
// Ten program uruchamia się RÓWNOLEGLE dla każdego piksela obrazu i robi dokładnie to,
// co renderer CPU (bh/render.py) robi dla jednego promienia:
//   1. kierunek piksela z kamery + poprawka √(1 − 1/r)       (bh/kamera.py)
//   2. RK4 z krokiem dt = k·r dla równania x'' = −(3/2) h² x / r⁵   (bh/physics.py)
//   3. po każdym kroku: przecięcie z płaszczyzną dysku (interpolacja)   (bh/dysk.py)
//   4. barwa dysku: T_obs = g·T, ciało doskonale czarne z tablicy (LUT)
//   5. promień uciekł -> kolor nieba w kierunku odlotu               (bh/niebo.py)
// Jednostki: G = c = 1, r_s = 1 (M = 1/2). Obliczenia w float (32 bity).

#version 330 core

out vec4 wyjscie;   // rgb – kolor, a – status promienia / 4 (do testów)

// --- kamera ---
uniform vec2  u_res;            // rozmiar całego obrazu [px]
uniform vec3  u_pos;            // położenie kamery
uniform vec3  u_przod, u_prawo, u_gora;
uniform float u_f;              // ogniskowa [px]
uniform float u_rkam;           // odległość kamery od środka
// --- obliczenia ---
uniform int   u_grawitacja;     // 1 – tory zakrzywione, 0 – proste
uniform float u_k;              // krok: dt = k·r
uniform int   u_max_krokow;
uniform float u_r_ucieczki;
// --- dysk ---
uniform int   u_dysk;           // 0 – bez dysku
uniform float u_r_wew, u_r_zew, u_t_max;
uniform float u_alfa;           // nieprzezroczystość
uniform float u_ekspozycja;
uniform float u_y_max_inv;      // 1 / jasność ciała o temperaturze T_max
uniform int   u_wyglad;         // 0 – temperatura, 1 – szachownica (diagnostyka)
uniform int   u_efekty;         // 0 – brak, 1 – grawitacyjne, 2 – pełne (Doppler + grawitacja)
uniform int   u_max_trafien;
// --- tło ---
uniform int   u_niebo;          // 0 – gwiazdy, 1 – koło barw, 2 – siatka
uniform sampler2D u_gwiazdy;    // tekstura równoprostokątna
uniform sampler2D u_lut;        // barwa ciała doskonale czarnego, liniowe RGB, oś: ln T
uniform vec2  u_lut_ln_t;       // (ln T_min, ln T_max) tablicy
uniform float u_lut_n;          // liczba wpisów tablicy

const float PI = 3.141592653589793;
const float M  = 0.5;

const int LECI = 0, POCHLONIETY = 1, UCIEKL = 2, LIMIT = 3, W_DYSKU = 4;

// =============================================================================
// Fizyka
// =============================================================================

vec3 przyspieszenie(vec3 x, float h2) {
    float r2 = dot(x, x);
    float r = sqrt(r2);
    return (-1.5 * h2 / (r2 * r2 * r)) * x;
}

void krok_rk4(inout vec3 x, inout vec3 v, float h2, float dt) {
    vec3 a1 = przyspieszenie(x, h2);
    vec3 x2 = x + 0.5 * dt * v,  v2 = v + 0.5 * dt * a1;
    vec3 a2 = przyspieszenie(x2, h2);
    vec3 x3 = x + 0.5 * dt * v2, v3 = v + 0.5 * dt * a2;
    vec3 a3 = przyspieszenie(x3, h2);
    vec3 x4 = x + dt * v3,       v4 = v + dt * a3;
    vec3 a4 = przyspieszenie(x4, h2);
    x += dt / 6.0 * (v + 2.0 * v2 + 2.0 * v3 + v4);
    v += dt / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4);
}

// =============================================================================
// Dysk
// =============================================================================

float temperatura(float r) {
    if (r < u_r_wew || r > u_r_zew) return 0.0;
    float x = u_r_wew / r;
    float f = x * x * x * (1.0 - sqrt(x));
    float xm = 36.0 / 49.0;
    float f_max = xm * xm * xm * (1.0 - sqrt(xm));
    return u_t_max * pow(max(f / f_max, 0.0), 0.25);
}

vec3 barwa(float T) {
    if (T < exp(u_lut_ln_t.x)) return vec3(0.0);
    float s = (clamp(log(T), u_lut_ln_t.x, u_lut_ln_t.y) - u_lut_ln_t.x) / (u_lut_ln_t.y - u_lut_ln_t.x);
    float u = (s * (u_lut_n - 1.0) + 0.5) / u_lut_n;          // środki tekseli
    return max(texture(u_lut, vec2(u, 0.5)).rgb, vec3(0.0));
}

vec3 na_ekran(vec3 c) {
    return pow(vec3(1.0) - exp(-u_ekspozycja * max(c, vec3(0.0))), vec3(1.0 / 2.2));
}

// g = ν_kamera / ν_dysk  (patrz bh/dysk.py: czynnik_g)
float czynnik_g(float r, float lam) {
    float kamera = sqrt(1.0 - 1.0 / u_rkam);
    if (u_efekty == 1) return sqrt(1.0 - 1.0 / r) / kamera;
    if (u_efekty == 2) {
        float omega = sqrt(M / (r * r * r));
        return sqrt(1.0 - 3.0 * M / r) / (kamera * max(1.0 - omega * lam, 1e-6));
    }
    return 1.0;
}

vec3 kolor_szachownicy(vec3 p, float r) {
    float phi = degrees(atan(p.y, p.x));
    bool jasne = int(mod(floor(r) + floor(phi / 30.0), 2.0)) == 0;
    bool tyl = dot(p.xy, u_pos.xy) < 0.0;
    if (tyl) return jasne ? vec3(0.70, 0.84, 0.98) : vec3(0.16, 0.47, 0.84);
    return jasne ? vec3(0.98, 0.78, 0.62) : vec3(0.92, 0.41, 0.20);
}

vec3 kolor_dysku(vec3 p, float r, float lam) {
    if (u_wyglad == 1) return kolor_szachownicy(p, r);
    float T = temperatura(r) * czynnik_g(r, lam);            // T_obs = g · T
    return na_ekran(barwa(T) * u_y_max_inv);
}

// =============================================================================
// Niebo
// =============================================================================

vec2 wspolrzedne_nieba(vec3 d) {
    return vec2(0.5 + atan(-d.y, -d.x) / (2.0 * PI),
                0.5 - asin(clamp(d.z, -1.0, 1.0)) / PI);
}

vec3 hsv_na_rgb(float h, float s, float v) {
    float i = floor(h * 6.0);
    float f = h * 6.0 - i;
    float p = v * (1.0 - s), q = v * (1.0 - s * f), t = v * (1.0 - s * (1.0 - f));
    int k = int(mod(i, 6.0));
    if (k == 0) return vec3(v, t, p);
    if (k == 1) return vec3(q, v, p);
    if (k == 2) return vec3(p, v, t);
    if (k == 3) return vec3(p, q, v);
    if (k == 4) return vec3(t, p, v);
    return vec3(v, p, q);
}

vec3 niebo_kolo_barw(vec3 d) {
    vec3 a = -u_pos / u_rkam;                                  // kierunek "za dziurą"
    vec3 e1 = cross(a, vec3(0.0, 0.0, 1.0));
    if (length(e1) < 1e-6) e1 = cross(a, vec3(0.0, 1.0, 0.0));
    e1 = normalize(e1);
    vec3 e2 = cross(e1, a);
    float delta = acos(clamp(dot(d, a), -1.0, 1.0));
    float phi = atan(dot(d, e2), dot(d, e1));
    float t = clamp(delta / radians(25.0), 0.0, 1.0);
    float nasycenie = t * t * (3.0 - 2.0 * t);
    return hsv_na_rgb(fract(phi / (2.0 * PI)), 0.85 * nasycenie, 1.0 - 0.7 * delta / PI);
}

vec3 niebo_siatka(vec3 d) {
    vec2 uv = wspolrzedne_nieba(d);
    bool jasne = int(mod(floor(uv.x * 36.0) + floor(uv.y * 18.0), 2.0)) == 0;
    vec3 c;
    if (d.x > 0.0)                      c = vec3(0.55);
    else if (d.y > 0.0 && d.z > 0.0)    c = vec3(0.92, 0.41, 0.20);
    else if (d.y <= 0.0 && d.z > 0.0)   c = vec3(0.16, 0.47, 0.84);
    else if (d.y <= 0.0)                c = vec3(0.11, 0.69, 0.48);
    else                                c = vec3(0.55, 0.36, 0.78);
    return jasne ? 0.25 * c + 0.75 : c;
}

vec3 niebo(vec3 d) {
    if (u_niebo == 1) return niebo_kolo_barw(d);
    if (u_niebo == 2) return niebo_siatka(d);
    return texture(u_gwiazdy, wspolrzedne_nieba(d)).rgb;
}

// =============================================================================

void main() {
    // kierunek patrzenia przez środek piksela (jak Kamera.kierunki_pikseli)
    vec2 pix = gl_FragCoord.xy;                                // (0,0) – lewy dolny róg
    float u = (pix.x - 0.5 * u_res.x) / u_f;
    float v = (pix.y - 0.5 * u_res.y) / u_f;
    vec3 n = normalize(u_przod + u * u_prawo + v * u_gora);

    vec3 kolor = vec3(0.0);
    float przepuszcza = 1.0;
    int status = LECI;

    if (u_grawitacja == 1) {
        // poprawka √(1 − 1/r): kąt widziany przez kamerę -> kierunek na "płaskiej mapie"
        vec3 rh = u_pos / u_rkam;
        float nr = dot(n, rh);
        vec3 x = u_pos;
        vec3 vel = sqrt(1.0 - 1.0 / u_rkam) * nr * rh + (n - nr * rh);
        vec3 h = cross(x, vel);
        float h2 = dot(h, h);
        float v_inf = sqrt(dot(vel, vel) - h2 / (u_rkam * u_rkam * u_rkam));
        float lam = -h.z / v_inf;                              // λ = L_z / E fotonu
        int trafien = 0;

        for (int i = 0; i < u_max_krokow; i++) {
            vec3 x_przed = x;
            krok_rk4(x, vel, h2, u_k * length(x));

            // przecięcie z płaszczyzną dysku z = 0 (interpolacja liniowa)
            if (u_dysk == 1 && x_przed.z * x.z < 0.0) {
                float t = x_przed.z / (x_przed.z - x.z);
                vec3 p = mix(x_przed, x, t);
                p.z = 0.0;
                float rr = length(p.xy);
                if (rr >= u_r_wew && rr <= u_r_zew) {
                    kolor += przepuszcza * u_alfa * kolor_dysku(p, rr, lam);
                    przepuszcza *= 1.0 - u_alfa;
                    trafien++;
                    if (u_alfa >= 1.0 || trafien >= u_max_trafien) { status = W_DYSKU; break; }
                }
            }
            float r = length(x);
            if (r < 1.0) { status = POCHLONIETY; break; }
            if (r > u_r_ucieczki && dot(x, vel) > 0.0) { status = UCIEKL; break; }
        }
        if (status == LECI) status = LIMIT;
        if (status == UCIEKL) kolor += przepuszcza * niebo(normalize(vel));
    } else {
        // bez grawitacji: prosta – kula r = 1, płaszczyzna dysku albo niebo
        vec3 x0 = u_pos;
        float t_min = -dot(x0, n);
        vec3 najblizej = x0 + max(t_min, 0.0) * n;
        float d2 = dot(najblizej, najblizej);
        float t_kuli = d2 < 1.0 ? t_min - sqrt(1.0 - d2) : 1e30;
        status = d2 < 1.0 ? POCHLONIETY : UCIEKL;
        if (u_dysk == 1 && n.z != 0.0) {
            float t_pl = -x0.z / n.z;
            vec3 p = x0 + t_pl * n;
            float rr = length(p.xy);
            if (t_pl > 0.0 && t_pl < t_kuli && rr >= u_r_wew && rr <= u_r_zew) {
                vec3 c;
                if (u_wyglad == 1) c = kolor_szachownicy(p, rr);
                else c = na_ekran(barwa(temperatura(rr)) * u_y_max_inv);
                kolor += przepuszcza * u_alfa * c;
                przepuszcza *= 1.0 - u_alfa;
                if (u_alfa >= 1.0) status = W_DYSKU;
            }
        }
        if (status == UCIEKL) kolor += przepuszcza * niebo(n);
    }
    wyjscie = vec4(clamp(kolor, 0.0, 1.0), float(status) / 4.0);
}
