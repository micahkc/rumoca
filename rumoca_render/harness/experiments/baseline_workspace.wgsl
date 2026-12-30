// Hand-written equivalent of RumocaRender.FramePixel, with the same interface the
// wgsl-pixel target emits. Benchmark baseline only: it measures how far the
// generated kernel is from direct WGSL. It is never a rendering path.
const rumoca_p_count = 61;
const rumoca_y_count = 3;
const rumoca_p_width = 0;
const rumoca_p_height = 1;
const rumoca_p_row = 2;
const rumoca_p_col = 3;
const rumoca_p_linkPose = 4;
const rumoca_p_radius = 53;
const rumoca_p_planeHeight = 60;
const rumoca_y_rgb = 0;
var<private> p: array<f32, rumoca_p_count>;
var<private> solved_y: array<f32, rumoca_y_count>;


var<private> rmc_work: array<u32, 266>;
fn ldv(i: u32) -> vec3<f32> { return vec3(bitcast<f32>(rmc_work[i]), bitcast<f32>(rmc_work[i+1u]), bitcast<f32>(rmc_work[i+2u])); }
fn stv(i: u32, v: vec3<f32>) { for (var k = 0u; k < 3u; k++) { rmc_work[i+k] = bitcast<u32>(v[k]); } }
fn linkw(fb: u32, i: i32) -> vec3<f32> { return ldv(fb + u32(7 * i)); }
fn link(i: i32) -> vec3<f32> { return vec3(p[4 + 7 * i], p[5 + 7 * i], p[6 + 7 * i]); }

fn rumoca_evaluate(time: f32) -> u32 {
    let fb = u32(time * 0.0);
    for (var k = 0u; k < 49u; k++) { rmc_work[fb + k] = bitcast<u32>(p[4u + k]); }
    let colors = array<vec3<f32>, 7>(vec3(0.93, 0.55, 0.13), vec3(0.96, 0.84, 0.41), vec3(0.08, 0.69, 0.77),
        vec3(0.08, 0.69, 0.77), vec3(0.22, 0.42, 0.90), vec3(0.22, 0.42, 0.90), vec3(0.85, 0.24, 0.19));
    let parent = array<i32, 7>(0, 0, 1, 3, 1, 5, 0);
    let light = vec3(0.36, -0.48, 0.8);
    let direction = vec3(-0.96, 0.0, -0.28);
    let up = vec3(-0.28, 0.0, 0.96);
    let width = p[0]; let height = p[1]; let row = p[2]; let col = p[3];
    let origin = vec3(2.88, 0.0, 1.45) + vec3(0.0, (col - (width + 1.0) / 2.0) * 1.9 / width, 0.0)
        + up * ((height + 1.0) / 2.0 - row) * 1.55 / height;
    var rgb = vec3(0.20, 0.34, 0.48);
    var nearest = 1e12;
    if (direction.z < -1e-6) {
        let planeDistance = (p[60] - origin.z) / direction.z;
        if (planeDistance > 0.0) {
            nearest = planeDistance;
            let hit = origin + planeDistance * direction;
            var lighting = 0.83 + 0.10 * cos(7.0 * hit.x) * cos(7.0 * hit.y);
            for (var i = 0; i < 7; i++) {
                stv(fb + 60u, hit - linkw(fb, i));
                let projected = dot(ldv(fb + 60u), light);
                let radial = sqrt(max(0.0, dot(ldv(fb + 60u), ldv(fb + 60u)) - projected * projected));
                if (projected < 0.0) {
                    lighting *= 1.0 - 0.22 * max(0.0, 1.0 - radial / (1.3 * p[53 + i] + 0.001));
                }
            }
            rgb = lighting * vec3(0.55, 0.65, 0.66);
        }
    }
    for (var i = 0; i < 7; i++) {
        let radius = p[53 + i];
        stv(fb + 60u, origin - linkw(fb, i));
        var projected = dot(ldv(fb + 60u), direction);
        var discriminant = projected * projected - dot(ldv(fb + 60u), ldv(fb + 60u)) + radius * radius;
        if (radius > 0.0 && discriminant > 0.0) {
            let distance = -projected - sqrt(discriminant);
            if (distance > 0.0 && distance < nearest) {
                nearest = distance;
                let normal = (ldv(fb + 60u) + distance * direction) / radius;
                rgb = (0.23 + 0.77 * max(0.0, dot(normal, light))) * colors[i];
            }
        }
        if (parent[i] > 0 && radius > 0.0) {
            stv(fb + 70u, linkw(fb, parent[i] - 1) - linkw(fb, i));
            let length = sqrt(dot(ldv(fb + 70u), ldv(fb + 70u)));
            if (length > 1e-6) {
                stv(fb + 70u, ldv(fb + 70u) / length);
                stv(fb + 80u, ldv(fb + 60u) - dot(ldv(fb + 60u), ldv(fb + 70u)) * ldv(fb + 70u));
                stv(fb + 90u, direction - dot(direction, ldv(fb + 70u)) * ldv(fb + 70u));
                let radial = dot(ldv(fb + 90u), ldv(fb + 90u));
                projected = dot(ldv(fb + 80u), ldv(fb + 90u));
                let r = 0.49 * radius;
                discriminant = projected * projected - radial * (dot(ldv(fb + 80u), ldv(fb + 80u)) - r * r);
                if (radial > 1e-8 && discriminant > 0.0) {
                    let distance = (-projected - sqrt(discriminant)) / radial;
                    let along = dot(ldv(fb + 60u) + distance * direction, ldv(fb + 70u));
                    if (distance > 0.0 && distance < nearest && along > 0.0 && along < length) {
                        nearest = distance;
                        let normal = (ldv(fb + 80u) + distance * ldv(fb + 90u)) / r;
                        rgb = (0.23 + 0.77 * max(0.0, dot(normal, light))) * colors[i];
                    }
                }
            }
        }
    }
    solved_y[0] = rgb.x; solved_y[1] = rgb.y; solved_y[2] = rgb.z;
    return 0u;
}
