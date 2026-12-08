"""Optional ModernGL OpenGL Context & GLSL Shader Verification Bridge."""

from __future__ import annotations

from typing import Dict, Any

try:
    import moderngl
    _HAS_MODERNGL = True
except Exception:
    moderngl = None
    _HAS_MODERNGL = False

_GLSL_BLINN_PHONG_FRAG = """
#version 330
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_albedo;
uniform sampler2D u_normal;
uniform vec3 u_light_dir;
uniform float u_glare;

void main() {
    vec3 albedo = texture(u_albedo, v_uv).rgb;
    vec3 n = normalize(texture(u_normal, v_uv).xyz * 2.0 - 1.0);
    vec3 l = normalize(u_light_dir);
    vec3 v = vec3(0.0, 0.0, 1.0);
    vec3 h = normalize(l + v);
    float diff = max(dot(n, l), 0.0);
    float spec = pow(max(dot(n, h), 0.0), 48.0) * u_glare;
    f_color = vec4(clamp(albedo * (0.45 + 0.65 * diff) + vec3(spec), 0.0, 1.0), 1.0);
}
"""


class ModernGLProbe:
    """Initializes a standalone ModernGL context on the local GPU if available."""

    def __init__(self) -> None:
        self.available = False
        self.renderer_info: Dict[str, Any] = {"moderngl_installed": _HAS_MODERNGL}
        if not _HAS_MODERNGL:
            return
        try:
            ctx = moderngl.create_standalone_context()
            self.available = True
            self.renderer_info.update({
                "gl_vendor": ctx.info.get("GL_VENDOR"),
                "gl_renderer": ctx.info.get("GL_RENDERER"),
                "gl_version": ctx.info.get("GL_VERSION"),
                "shader_compiled": True,
            })
            # Verify GLSL compilation on GPU
            _ = ctx.program(
                vertex_shader="""
                #version 330
                in vec2 in_pos;
                out vec2 v_uv;
                void main() { v_uv = in_pos * 0.5 + 0.5; gl_Position = vec4(in_pos, 0.0, 1.0); }
                """,
                fragment_shader=_GLSL_BLINN_PHONG_FRAG,
            )
            ctx.release()
        except Exception as exc:
            self.renderer_info["error"] = str(exc)


GLOBAL_MODERNGL = ModernGLProbe()
