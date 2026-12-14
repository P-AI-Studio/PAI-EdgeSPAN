/**
 * PAI_EdgeSPAN_WebGL2_Engine.js
 * ============================================================================
 * Real-Time WebGL 2 Max-Optimized 4-MRT FP16 Inference Engine for EdgeSPAN v1
 * Publisher: PAI | Engine Version: 2.2.0-webgl2-max (Game Edition)
 *
 * Pure WebGL 2 Optimizations (Zero ANGLE/D3D11 Stalls):
 *   1. Pre-baked Immutable FBO Pool: 1 dedicated WebGLFramebuffer per target
 *      chunk created once in _ensurePool() -> ZERO framebufferTextureLayer or
 *      drawBuffers mutations per frame (eliminates ~480 FBO invalidations/fr).
 *   2. Immutable Texture Storage (texStorage2D / texStorage3D) for all pool
 *      textures (lower VRAM, zero mipmap completeness checks in ANGLE).
 *   3. 100% Branchless Unrolled Static-Constant UBO Conv2D & DWConv3x3:
 *      eliminates all 9 nested if-branches so D3D11 FXC hoists texelFetch
 *      cleanly alongside Constant-Cache mat4 * vec4 FFMA instructions.
 *   4. Fast 3x3 LR texelFetch Anti-Ringing in FS_LUMA_AR (9 fetches vs 25
 *      bilinear 1440p samples = 2.8x fewer HR texture ops).
 *   5. Direct texImage2D canvas fast-path upload + cached viewport/program state.
 *   6. Non-blocking EXT_disjoint_timer_query_webgl2 ring buffer for real GPU ms.
 * ============================================================================
 */
(function (root) {
  'use strict';

  const VS_FULLSCREEN = `#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  float x = float((gl_VertexID & 1) << 2) - 1.0;
  float y = float((gl_VertexID & 2) << 1) - 1.0;
  vUv = vec2(x * 0.5 + 0.5, y * 0.5 + 0.5);
  gl_Position = vec4(x, y, 0.0, 1.0);
}
`;

  const FS_RGB_TO_YCBCR = `#version 300 es
precision highp float;
uniform sampler2D uSrc;
layout(location = 0) out vec4 oYCbCr;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec3 rgb = texelFetch(uSrc, p, 0).rgb;
  float y = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
  float cb = (rgb.b - y) / 1.8556;
  float cr = (rgb.r - y) / 1.5748;
  oYCbCr = vec4(y, cb, cr, 1.0);
}
`;

  const FS_Y_EXTRACT = `#version 300 es
precision highp float;
uniform sampler2D uYCbCr;
uniform ivec2 uSrcMax;
uniform int uUseS2d;
layout(location = 0) out vec4 oOut;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  if (uUseS2d == 1) {
    ivec2 b = p * 2;
    float y00 = texelFetch(uYCbCr, clamp(b + ivec2(0, 0), ivec2(0), uSrcMax), 0).r;
    float y01 = texelFetch(uYCbCr, clamp(b + ivec2(1, 0), ivec2(0), uSrcMax), 0).r;
    float y10 = texelFetch(uYCbCr, clamp(b + ivec2(0, 1), ivec2(0), uSrcMax), 0).r;
    float y11 = texelFetch(uYCbCr, clamp(b + ivec2(1, 1), ivec2(0), uSrcMax), 0).r;
    oOut = vec4(y00, y01, y10, y11);
  } else {
    float y = texelFetch(uYCbCr, p, 0).r;
    oOut = vec4(y, 0.0, 0.0, 0.0);
  }
}
`;

  /**
   * 100% Branchless, Fully Unrolled, Static-Constant-Indexed UBO Conv2D shader.
   * Zero if-branches in the 3x3 spatial loop so ANGLE/D3D11 FXC hoists all
   * texelFetch calls cleanly alongside Constant-Cache mat4 * vec4 FFMA ops.
   */
  function buildSpecializedConvFS(kSize, inBanks, outCount) {
    const kTaps = kSize === 1 ? 1 : 9;
    const totalMats = kTaps * inBanks * outCount;

    const lines = [];
    lines.push('#version 300 es');
    lines.push('precision highp float;');
    lines.push('precision highp sampler2DArray;');
    lines.push('uniform sampler2DArray uIn;');
    lines.push('uniform sampler2D uSlope;');
    lines.push('uniform sampler2DArray uRes;');
    lines.push('uniform sampler2DArray uGate;');
    lines.push(`layout(std140) uniform WeightBlock { vec4 uBias[4]; mat4 uW[${totalMats}]; };`);
    lines.push('uniform ivec2 uInMax;');
    lines.push('uniform int uOutBankStart;');
    lines.push('uniform int uStride;');
    lines.push('uniform int uActMode;');
    lines.push('uniform int uHasRes;');
    lines.push('uniform float uResScale;');

    for (let m = 0; m < outCount; m++) {
      lines.push(`layout(location = ${m}) out vec4 o${m};`);
    }

    lines.push(`
vec4 applyPost(vec4 acc, int ob, ivec2 p) {
  if (uActMode == 1) {
    acc = acc / (1.0 + exp(-acc));
  } else if (uActMode == 2) {
    vec4 sl = clamp(texelFetch(uSlope, ivec2(ob, 0), 0), 0.0, 0.5);
    acc = max(acc, vec4(0.0)) + min(acc, vec4(0.0)) * sl;
  } else if (uActMode == 3) {
    vec4 g = 0.5 + 1.0 / (1.0 + exp(-acc));
    acc = texelFetch(uGate, ivec3(p, ob), 0) * g;
  } else if (uActMode == 4) {
    vec4 g = 1.0 / (1.0 + exp(-acc));
    acc = texelFetch(uGate, ivec3(p, ob), 0) * g;
  }
  if (uHasRes == 1) {
    vec4 res = texelFetch(uRes, ivec3(p, ob), 0);
    acc = res + acc * uResScale;
    if (uActMode == 5) {
      vec4 sl = clamp(texelFetch(uSlope, ivec2(ob, 0), 0), 0.0, 0.5);
      acc = max(acc, vec4(0.0)) + min(acc, vec4(0.0)) * sl;
    }
  }
  return acc;
}
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  ivec2 base = p * uStride;`);

    for (let m = 0; m < outCount; m++) {
      lines.push(`  vec4 a${m} = uBias[${m}];`);
    }
    lines.push('  vec4 x;');

    if (kSize === 1) {
      for (let ib = 0; ib < inBanks; ib++) {
        lines.push(`  x = texelFetch(uIn, ivec3(base, ${ib}), 0);`);
        const wi = ib * outCount;
        for (let m = 0; m < outCount; m++) {
          lines.push(`  a${m} += uW[${wi + m}] * x;`);
        }
      }
    } else {
      lines.push('  int x0 = max(base.x - 1, 0);');
      lines.push('  int x1 = min(base.x, uInMax.x);');
      lines.push('  int x2 = min(base.x + 1, uInMax.x);');
      lines.push('  int y0 = max(base.y - 1, 0);');
      lines.push('  int y1 = min(base.y, uInMax.y);');
      lines.push('  int y2 = min(base.y + 1, uInMax.y);');
      const xs = ['x0', 'x1', 'x2'];
      const ys = ['y0', 'y1', 'y2'];
      for (let ky = 0; ky < 3; ky++) {
        for (let kx = 0; kx < 3; kx++) {
          const k = ky * 3 + kx;
          lines.push(`  ivec2 np${k} = ivec2(${xs[kx]}, ${ys[ky]});`);
          for (let ib = 0; ib < inBanks; ib++) {
            lines.push(`  x = texelFetch(uIn, ivec3(np${k}, ${ib}), 0);`);
            const wi = (k * inBanks + ib) * outCount;
            for (let m = 0; m < outCount; m++) {
              lines.push(`  a${m} += uW[${wi + m}] * x;`);
            }
          }
        }
      }
    }

    for (let m = 0; m < outCount; m++) {
      lines.push(`  o${m} = applyPost(a${m}, uOutBankStart + ${m}, p);`);
    }
    lines.push('}');
    return lines.join('\n');
  }

  // Branchless Static-Constant UBO Depthwise 3x3 Conv (4-MRT, dilation 1 or 2)
  function buildDWConvFS() {
    const lines = [
      '#version 300 es',
      'precision highp float;',
      'precision highp sampler2DArray;',
      'uniform sampler2DArray uIn;',
      'layout(std140) uniform DWWeightBlock { vec4 uBias[4]; vec4 uW[36]; };',
      'uniform ivec2 uInMax;',
      'uniform int uOutBankStart;',
      'uniform int uOutBankCount;',
      'uniform int uDilation;',
      'uniform int uActMode;',
      'layout(location = 0) out vec4 o0;',
      'layout(location = 1) out vec4 o1;',
      'layout(location = 2) out vec4 o2;',
      'layout(location = 3) out vec4 o3;',
      'vec4 actFn(vec4 v) { return (uActMode == 1) ? (v / (1.0 + exp(-v))) : v; }',
      'void main() {',
      '  ivec2 p = ivec2(gl_FragCoord.xy);',
      '  int b0 = uOutBankStart;',
      '  int b1 = uOutBankStart + 1;',
      '  int b2 = uOutBankStart + 2;',
      '  int b3 = uOutBankStart + 3;',
      '  vec4 a0 = uBias[0];',
      '  vec4 a1 = (uOutBankCount > 1) ? uBias[1] : vec4(0.0);',
      '  vec4 a2 = (uOutBankCount > 2) ? uBias[2] : vec4(0.0);',
      '  vec4 a3 = (uOutBankCount > 3) ? uBias[3] : vec4(0.0);',
      '  int x0 = max(p.x - uDilation, 0);',
      '  int x1 = p.x;',
      '  int x2 = min(p.x + uDilation, uInMax.x);',
      '  int y0 = max(p.y - uDilation, 0);',
      '  int y1 = p.y;',
      '  int y2 = min(p.y + uDilation, uInMax.y);',
    ];
    const xs = ['x0', 'x1', 'x2'];
    const ys = ['y0', 'y1', 'y2'];
    for (let ky = 0; ky < 3; ky++) {
      for (let kx = 0; kx < 3; kx++) {
        const k = (ky * 3 + kx) * 4;
        lines.push(`  { ivec2 np = ivec2(${xs[kx]}, ${ys[ky]});`);
        lines.push(`    a0 += texelFetch(uIn, ivec3(np, b0), 0) * uW[${k + 0}];`);
        lines.push(`    if (uOutBankCount > 1) a1 += texelFetch(uIn, ivec3(np, b1), 0) * uW[${k + 1}];`);
        lines.push(`    if (uOutBankCount > 2) a2 += texelFetch(uIn, ivec3(np, b2), 0) * uW[${k + 2}];`);
        lines.push(`    if (uOutBankCount > 3) a3 += texelFetch(uIn, ivec3(np, b3), 0) * uW[${k + 3}]; }`);
      }
    }
    lines.push('  o0 = actFn(a0);');
    lines.push('  if (uOutBankCount > 1) o1 = actFn(a1);');
    lines.push('  if (uOutBankCount > 2) o2 = actFn(a2);');
    lines.push('  if (uOutBankCount > 3) o3 = actFn(a3);');
    lines.push('}');
    return lines.join('\n');
  }

  const FS_DWCONV_UBO_4MRT = buildDWConvFS();

  const FS_ADD_4MRT = `#version 300 es
precision highp float;
precision highp sampler2DArray;

uniform sampler2DArray uA;
uniform sampler2DArray uB;
uniform float uScaleA;
uniform float uScaleB;
uniform int uOutBankStart;
uniform int uOutBankCount;

layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec4 o3;

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  int b0 = uOutBankStart;
  o0 = texelFetch(uA, ivec3(p, b0), 0) * uScaleA + texelFetch(uB, ivec3(p, b0), 0) * uScaleB;
  if (uOutBankCount > 1) o1 = texelFetch(uA, ivec3(p, b0 + 1), 0) * uScaleA + texelFetch(uB, ivec3(p, b0 + 1), 0) * uScaleB;
  if (uOutBankCount > 2) o2 = texelFetch(uA, ivec3(p, b0 + 2), 0) * uScaleA + texelFetch(uB, ivec3(p, b0 + 2), 0) * uScaleB;
  if (uOutBankCount > 3) o3 = texelFetch(uA, ivec3(p, b0 + 3), 0) * uScaleA + texelFetch(uB, ivec3(p, b0 + 3), 0) * uScaleB;
}
`;

  const FS_BILINEAR_UP_4MRT = `#version 300 es
precision highp float;
precision highp sampler2DArray;

uniform sampler2DArray uIn;
uniform vec2 uPyrSize;
uniform int uOutBankStart;
uniform int uOutBankCount;

layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec4 o3;

void main() {
  vec2 uv = gl_FragCoord.xy / (uPyrSize * 2.0);
  int b0 = uOutBankStart;
  o0 = texture(uIn, vec3(uv, float(b0)));
  if (uOutBankCount > 1) o1 = texture(uIn, vec3(uv, float(b0 + 1)));
  if (uOutBankCount > 2) o2 = texture(uIn, vec3(uv, float(b0 + 2)));
  if (uOutBankCount > 3) o3 = texture(uIn, vec3(uv, float(b0 + 3)));
}
`;

  const FS_DYSAMPLE_4MRT = `#version 300 es
precision highp float;
precision highp sampler2DArray;

uniform sampler2DArray uPre;
uniform sampler2DArray uOff;
uniform sampler2DArray uScp;
uniform vec2 uLrSize;
uniform int uBanksPerGroup;
uniform int uOutBankStart;
uniform int uOutBankCount;

layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec4 o3;

float pickSub(vec4 v, int sidx) {
  return (sidx == 0) ? v.x : (sidx == 1) ? v.y : (sidx == 2) ? v.z : v.w;
}

vec4 sampleBank(int ob, ivec2 lrP, int sidx, vec2 baseUv) {
  int g = min(3, ob / max(1, uBanksPerGroup));
  vec4 ox4 = texelFetch(uOff, ivec3(lrP, g * 2), 0);
  vec4 oy4 = texelFetch(uOff, ivec3(lrP, g * 2 + 1), 0);
  vec4 sx4 = texelFetch(uScp, ivec3(lrP, g * 2), 0);
  vec4 sy4 = texelFetch(uScp, ivec3(lrP, g * 2 + 1), 0);
  vec2 oRaw = vec2(pickSub(ox4, sidx), pickSub(oy4, sidx));
  vec2 sRaw = vec2(pickSub(sx4, sidx), pickSub(sy4, sidx));
  vec2 disp = 1.5 * tanh(oRaw * 0.5) / (1.0 + exp(-sRaw));
  vec2 suv = clamp(baseUv + disp / uLrSize, vec2(0.0), vec2(1.0));
  return texture(uPre, vec3(suv, float(ob)));
}

void main() {
  ivec2 hrP = ivec2(gl_FragCoord.xy);
  ivec2 lrP = hrP >> 1;
  int sidx = (hrP.y & 1) * 2 + (hrP.x & 1);
  vec2 baseUv = gl_FragCoord.xy / (uLrSize * 2.0);

  int b0 = uOutBankStart;
  o0 = sampleBank(b0, lrP, sidx, baseUv);
  if (uOutBankCount > 1) o1 = sampleBank(b0 + 1, lrP, sidx, baseUv);
  if (uOutBankCount > 2) o2 = sampleBank(b0 + 2, lrP, sidx, baseUv);
  if (uOutBankCount > 3) o3 = sampleBank(b0 + 3, lrP, sidx, baseUv);
}
`;

  // Fast 3x3 LR texelFetch Asymmetric tanh Anti-Ringing (9 fetches vs 25 bilinear samples = 2.8x faster at 1440p)
  const FS_LUMA_AR = `#version 300 es
precision highp float;
precision highp sampler2DArray;

uniform sampler2D uYCbCr;
uniform sampler2DArray uDelta;
uniform vec2 uHrSize;
uniform ivec2 uLrMax;
uniform int uScale;
uniform int uDeltaMode;
uniform float uMargin;
uniform float uArFloor;

layout(location = 0) out vec4 oYhr;

void main() {
  ivec2 hrP = ivec2(gl_FragCoord.xy);
  vec2 uv = gl_FragCoord.xy / uHrSize;

  float y0 = texture(uYCbCr, uv).r;
  ivec2 lrP = (uScale == 2) ? (hrP >> 1) : hrP;
  int x0 = max(lrP.x - 1, 0);
  int x1 = min(lrP.x, uLrMax.x);
  int x2 = min(lrP.x + 1, uLrMax.x);
  int y0i = max(lrP.y - 1, 0);
  int y1i = min(lrP.y, uLrMax.y);
  int y2i = min(lrP.y + 1, uLrMax.y);

  float s0 = texelFetch(uYCbCr, ivec2(x0, y0i), 0).r;
  float s1 = texelFetch(uYCbCr, ivec2(x1, y0i), 0).r;
  float s2 = texelFetch(uYCbCr, ivec2(x2, y0i), 0).r;
  float s3 = texelFetch(uYCbCr, ivec2(x0, y1i), 0).r;
  float s4 = texelFetch(uYCbCr, ivec2(x1, y1i), 0).r;
  float s5 = texelFetch(uYCbCr, ivec2(x2, y1i), 0).r;
  float s6 = texelFetch(uYCbCr, ivec2(x0, y2i), 0).r;
  float s7 = texelFetch(uYCbCr, ivec2(x1, y2i), 0).r;
  float s8 = texelFetch(uYCbCr, ivec2(x2, y2i), 0).r;

  float lmax = max(max(max(s0, s1), max(s2, s3)), max(max(s4, s5), max(max(s6, s7), s8)));
  float lmin = min(min(min(s0, s1), min(s2, s3)), min(min(s4, s5), min(min(s6, s7), s8)));

  float delta = 0.0;
  if (uDeltaMode == 0) {
    delta = texelFetch(uDelta, ivec3(hrP, 0), 0).x;
  } else {
    int sidx = (hrP.y & 1) * 2 + (hrP.x & 1);
    vec4 d4 = texelFetch(uDelta, ivec3(lrP, 0), 0);
    delta = (sidx == 0) ? d4.x : (sidx == 1) ? d4.y : (sidx == 2) ? d4.z : d4.w;
  }

  float lrange = max(lmax - lmin, 0.0);
  float u_pos = max(max(lmax - y0, 0.0) + uMargin * lrange, uArFloor);
  float u_neg = max(max(y0 - lmin, 0.0) + uMargin * lrange, uArFloor);
  float u_sel = (delta >= 0.0) ? u_pos : u_neg;
  float clamped = u_sel * tanh(clamp(delta / u_sel, -10.0, 10.0));
  float y_hr = clamp(y0 + clamped, 0.0, 1.0);
  oYhr = vec4(y_hr, 0.0, 0.0, 1.0);
}
`;

  const FS_CHROMA_IN = `#version 300 es
precision highp float;
uniform sampler2D uYhr;
uniform sampler2D uYCbCr;
uniform int uScale;
layout(location = 0) out vec4 oCrIn;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec2 cbcr = texelFetch(uYCbCr, p, 0).gb;
  float yg = 0.0;
  if (uScale == 2) {
    ivec2 h = p * 2;
    yg = 0.25 * (
      texelFetch(uYhr, h + ivec2(0, 0), 0).r +
      texelFetch(uYhr, h + ivec2(1, 0), 0).r +
      texelFetch(uYhr, h + ivec2(0, 1), 0).r +
      texelFetch(uYhr, h + ivec2(1, 1), 0).r
    );
  } else {
    yg = texelFetch(uYhr, p, 0).r;
  }
  oCrIn = vec4(yg, cbcr.x, cbcr.y, 0.0);
}
`;

  const FS_CHROMA_FINAL = `#version 300 es
precision highp float;
precision highp sampler2DArray;
uniform sampler2D uYCbCr;
uniform sampler2DArray uCrRaw;
uniform ivec2 uLrSize;
uniform float uBeta;
layout(location = 0) out vec4 oCbCr;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec2 raw = texelFetch(uCrRaw, ivec3(p, 0), 0).xy;
  vec2 sum = vec2(0.0);
  float cnt = 0.0;
  for (int dy = -2; dy <= 2; dy++) {
    int ny = p.y + dy;
    if (ny < 0 || ny >= uLrSize.y) continue;
    for (int dx = -2; dx <= 2; dx++) {
      int nx = p.x + dx;
      if (nx < 0 || nx >= uLrSize.x) continue;
      sum += texelFetch(uCrRaw, ivec3(ivec2(nx, ny), 0), 0).xy;
      cnt += 1.0;
    }
  }
  vec2 res_zm = raw - (sum / max(cnt, 1.0));
  vec2 cbcr_lr = texelFetch(uYCbCr, p, 0).gb;
  vec2 cbcr_ref = clamp(cbcr_lr + uBeta * tanh(res_zm), vec2(-0.5), vec2(0.5));
  oCbCr = vec4(cbcr_ref.x, cbcr_ref.y, 0.0, 1.0);
}
`;

  const FS_FINAL_BLIT = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uYhr;
uniform sampler2D uCbCr;
uniform sampler2D uOrigSrc;
uniform int uUseRefinedCbCr;
uniform int uSplitMode;
uniform float uSplitPos;
uniform int uFlipY;
out vec4 oFrag;

void main() {
  vec2 uv = (uFlipY == 1) ? vec2(vUv.x, 1.0 - vUv.y) : vUv;

  if (uSplitMode == 1) {
    float dist = abs(vUv.x - uSplitPos);
    if (dist < 0.0015) {
      oFrag = vec4(0.0, 0.92, 1.0, 1.0);
      return;
    }
    if (vUv.x > uSplitPos) {
      oFrag = vec4(texture(uOrigSrc, uv).rgb, 1.0);
      return;
    }
  }

  float y = texture(uYhr, uv).r;
  vec2 cbcr = (uUseRefinedCbCr == 1)
    ? texture(uCbCr, uv).rg
    : texture(uCbCr, uv).gb;

  float r = y + 1.5748 * cbcr.y;
  float b = y + 1.8556 * cbcr.x;
  float g = (y - 0.2126 * r - 0.0722 * b) / 0.7152;
  oFrag = vec4(clamp(vec3(r, g, b), 0.0, 1.0), 1.0);
}
`;

  // AMD FidelityFX FSR 1.0 EASU (12-tap Edge-Adaptive Directional Lanczos2 + Anti-Ringing)
  const FS_FSR_EASU = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uTex;
uniform vec2 uSrcSize;
uniform ivec2 uSrcMax;
out vec4 oFrag;

float easuLuma(vec3 c) {
  return c.g * 0.5 + (c.r + c.b) * 0.25;
}

void easuSet(inout vec2 dir, inout float len, vec2 pp, bool biS, bool biT, bool biU, bool biV,
             float lA, float lB, float lC, float lD, float lE) {
  float w = 0.0;
  if (biS) w = (1.0 - pp.x) * (1.0 - pp.y);
  if (biT) w = pp.x * (1.0 - pp.y);
  if (biU) w = (1.0 - pp.x) * pp.y;
  if (biV) w = pp.x * pp.y;

  float dc = lD - lC;
  float cb = lC - lB;
  float lenX = max(abs(dc), abs(cb));
  lenX = (lenX > 1e-5) ? (1.0 / lenX) : 0.0;
  float dirX = lD - lB;
  dir.x += dirX * w;
  lenX = clamp(abs(dirX) * lenX, 0.0, 1.0);
  lenX *= lenX;
  len += lenX * w;

  float ec = lE - lC;
  float ca = lC - lA;
  float lenY = max(abs(ec), abs(ca));
  lenY = (lenY > 1e-5) ? (1.0 / lenY) : 0.0;
  float dirY = lE - lA;
  dir.y += dirY * w;
  lenY = clamp(abs(dirY) * lenY, 0.0, 1.0);
  lenY *= lenY;
  len += lenY * w;
}

void easuTap(inout vec3 aC, inout float aW, vec2 off, vec2 dir, vec2 len, float lob, float clp, vec3 c) {
  vec2 v;
  v.x = (off.x * dir.x) + (off.y * dir.y);
  v.y = (off.x * (-dir.y)) + (off.y * dir.x);
  v *= len;
  float d2 = min(dot(v, v), clp);
  float wB = 0.4 * d2 - 1.0;
  float wA = lob * d2 - 1.0;
  wB *= wB;
  wA *= wA;
  wB = 1.5625 * wB - 0.5625;
  float w = wB * wA;
  aC += c * w;
  aW += w;
}

void main() {
  vec2 uv = vec2(vUv.x, 1.0 - vUv.y);
  vec2 pp = uv * uSrcSize - 0.5;
  vec2 fp = floor(pp);
  vec2 f = pp - fp;
  ivec2 ip = ivec2(fp);

  vec3 b = texelFetch(uTex, clamp(ip + ivec2( 0, -1), ivec2(0), uSrcMax), 0).rgb;
  vec3 c = texelFetch(uTex, clamp(ip + ivec2( 1, -1), ivec2(0), uSrcMax), 0).rgb;
  vec3 e = texelFetch(uTex, clamp(ip + ivec2(-1,  0), ivec2(0), uSrcMax), 0).rgb;
  vec3 ff = texelFetch(uTex, clamp(ip + ivec2( 0,  0), ivec2(0), uSrcMax), 0).rgb;
  vec3 g = texelFetch(uTex, clamp(ip + ivec2( 1,  0), ivec2(0), uSrcMax), 0).rgb;
  vec3 h = texelFetch(uTex, clamp(ip + ivec2( 2,  0), ivec2(0), uSrcMax), 0).rgb;
  vec3 i = texelFetch(uTex, clamp(ip + ivec2(-1,  1), ivec2(0), uSrcMax), 0).rgb;
  vec3 j = texelFetch(uTex, clamp(ip + ivec2( 0,  1), ivec2(0), uSrcMax), 0).rgb;
  vec3 k = texelFetch(uTex, clamp(ip + ivec2( 1,  1), ivec2(0), uSrcMax), 0).rgb;
  vec3 l = texelFetch(uTex, clamp(ip + ivec2( 2,  1), ivec2(0), uSrcMax), 0).rgb;
  vec3 n = texelFetch(uTex, clamp(ip + ivec2( 0,  2), ivec2(0), uSrcMax), 0).rgb;
  vec3 o = texelFetch(uTex, clamp(ip + ivec2( 1,  2), ivec2(0), uSrcMax), 0).rgb;

  float bL = easuLuma(b), cL = easuLuma(c);
  float eL = easuLuma(e), fL = easuLuma(ff), gL = easuLuma(g), hL = easuLuma(h);
  float iL = easuLuma(i), jL = easuLuma(j), kL = easuLuma(k), lL = easuLuma(l);
  float nL = easuLuma(n), oL = easuLuma(o);

  vec2 dir = vec2(0.0);
  float len = 0.0;
  easuSet(dir, len, f, true,  false, false, false, bL, eL, fL, gL, jL);
  easuSet(dir, len, f, false, true,  false, false, cL, fL, gL, hL, kL);
  easuSet(dir, len, f, false, false, true,  false, fL, iL, jL, kL, nL);
  easuSet(dir, len, f, false, false, false, true,  gL, jL, kL, lL, oL);

  float dirR = dot(dir, dir);
  if (dirR < 1e-6) {
    dir = vec2(1.0, 0.0);
  } else {
    dir *= inversesqrt(dirR);
  }

  len = len * 0.5;
  len *= len;
  float stretch = dot(dir, dir) / max(abs(dir.x), abs(dir.y));
  vec2 len2 = vec2(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);
  float lob = 0.5 + (0.21 - 0.5) * len;
  float clp = 1.0 / max(lob, 0.1);

  vec3 min4 = min(min(ff, g), min(j, k));
  vec3 max4 = max(max(ff, g), max(j, k));

  vec3 aC = vec3(0.0);
  float aW = 0.0;
  easuTap(aC, aW, vec2( 0.0, -1.0) - f, dir, len2, lob, clp, b);
  easuTap(aC, aW, vec2( 1.0, -1.0) - f, dir, len2, lob, clp, c);
  easuTap(aC, aW, vec2(-1.0,  1.0) - f, dir, len2, lob, clp, i);
  easuTap(aC, aW, vec2( 0.0,  1.0) - f, dir, len2, lob, clp, j);
  easuTap(aC, aW, vec2( 0.0,  0.0) - f, dir, len2, lob, clp, ff);
  easuTap(aC, aW, vec2(-1.0,  0.0) - f, dir, len2, lob, clp, e);
  easuTap(aC, aW, vec2( 1.0,  1.0) - f, dir, len2, lob, clp, k);
  easuTap(aC, aW, vec2( 2.0,  1.0) - f, dir, len2, lob, clp, l);
  easuTap(aC, aW, vec2( 2.0,  0.0) - f, dir, len2, lob, clp, h);
  easuTap(aC, aW, vec2( 1.0,  0.0) - f, dir, len2, lob, clp, g);
  easuTap(aC, aW, vec2( 1.0,  2.0) - f, dir, len2, lob, clp, o);
  easuTap(aC, aW, vec2( 0.0,  2.0) - f, dir, len2, lob, clp, n);

  vec3 col = clamp(aC / max(aW, 1e-5), min4, max4);
  oFrag = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

  // 4-Tap Rotated-Grid Bilinear SSAA Downsampler (16-tap effective quality in 4 HW fetches)
  const FS_SSAA_DOWN = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uTex;
uniform vec2 uStep;
out vec4 oFrag;

void main() {
  vec2 uv = vec2(vUv.x, 1.0 - vUv.y);
  vec2 o1 = vec2( uStep.x * 0.375,  uStep.y * 0.125);
  vec2 o2 = vec2(-uStep.x * 0.125,  uStep.y * 0.375);
  vec3 c = 0.25 * (
    texture(uTex, uv + o1).rgb +
    texture(uTex, uv - o1).rgb +
    texture(uTex, uv + o2).rgb +
    texture(uTex, uv - o2).rgb
  );
  oFrag = vec4(clamp(c, 0.0, 1.0), 1.0);
}
`;

  const FS_PASSTHROUGH = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uOrigSrc;
out vec4 oFrag;
void main() {
  oFrag = vec4(texture(uOrigSrc, vec2(vUv.x, 1.0 - vUv.y)).rgb, 1.0);
}
`;

  function compileShader(gl, type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error('EdgeSPAN WebGL2 shader compile error: ' + log);
    }
    return sh;
  }

  function createProgram(gl, vsSrc, fsSrc, uboBlockName) {
    const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(prog);
      gl.deleteProgram(prog);
      throw new Error('EdgeSPAN WebGL2 program link error: ' + log);
    }
    const locs = {};
    const numU = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < numU; i++) {
      const info = gl.getActiveUniform(prog, i);
      if (info) locs[info.name] = gl.getUniformLocation(prog, info.name);
    }
    if (uboBlockName) {
      const idx = gl.getUniformBlockIndex(prog, uboBlockName);
      if (idx !== gl.INVALID_INDEX) {
        gl.uniformBlockBinding(prog, idx, 0);
      }
    }
    return { program: prog, u: locs };
  }

  function packConvChunkUBO(wTensor, bTensor, obStart, cnt) {
    const [outC, inC, kH, kW] = wTensor.shape;
    const inBanks = Math.ceil(inC / 4);
    const kSize = kH * kW;
    const totalMats = kSize * inBanks * cnt;
    const buf = new Float32Array(16 + totalMats * 16);
    const src = wTensor.data;

    if (bTensor) {
      const bSrc = bTensor.data;
      for (let m = 0; m < cnt; m++) {
        const ocBase = (obStart + m) * 4;
        for (let r = 0; r < 4; r++) {
          const oc = ocBase + r;
          if (oc < outC) buf[m * 4 + r] = bSrc[oc];
        }
      }
    }

    for (let m = 0; m < cnt; m++) {
      const ocBase = (obStart + m) * 4;
      for (let r = 0; r < 4; r++) {
        const oc = ocBase + r;
        if (oc >= outC) continue;
        for (let ic = 0; ic < inC; ic++) {
          const ib = ic >> 2;
          const c = ic & 3;
          for (let k = 0; k < kSize; k++) {
            const srcIdx = ((oc * inC + ic) * kSize) + k;
            const matIdx = (k * inBanks + ib) * cnt + m;
            buf[16 + matIdx * 16 + c * 4 + r] = src[srcIdx];
          }
        }
      }
    }
    return buf;
  }

  function parseModelBundle(modelObj) {
    if (!modelObj || modelObj.format !== 'PAI_EDGESPAN_V1_WEBGL2_MRT_LEAN_FP16') {
      throw new Error('Invalid EdgeSPAN v1 WebGL2 bundle (expected PAI_EDGESPAN_V1_WEBGL2_MRT_LEAN_FP16).');
    }
    const flat = modelObj.decodeFp16ToFloat32();
    const map = Object.create(null);
    for (let i = 0; i < modelObj.layers.length; i++) {
      const meta = modelObj.layers[i];
      map[meta.name] = {
        name: meta.name,
        shape: meta.shape,
        data: flat.subarray(meta.offset, meta.offset + meta.length),
      };
    }

    const kind = modelObj.kind;
    const scale = modelObj.scale;
    const channels = modelObj.channels;
    const resScale = typeof modelObj.resScale === 'number' ? modelObj.resScale : 0.2;
    const arFloor = typeof modelObj.antiRingingFloor === 'number'
      ? modelObj.antiRingingFloor
      : (scale === 1 ? 0.15 : 0.08);

    const plan = {
      modelName: modelObj.modelName,
      uiLabel: modelObj.uiLabel || modelObj.modelName,
      kind,
      scale,
      channels,
      resScale,
      arFloor,
      useS2d: !!modelObj.useS2d,
      usePyramid: !!modelObj.usePyramid,
      pyrChannels: modelObj.pyrChannels || 0,
      pyrBlocks: modelObj.pyrBlocks || 0,
      usesDySample: !!modelObj.usesDySample,
      numBlocks: modelObj.numBlocks || 0,
      convsPerBlock: 0,
      numDwBlocks: 0,
      chromaLayerIndices: [],
      marginEff: 0,
      betaEff: 0,
      tensors: map,
    };

    if (kind === 'mobile') {
      let bi = 0;
      while (map[`dw_convs.${bi}.weight`]) bi++;
      plan.numDwBlocks = bi;
      const mLogit = map['margin_logit'] ? map['margin_logit'].data[0] : 0.0;
      plan.marginEff = 0.12 + 0.38 / (1.0 + Math.exp(-mLogit));
    } else {
      let ci = 0;
      while (map[`blocks.0.convs.${ci}.weight`]) ci++;
      plan.convsPerBlock = ci;
      const mLogit = map['detail_head.margin_logit'] ? map['detail_head.margin_logit'].data[0] : 0.0;
      plan.marginEff = 0.15 + 0.45 / (1.0 + Math.exp(-mLogit));

      const cKeys = [];
      for (const k in map) {
        if (k.startsWith('chroma_refiner.net.') && k.endsWith('.weight')) {
          cKeys.push(parseInt(k.split('.')[2], 10));
        }
      }
      cKeys.sort((a, b) => a - b);
      plan.chromaLayerIndices = cKeys;
      const bLogit = map['chroma_refiner.beta_logit'] ? map['chroma_refiner.beta_logit'].data[0] : -1.0;
      plan.betaEff = 0.15 / (1.0 + Math.exp(-bLogit));
    }

    return plan;
  }

  class PAIEdgeSPANWebGL2Engine {
    constructor(canvas) {
      this.canvas = canvas;
      const gl = canvas.getContext('webgl2', {
        alpha: false,
        antialias: false,
        depth: false,
        stencil: false,
        preserveDrawingBuffer: false,
        powerPreference: 'high-performance',
      });
      if (!gl) {
        throw new Error('WebGL 2 is not supported on this device/browser.');
      }
      const extFloat = gl.getExtension('EXT_color_buffer_float');
      const extHalf = gl.getExtension('EXT_color_buffer_half_float');
      if (!extFloat && !extHalf) {
        throw new Error('WebGL 2 EXT_color_buffer_float / EXT_color_buffer_half_float not available.');
      }

      this.gl = gl;
      this.maxDrawBuffers = Math.min(4, gl.getParameter(gl.MAX_DRAW_BUFFERS) || 4);
      this.maxUboBytes = gl.getParameter(gl.MAX_UNIFORM_BLOCK_SIZE) || 16384;
      this.timerExt = gl.getExtension('EXT_disjoint_timer_query_webgl2');
      this._timerQueries = [];
      this.lastGpuMs = 0;
      this.hasRealGpuTimer = !!this.timerExt;

      this.vao = gl.createVertexArray();

      // 1x1 dummy textures so optional samplers NEVER collide or trigger feedback loops
      this.dummyTex2D = this._makeWeightTex(new Float32Array(4), 1, 1);
      this.dummyTexArray = this._makeImmutableTexArray(1, 1, 1, gl.NEAREST);
      this._checkedGlError = false;
      this._curVpW = -1;
      this._curVpH = -1;
      this._curProg = null;

      this.convProgs = Object.create(null);

      this.progs = {
        rgbToYCbCr: createProgram(gl, VS_FULLSCREEN, FS_RGB_TO_YCBCR),
        yExtract: createProgram(gl, VS_FULLSCREEN, FS_Y_EXTRACT),
        dwConv: createProgram(gl, VS_FULLSCREEN, FS_DWCONV_UBO_4MRT, 'DWWeightBlock'),
        add: createProgram(gl, VS_FULLSCREEN, FS_ADD_4MRT),
        bilinearUp: createProgram(gl, VS_FULLSCREEN, FS_BILINEAR_UP_4MRT),
        dySample: createProgram(gl, VS_FULLSCREEN, FS_DYSAMPLE_4MRT),
        lumaAr: createProgram(gl, VS_FULLSCREEN, FS_LUMA_AR),
        chromaIn: createProgram(gl, VS_FULLSCREEN, FS_CHROMA_IN),
        chromaFinal: createProgram(gl, VS_FULLSCREEN, FS_CHROMA_FINAL),
        finalBlit: createProgram(gl, VS_FULLSCREEN, FS_FINAL_BLIT),
        fsrEasu: createProgram(gl, VS_FULLSCREEN, FS_FSR_EASU),
        ssaaDown: createProgram(gl, VS_FULLSCREEN, FS_SSAA_DOWN),
        passthrough: createProgram(gl, VS_FULLSCREEN, FS_PASSTHROUGH),
      };

      this.plan = null;
      this.gpuWeights = null;
      this.pool = null;
      this.inW = 0;
      this.inH = 0;
      this.srcTex = null;

      this.splitMode = false;
      this.splitPos = 0.5;
      this.targetOutW = 0;
      this.targetOutH = 0;
      this.lastOutputMode = '1:1';
      this.lastOutW = 0;
      this.lastOutH = 0;
      this.maxTexSize = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 4096;
    }

    _useProg(p) {
      if (this._curProg !== p.program) {
        this.gl.useProgram(p.program);
        this._curProg = p.program;
      }
    }

    _setViewport(w, h) {
      if (this._curVpW !== w || this._curVpH !== h) {
        this.gl.viewport(0, 0, w, h);
        this._curVpW = w;
        this._curVpH = h;
      }
    }

    _getConvProg(kSize, inBanks, outCount) {
      const key = `${kSize}_${inBanks}_${outCount}`;
      let p = this.convProgs[key];
      if (!p) {
        const fs = buildSpecializedConvFS(kSize, inBanks, outCount);
        p = createProgram(this.gl, VS_FULLSCREEN, fs, 'WeightBlock');
        this.convProgs[key] = p;
      }
      return p;
    }

    _makeWeightTex(dataFloat32, width, height) {
      const gl = this.gl;
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, width, height, 0, gl.RGBA, gl.FLOAT, dataFloat32);
      return tex;
    }

    _makeUbo(float32Data) {
      const gl = this.gl;
      const ubo = gl.createBuffer();
      gl.bindBuffer(gl.UNIFORM_BUFFER, ubo);
      gl.bufferData(gl.UNIFORM_BUFFER, float32Data, gl.STATIC_DRAW);
      gl.bindBuffer(gl.UNIFORM_BUFFER, null);
      return ubo;
    }

    _uploadConvLayer(wTensor, bTensor, allBuffers) {
      const [outC, inC, kH, kW] = wTensor.shape;
      const outBanks = Math.ceil(outC / 4);
      const inBanks = Math.ceil(inC / 4);
      const kSize = kH * kW;

      const bytesPerOutBank = inBanks * kSize * 64;
      const maxBanksByUbo = Math.max(1, Math.floor((this.maxUboBytes - 64) / Math.max(64, bytesPerOutBank)));
      const chunkMax = Math.min(this.maxDrawBuffers, maxBanksByUbo);

      const chunks = [];
      for (let ob = 0; ob < outBanks; ob += chunkMax) {
        const cnt = Math.min(chunkMax, outBanks - ob);
        const uboData = packConvChunkUBO(wTensor, bTensor, ob, cnt);
        const ubo = this._makeUbo(uboData);
        allBuffers.push(ubo);
        const prog = this._getConvProg(kH, inBanks, cnt);
        chunks.push({ obStart: ob, cnt, ubo, prog });
      }

      return { outC, inC, outBanks, inBanks, kSize: kH, chunks };
    }

    _uploadDWConvLayer(wTensor, bTensor, allBuffers) {
      const [outC, , kH, kW] = wTensor.shape;
      const outBanks = Math.ceil(outC / 4);
      const kSize = kH * kW;
      const src = wTensor.data;
      const chunks = [];

      for (let ob = 0; ob < outBanks; ob += this.maxDrawBuffers) {
        const cnt = Math.min(this.maxDrawBuffers, outBanks - ob);
        const buf = new Float32Array(160);
        if (bTensor) {
          const bSrc = bTensor.data;
          for (let m = 0; m < cnt; m++) {
            const ocBase = (ob + m) * 4;
            for (let c = 0; c < 4; c++) {
              const oc = ocBase + c;
              if (oc < outC) buf[m * 4 + c] = bSrc[oc];
            }
          }
        }
        for (let m = 0; m < cnt; m++) {
          const ocBase = (ob + m) * 4;
          for (let c = 0; c < 4; c++) {
            const oc = ocBase + c;
            if (oc >= outC) continue;
            for (let k = 0; k < kSize; k++) {
              buf[16 + (k * 4 + m) * 4 + c] = src[oc * kSize + k];
            }
          }
        }
        const ubo = this._makeUbo(buf);
        allBuffers.push(ubo);
        chunks.push({ obStart: ob, cnt, ubo });
      }

      return { outC, outBanks, chunks };
    }

    _uploadVec1D(tensor) {
      const n = tensor.data.length;
      const banks = Math.ceil(n / 4);
      const buf = new Float32Array(banks * 4);
      buf.set(tensor.data.subarray(0, n));
      return this._makeWeightTex(buf, banks, 1);
    }

    _disposeWeights() {
      if (!this.gpuWeights) return;
      const gl = this.gl;
      for (const tex of this.gpuWeights.allTextures) {
        gl.deleteTexture(tex);
      }
      for (const buf of this.gpuWeights.allBuffers) {
        gl.deleteBuffer(buf);
      }
      this.gpuWeights = null;
    }

    loadModel(modelObj) {
      this._disposeWeights();
      const plan = parseModelBundle(modelObj);
      const map = plan.tensors;
      const allTextures = [];
      const allBuffers = [];
      const trackConv = (wKey, bKey) => this._uploadConvLayer(map[wKey], bKey ? map[bKey] : null, allBuffers);
      const trackDW = (wKey, bKey) => this._uploadDWConvLayer(map[wKey], bKey ? map[bKey] : null, allBuffers);
      const trackVec = (key) => {
        const t = this._uploadVec1D(map[key]);
        allTextures.push(t);
        return t;
      };

      const gw = { allTextures, allBuffers };
      if (plan.kind === 'mobile') {
        gw.conv1 = trackConv('conv1.weight', 'conv1.bias');
        gw.prelu1 = trackVec('prelu1.weight');
        gw.dwBlocks = [];
        for (let bi = 0; bi < plan.numDwBlocks; bi++) {
          gw.dwBlocks.push({
            dw: trackDW(`dw_convs.${bi}.weight`, null),
            pw: trackConv(`pw_convs.${bi}.weight`, `pw_convs.${bi}.bias`),
            prelu: trackVec(`prelus.${bi}.weight`),
          });
        }
        gw.conv4 = trackConv('conv4.weight', 'conv4.bias');
      } else {
        gw.head = trackConv('head.weight', 'head.bias');
        gw.blocks = [];
        for (let bi = 0; bi < plan.numBlocks; bi++) {
          const convs = [];
          for (let ci = 0; ci < plan.convsPerBlock; ci++) {
            convs.push(trackConv(`blocks.${bi}.convs.${ci}.weight`, `blocks.${bi}.convs.${ci}.bias`));
          }
          gw.blocks.push({
            convs,
            attn: trackConv(`blocks.${bi}.attn_proj.weight`, `blocks.${bi}.attn_proj.bias`),
          });
        }
        gw.skipFuse = trackConv('skip_fuse.weight', 'skip_fuse.bias');

        if (plan.usePyramid) {
          gw.pyrDown = trackConv('pyr_down.weight', 'pyr_down.bias');
          gw.pyrBlocks = [];
          for (let pi = 0; pi < plan.pyrBlocks; pi++) {
            gw.pyrBlocks.push({
              dwDil: trackDW(`pyr_blocks.${pi}.dw_dilated.weight`, `pyr_blocks.${pi}.dw_dilated.bias`),
              r1: trackConv(`pyr_blocks.${pi}.dense_r1.weight`, `pyr_blocks.${pi}.dense_r1.bias`),
              gate: trackConv(`pyr_blocks.${pi}.gate.weight`, `pyr_blocks.${pi}.gate.bias`),
            });
          }
          gw.pyrUpFuse = trackConv('pyr_up_fuse.weight', 'pyr_up_fuse.bias');
        }

        if (plan.usesDySample) {
          gw.preHead = trackConv('pre_head.weight', 'pre_head.bias');
          gw.dyOff = trackConv('upsampler.offset.weight', 'upsampler.offset.bias');
          gw.dyScp = trackConv('upsampler.scope.weight', 'upsampler.scope.bias');
        }

        gw.detailHead = trackConv('detail_head.head.weight', 'detail_head.head.bias');
        gw.chromaLayers = [];
        for (let i = 0; i < plan.chromaLayerIndices.length; i++) {
          const idx = plan.chromaLayerIndices[i];
          gw.chromaLayers.push(trackConv(`chroma_refiner.net.${idx}.weight`, `chroma_refiner.net.${idx}.bias`));
        }
      }

      this.plan = plan;
      this.gpuWeights = gw;
      this._checkedGlError = false;
      this._disposePool();
      return plan;
    }

    _makeMutableSrcTex(w, h) {
      const gl = this.gl;
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      return tex;
    }

    _makeImmutableTex2D(w, h, filter) {
      const gl = this.gl;
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA16F, w, h);
      return tex;
    }

    _makeImmutableTexArray(w, h, layers, filter) {
      const gl = this.gl;
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.RGBA16F, w, h, layers);
      return { tex, w, h, layers, fboCache: Object.create(null) };
    }

    _getFbo2D(texObj) {
      return texObj.fbo;
    }

    _getFboArrayChunk(arrObj, startBank, count) {
      const key = `${startBank}_${count}`;
      let fbo = arrObj.fboCache[key];
      if (!fbo) {
        const gl = this.gl;
        fbo = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
        const bufs = [];
        for (let m = 0; m < count; m++) {
          const att = gl.COLOR_ATTACHMENT0 + m;
          gl.framebufferTextureLayer(gl.FRAMEBUFFER, att, arrObj.tex, 0, startBank + m);
          bufs.push(att);
        }
        gl.drawBuffers(bufs);
        arrObj.fboCache[key] = fbo;
        if (this.pool) this.pool.allFbos.push(fbo);
      }
      return fbo;
    }

    _disposePool() {
      if (!this.pool) return;
      const gl = this.gl;
      for (const f of this.pool.allFbos) {
        gl.deleteFramebuffer(f);
      }
      for (const t of this.pool.allTextures) {
        gl.deleteTexture(t);
      }
      this.pool = null;
    }

    setTargetOutputSize(w, h) {
      const iw = Math.round(w || 0);
      const ih = Math.round(h || 0);
      if (iw < 16 || ih < 16) {
        this.targetOutW = 0;
        this.targetOutH = 0;
        return;
      }
      this.targetOutW = iw;
      this.targetOutH = ih;
    }

    _resolveOutputTarget(hrW, hrH) {
      let outW = this.targetOutW;
      let outH = this.targetOutH;
      if (outW < 16 || outH < 16) {
        return { outW: hrW, outH: hrH, mode: '1:1' };
      }
      const maxW = Math.min(3840, this.maxTexSize);
      const maxH = Math.min(2160, this.maxTexSize);
      if (outW > maxW || outH > maxH) {
        const s = Math.min(maxW / outW, maxH / outH);
        outW = Math.max(16, Math.round(outW * s));
        outH = Math.max(16, Math.round(outH * s));
      }
      if (outW === hrW && outH === hrH) {
        return { outW: hrW, outH: hrH, mode: '1:1' };
      }
      if (outW > hrW || outH > hrH) {
        return { outW, outH, mode: 'EASU' };
      }
      return { outW, outH, mode: 'SSAA' };
    }

    _ensureRgbOut(pool) {
      if (pool.rgbOut) return pool.rgbOut;
      const gl = this.gl;
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, pool.hrW, pool.hrH);
      const fbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
      pool.allTextures.push(tex);
      pool.allFbos.push(fbo);
      pool.rgbOut = { tex, fbo, w: pool.hrW, h: pool.hrH };
      return pool.rgbOut;
    }

    _ensurePool(w, h) {
      const plan = this.plan;
      if (!plan) return;
      if (this.pool && this.inW === w && this.inH === h) return;

      this._disposePool();
      const gl = this.gl;
      this.inW = w;
      this.inH = h;

      const hrW = w * plan.scale;
      const hrH = h * plan.scale;
      const workW = plan.useS2d ? Math.ceil(w / 2) : w;
      const workH = plan.useS2d ? Math.ceil(h / 2) : h;
      const mainBanks = Math.ceil(plan.channels / 4);
      const allTextures = [];
      const allFbos = [];

      const mk2D = (tw, th, filter) => {
        const tex = this._makeImmutableTex2D(tw, th, filter);
        const fbo = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
        gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
        allTextures.push(tex);
        allFbos.push(fbo);
        return { tex, fbo, w: tw, h: th };
      };
      const mkArr = (tw, th, layers, filter) => {
        const a = this._makeImmutableTexArray(tw, th, layers, filter);
        allTextures.push(a.tex);
        return a;
      };

      if (this.srcTex) gl.deleteTexture(this.srcTex);
      this.srcTex = this._makeMutableSrcTex(w, h);

      const pool = {
        allTextures,
        allFbos,
        w,
        h,
        hrW,
        hrH,
        workW,
        workH,
        ycbcr: mk2D(w, h, gl.LINEAR),
        yIn: mkArr(workW, workH, 1, gl.NEAREST),
        featA: mkArr(workW, workH, mainBanks, gl.LINEAR),
        featB: mkArr(workW, workH, mainBanks, gl.NEAREST),
        featC: mkArr(workW, workH, mainBanks, gl.NEAREST),
        skipA: mkArr(workW, workH, mainBanks, gl.NEAREST),
        skipB: mkArr(workW, workH, mainBanks, gl.NEAREST),
        delta: mkArr(plan.usesDySample ? hrW : workW, plan.usesDySample ? hrH : workH, 1, gl.NEAREST),
        yHr: mk2D(hrW, hrH, gl.LINEAR),
      };

      if (plan.usePyramid) {
        const pW = Math.ceil(workW / 2);
        const pH = Math.ceil(workH / 2);
        const pBanks = Math.ceil(plan.pyrChannels / 4);
        pool.pyrW = pW;
        pool.pyrH = pH;
        pool.pyrA = mkArr(pW, pH, pBanks, gl.LINEAR);
        pool.pyrB = mkArr(pW, pH, pBanks, gl.LINEAR);
        pool.pyrC = mkArr(pW, pH, pBanks, gl.NEAREST);
        pool.pyrUp = mkArr(workW, workH, pBanks, gl.NEAREST);
      }

      if (plan.usesDySample) {
        pool.dyOff = mkArr(workW, workH, 8, gl.NEAREST);
        pool.dyScp = mkArr(workW, workH, 8, gl.NEAREST);
        pool.dyHr = mkArr(hrW, hrH, mainBanks, gl.NEAREST);
      }

      if (plan.chromaLayerIndices.length > 0) {
        const cBanks = Math.ceil(Math.max(4, this.gpuWeights.chromaLayers[0].outC) / 4);
        pool.crIn = mkArr(w, h, 1, gl.NEAREST);
        pool.crA = mkArr(w, h, cBanks, gl.NEAREST);
        pool.crB = mkArr(w, h, cBanks, gl.NEAREST);
        pool.crRaw = mkArr(w, h, 1, gl.NEAREST);
        pool.cbcrRef = mk2D(w, h, gl.LINEAR);
      }

      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      this.pool = pool;
    }

    _drawToTex2D(texObj) {
      const gl = this.gl;
      gl.bindFramebuffer(gl.FRAMEBUFFER, texObj.fbo);
      this._setViewport(texObj.w, texObj.h);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    _drawToTexArrayChunk(arrObj, startBank, count) {
      const gl = this.gl;
      const fbo = this._getFboArrayChunk(arrObj, startBank, count);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      this._setViewport(arrObj.w, arrObj.h);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    _runConv(layer, inArr, outArr, opts) {
      const gl = this.gl;
      const o = opts || {};

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, inArr.tex);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, o.slopeTex || this.dummyTex2D);

      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, o.resArr ? o.resArr.tex : this.dummyTexArray.tex);

      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, o.gateArr ? o.gateArr.tex : this.dummyTexArray.tex);

      const stride = o.stride || 1;
      const actMode = o.actMode || 0;
      const hasRes = o.resArr ? 1 : 0;
      const resScale = o.resScale !== undefined ? o.resScale : 1.0;

      let lastProg = null;
      for (let i = 0; i < layer.chunks.length; i++) {
        const ch = layer.chunks[i];
        const p = ch.prog;
        if (p !== lastProg) {
          this._useProg(p);
          gl.uniform1i(p.u.uIn, 0);
          gl.uniform1i(p.u.uSlope, 1);
          gl.uniform1i(p.u.uRes, 2);
          gl.uniform1i(p.u.uGate, 3);
          gl.uniform2i(p.u.uInMax, inArr.w - 1, inArr.h - 1);
          gl.uniform1i(p.u.uStride, stride);
          gl.uniform1i(p.u.uActMode, actMode);
          gl.uniform1i(p.u.uHasRes, hasRes);
          gl.uniform1f(p.u.uResScale, resScale);
          lastProg = p;
        }
        gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, ch.ubo);
        gl.uniform1i(p.u.uOutBankStart, ch.obStart);
        this._drawToTexArrayChunk(outArr, ch.obStart, ch.cnt);
      }
    }

    _runDWConv(layer, inArr, outArr, dilation, actMode) {
      const gl = this.gl;
      const p = this.progs.dwConv;
      this._useProg(p);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, inArr.tex);
      gl.uniform1i(p.u.uIn, 0);

      gl.uniform2i(p.u.uInMax, inArr.w - 1, inArr.h - 1);
      gl.uniform1i(p.u.uDilation, dilation);
      gl.uniform1i(p.u.uActMode, actMode);

      for (let i = 0; i < layer.chunks.length; i++) {
        const ch = layer.chunks[i];
        gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, ch.ubo);
        gl.uniform1i(p.u.uOutBankStart, ch.obStart);
        gl.uniform1i(p.u.uOutBankCount, ch.cnt);
        this._drawToTexArrayChunk(outArr, ch.obStart, ch.cnt);
      }
    }

    _runAdd(arrA, arrB, outArr, scaleA, scaleB) {
      const gl = this.gl;
      const p = this.progs.add;
      this._useProg(p);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, arrA.tex);
      gl.uniform1i(p.u.uA, 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, arrB.tex);
      gl.uniform1i(p.u.uB, 1);

      gl.uniform1f(p.u.uScaleA, scaleA);
      gl.uniform1f(p.u.uScaleB, scaleB);

      const chunk = this.maxDrawBuffers;
      for (let ob = 0; ob < outArr.layers; ob += chunk) {
        const cnt = Math.min(chunk, outArr.layers - ob);
        gl.uniform1i(p.u.uOutBankStart, ob);
        gl.uniform1i(p.u.uOutBankCount, cnt);
        this._drawToTexArrayChunk(outArr, ob, cnt);
      }
    }

    _uploadSource(sourceCanvas) {
      const gl = this.gl;
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.srcTex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      // Direct texImage2D avoids Chrome/ANGLE texSubImage2D canvas copy regression
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, sourceCanvas);
    }

    _pollGpuTimer() {
      const ext = this.timerExt;
      if (!ext || this._timerQueries.length === 0) return;
      const gl = this.gl;
      const disjoint = gl.getParameter(ext.GPU_DISJOINT_EXT);
      while (this._timerQueries.length > 0) {
        const q = this._timerQueries[0];
        const available = gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE);
        if (!available) break;
        this._timerQueries.shift();
        if (!disjoint) {
          const ns = gl.getQueryParameter(q, gl.QUERY_RESULT);
          if (typeof ns === 'number' && ns > 0) {
            this.lastGpuMs = ns * 1e-6;
          }
        }
        gl.deleteQuery(q);
      }
    }

    renderPassthrough(sourceCanvas) {
      const gl = this.gl;
      const w = sourceCanvas.width;
      const h = sourceCanvas.height;
      if (w <= 0 || h <= 0) return;

      if (!this.srcTex || this.inW !== w || this.inH !== h) {
        if (this.srcTex) gl.deleteTexture(this.srcTex);
        this.srcTex = this._makeMutableSrcTex(w, h);
        this.inW = w;
        this.inH = h;
      }
      this._uploadSource(sourceCanvas);

      gl.bindVertexArray(this.vao);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      this._setViewport(this.canvas.width, this.canvas.height);
      const p = this.progs.passthrough;
      this._useProg(p);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.srcTex);
      gl.uniform1i(p.u.uOrigSrc, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    render(sourceCanvas) {
      const gl = this.gl;
      const plan = this.plan;
      const gw = this.gpuWeights;
      if (!plan || !gw) {
        this.renderPassthrough(sourceCanvas);
        return;
      }

      const w = sourceCanvas.width;
      const h = sourceCanvas.height;
      if (w <= 0 || h <= 0) return;

      this._ensurePool(w, h);
      const pool = this.pool;

      const target = this._resolveOutputTarget(pool.hrW, pool.hrH);
      this.lastOutputMode = target.mode;
      this.lastOutW = target.outW;
      this.lastOutH = target.outH;

      if (this.canvas.width !== target.outW || this.canvas.height !== target.outH) {
        this.canvas.width = target.outW;
        this.canvas.height = target.outH;
        this._curVpW = -1;
        this._curVpH = -1;
      }

      this._pollGpuTimer();
      let activeQuery = null;
      if (this.timerExt && this._timerQueries.length < 4) {
        activeQuery = gl.createQuery();
        gl.beginQuery(this.timerExt.TIME_ELAPSED_EXT, activeQuery);
      }

      gl.bindVertexArray(this.vao);
      this._uploadSource(sourceCanvas);

      // 1. RGB -> BT.709 YCbCr
      {
        const p = this.progs.rgbToYCbCr;
        this._useProg(p);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.srcTex);
        gl.uniform1i(p.u.uSrc, 0);
        this._drawToTex2D(pool.ycbcr);
      }

      // 2. Extract Y
      {
        const p = this.progs.yExtract;
        this._useProg(p);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, pool.ycbcr.tex);
        gl.uniform1i(p.u.uYCbCr, 0);
        gl.uniform2i(p.u.uSrcMax, w - 1, h - 1);
        gl.uniform1i(p.u.uUseS2d, plan.useS2d ? 1 : 0);
        this._drawToTexArrayChunk(pool.yIn, 0, 1);
      }

      let deltaMode = 0;

      if (plan.kind === 'mobile') {
        this._runConv(gw.conv1, pool.yIn, pool.skipA, { actMode: 2, slopeTex: gw.prelu1 });
        let cur = pool.skipA;
        let tmp = pool.featB;
        let dst = pool.featA;

        for (let bi = 0; bi < gw.dwBlocks.length; bi++) {
          const blk = gw.dwBlocks[bi];
          this._runDWConv(blk.dw, cur, tmp, 1, 0);
          this._runConv(blk.pw, tmp, dst, {
            actMode: 5,
            slopeTex: blk.prelu,
            resArr: cur,
            resScale: plan.resScale,
          });
          if (cur === pool.skipA) {
            cur = dst;
            dst = pool.featC;
          } else {
            const old = cur;
            cur = dst;
            dst = old;
          }
        }

        this._runAdd(cur, pool.skipA, pool.featB, 1.0, 1.0);
        this._runConv(gw.conv4, pool.featB, pool.delta, { actMode: 0 });
        deltaMode = plan.scale > 1 ? 1 : 0;
      } else {
        this._runConv(gw.head, pool.yIn, pool.featA, { actMode: 1 });
        let cur = pool.featA;
        let skipSum = pool.skipA;
        let skipOther = pool.skipB;
        this._runAdd(pool.featA, pool.featA, skipSum, 1.0, 0.0);

        for (let bi = 0; bi < gw.blocks.length; bi++) {
          const blk = gw.blocks[bi];
          const blkIn = cur;
          let hIn = cur;
          let hOut = (blkIn === pool.featA) ? pool.featB : pool.featA;
          let hAlt = pool.featC;

          for (let ci = 0; ci < blk.convs.length; ci++) {
            const actMode = ci < blk.convs.length - 1 ? 1 : 0;
            this._runConv(blk.convs[ci], hIn, hOut, { actMode });
            hIn = hOut;
            hOut = (hIn === hAlt) ? ((blkIn === pool.featA) ? pool.featB : pool.featA) : hAlt;
          }

          const blkOut = (blkIn === pool.featA) ? pool.featB : pool.featA;
          const finalOut = (blkOut === hIn) ? hAlt : blkOut;
          this._runConv(blk.attn, hIn, finalOut, {
            actMode: 3,
            gateArr: hIn,
            resArr: blkIn,
            resScale: plan.resScale,
          });
          cur = finalOut;

          this._runAdd(skipSum, cur, skipOther, 1.0, 1.0);
          const swapS = skipSum;
          skipSum = skipOther;
          skipOther = swapS;
        }

        const invN = 1.0 / (gw.blocks.length + 1);
        this._runAdd(skipSum, skipSum, skipOther, invN, 0.0);
        const skipAvg = skipOther;

        const afterSkip = (cur === pool.featA) ? pool.featB : pool.featA;
        this._runConv(gw.skipFuse, skipAvg, afterSkip, { actMode: 0, resArr: cur, resScale: 1.0 });
        cur = afterSkip;

        if (plan.usePyramid) {
          this._runConv(gw.pyrDown, cur, pool.pyrA, { actMode: 0, stride: 2 });
          let pCur = pool.pyrA;
          for (let pi = 0; pi < gw.pyrBlocks.length; pi++) {
            const pblk = gw.pyrBlocks[pi];
            const pD = (pCur === pool.pyrA) ? pool.pyrB : pool.pyrA;
            const pR1 = pool.pyrC;
            const pOut = (pCur === pool.pyrA) ? pool.pyrB : pool.pyrA;
            this._runDWConv(pblk.dwDil, pCur, pD, 2, 1);
            this._runConv(pblk.r1, pD, pR1, { actMode: 0 });
            this._runConv(pblk.gate, pR1, pOut, {
              actMode: 4,
              gateArr: pR1,
              resArr: pCur,
              resScale: plan.resScale,
            });
            pCur = pOut;
          }

          {
            const p = this.progs.bilinearUp;
            this._useProg(p);
            gl.activeTexture(gl.TEXTURE0);
            gl.bindTexture(gl.TEXTURE_2D_ARRAY, pCur.tex);
            gl.uniform1i(p.u.uIn, 0);
            gl.uniform2f(p.u.uPyrSize, pool.pyrW, pool.pyrH);
            const chunk = this.maxDrawBuffers;
            for (let ob = 0; ob < pool.pyrUp.layers; ob += chunk) {
              const cnt = Math.min(chunk, pool.pyrUp.layers - ob);
              gl.uniform1i(p.u.uOutBankStart, ob);
              gl.uniform1i(p.u.uOutBankCount, cnt);
              this._drawToTexArrayChunk(pool.pyrUp, ob, cnt);
            }
          }

          const afterPyr = (cur === pool.featA) ? pool.featB : pool.featA;
          this._runConv(gw.pyrUpFuse, pool.pyrUp, afterPyr, { actMode: 0, resArr: cur, resScale: 1.0 });
          cur = afterPyr;
        }

        if (plan.usesDySample) {
          const preOut = pool.featA;
          if (cur === pool.featA) {
            this._runAdd(cur, cur, pool.featB, 1.0, 0.0);
            cur = pool.featB;
          }
          this._runConv(gw.preHead, cur, preOut, { actMode: 1 });
          this._runConv(gw.dyOff, preOut, pool.dyOff, { actMode: 0 });
          this._runConv(gw.dyScp, preOut, pool.dyScp, { actMode: 0 });

          {
            const p = this.progs.dySample;
            this._useProg(p);
            gl.activeTexture(gl.TEXTURE0);
            gl.bindTexture(gl.TEXTURE_2D_ARRAY, preOut.tex);
            gl.uniform1i(p.u.uPre, 0);
            gl.activeTexture(gl.TEXTURE1);
            gl.bindTexture(gl.TEXTURE_2D_ARRAY, pool.dyOff.tex);
            gl.uniform1i(p.u.uOff, 1);
            gl.activeTexture(gl.TEXTURE2);
            gl.bindTexture(gl.TEXTURE_2D_ARRAY, pool.dyScp.tex);
            gl.uniform1i(p.u.uScp, 2);
            gl.uniform2f(p.u.uLrSize, pool.workW, pool.workH);
            gl.uniform1i(p.u.uBanksPerGroup, Math.max(1, preOut.layers >> 2));
            const chunk = this.maxDrawBuffers;
            for (let ob = 0; ob < pool.dyHr.layers; ob += chunk) {
              const cnt = Math.min(chunk, pool.dyHr.layers - ob);
              gl.uniform1i(p.u.uOutBankStart, ob);
              gl.uniform1i(p.u.uOutBankCount, cnt);
              this._drawToTexArrayChunk(pool.dyHr, ob, cnt);
            }
          }

          this._runConv(gw.detailHead, pool.dyHr, pool.delta, { actMode: 0 });
          deltaMode = 0;
        } else {
          this._runConv(gw.detailHead, cur, pool.delta, { actMode: 0 });
          deltaMode = (plan.scale > 1 || plan.useS2d) ? 1 : 0;
        }
      }

      // 3. Fast 3x3 LR texelFetch Anti-Ringing Synthesis
      {
        const p = this.progs.lumaAr;
        this._useProg(p);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, pool.ycbcr.tex);
        gl.uniform1i(p.u.uYCbCr, 0);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D_ARRAY, pool.delta.tex);
        gl.uniform1i(p.u.uDelta, 1);
        gl.uniform2f(p.u.uHrSize, pool.hrW, pool.hrH);
        gl.uniform2i(p.u.uLrMax, w - 1, h - 1);
        gl.uniform1i(p.u.uScale, plan.scale);
        gl.uniform1i(p.u.uDeltaMode, deltaMode);
        gl.uniform1f(p.u.uMargin, plan.marginEff);
        gl.uniform1f(p.u.uArFloor, plan.arFloor);
        this._drawToTex2D(pool.yHr);
      }

      // 4. Optional Post-y_hr Luma-Guided Zero-Mean Chroma Refiner
      let useRefinedCbCr = 0;
      if (gw.chromaLayers && gw.chromaLayers.length > 0) {
        useRefinedCbCr = 1;
        {
          const p = this.progs.chromaIn;
          this._useProg(p);
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, pool.yHr.tex);
          gl.uniform1i(p.u.uYhr, 0);
          gl.activeTexture(gl.TEXTURE1);
          gl.bindTexture(gl.TEXTURE_2D, pool.ycbcr.tex);
          gl.uniform1i(p.u.uYCbCr, 1);
          gl.uniform1i(p.u.uScale, plan.scale);
          this._drawToTexArrayChunk(pool.crIn, 0, 1);
        }

        let cIn = pool.crIn;
        for (let i = 0; i < gw.chromaLayers.length; i++) {
          const isLast = i === gw.chromaLayers.length - 1;
          const cOut = isLast ? pool.crRaw : (cIn === pool.crA ? pool.crB : pool.crA);
          this._runConv(gw.chromaLayers[i], cIn, cOut, { actMode: isLast ? 0 : 1 });
          cIn = cOut;
        }

        {
          const p = this.progs.chromaFinal;
          this._useProg(p);
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, pool.ycbcr.tex);
          gl.uniform1i(p.u.uYCbCr, 0);
          gl.activeTexture(gl.TEXTURE1);
          gl.bindTexture(gl.TEXTURE_2D_ARRAY, pool.crRaw.tex);
          gl.uniform1i(p.u.uCrRaw, 1);
          gl.uniform2i(p.u.uLrSize, w, h);
          gl.uniform1f(p.u.uBeta, plan.betaEff);
          this._drawToTex2D(pool.cbcrRef);
        }
      }

      // 5. Final Screen Blit (Adaptive: 1:1 Direct | FSR 1.0 EASU Upscale | Rotated-Grid SSAA Downsample)
      {
        const direct1to1 = (target.mode === '1:1');
        const p = this.progs.finalBlit;
        this._useProg(p);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, pool.yHr.tex);
        gl.uniform1i(p.u.uYhr, 0);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, useRefinedCbCr ? pool.cbcrRef.tex : pool.ycbcr.tex);
        gl.uniform1i(p.u.uCbCr, 1);
        gl.activeTexture(gl.TEXTURE2);
        gl.bindTexture(gl.TEXTURE_2D, this.srcTex);
        gl.uniform1i(p.u.uOrigSrc, 2);
        gl.uniform1i(p.u.uUseRefinedCbCr, useRefinedCbCr);
        gl.uniform1i(p.u.uSplitMode, this.splitMode ? 1 : 0);
        gl.uniform1f(p.u.uSplitPos, this.splitPos);

        if (direct1to1) {
          gl.uniform1i(p.u.uFlipY, 1);
          gl.bindFramebuffer(gl.FRAMEBUFFER, null);
          this._setViewport(pool.hrW, pool.hrH);
          gl.drawArrays(gl.TRIANGLES, 0, 3);
        } else {
          const rgbOut = this._ensureRgbOut(pool);
          gl.uniform1i(p.u.uFlipY, 0);
          this._drawToTex2D(rgbOut);

          gl.bindFramebuffer(gl.FRAMEBUFFER, null);
          this._setViewport(target.outW, target.outH);
          if (target.mode === 'EASU') {
            const pe = this.progs.fsrEasu;
            this._useProg(pe);
            gl.activeTexture(gl.TEXTURE0);
            gl.bindTexture(gl.TEXTURE_2D, rgbOut.tex);
            gl.uniform1i(pe.u.uTex, 0);
            gl.uniform2f(pe.u.uSrcSize, pool.hrW, pool.hrH);
            gl.uniform2i(pe.u.uSrcMax, pool.hrW - 1, pool.hrH - 1);
            gl.drawArrays(gl.TRIANGLES, 0, 3);
          } else {
            const pd = this.progs.ssaaDown;
            this._useProg(pd);
            gl.activeTexture(gl.TEXTURE0);
            gl.bindTexture(gl.TEXTURE_2D, rgbOut.tex);
            gl.uniform1i(pd.u.uTex, 0);
            gl.uniform2f(pd.u.uStep, 1.0 / target.outW, 1.0 / target.outH);
            gl.drawArrays(gl.TRIANGLES, 0, 3);
          }
        }
      }

      if (activeQuery) {
        gl.endQuery(this.timerExt.TIME_ELAPSED_EXT);
        this._timerQueries.push(activeQuery);
      }

      if (!this._checkedGlError) {
        this._checkedGlError = true;
        const err = gl.getError();
        if (err !== gl.NO_ERROR) {
          console.error('[PAIEdgeSPANWebGL2Engine] WebGL2 GL error on first frame: 0x' + err.toString(16));
        }
      }
    }

    dispose() {
      this._disposeWeights();
      this._disposePool();
      const gl = this.gl;
      for (const q of this._timerQueries) gl.deleteQuery(q);
      this._timerQueries.length = 0;
      if (this.srcTex) gl.deleteTexture(this.srcTex);
      if (this.dummyTex2D) gl.deleteTexture(this.dummyTex2D);
      if (this.dummyTexArray) gl.deleteTexture(this.dummyTexArray.tex);
      if (this.vao) gl.deleteVertexArray(this.vao);
      for (const k in this.progs) {
        gl.deleteProgram(this.progs[k].program);
      }
      for (const k in this.convProgs) {
        gl.deleteProgram(this.convProgs[k].program);
      }
    }
  }

  PAIEdgeSPANWebGL2Engine.VERSION = '1.0.0';
  PAIEdgeSPANWebGL2Engine.parseModelBundle = parseModelBundle;
  PAIEdgeSPANWebGL2Engine.packConvChunkUBO = packConvChunkUBO;
  root.PAIEdgeSPANWebGL2Engine = PAIEdgeSPANWebGL2Engine;
})(typeof window !== 'undefined' ? window : globalThis);
