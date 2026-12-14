//=============================================================================
// PAI_EdgeSPAN_Upscaler.js
//=============================================================================
/*:
 * @target MZ
 * @plugindesc [v1.0.0] Real-Time EdgeSPAN v1 3DCG/Real WebGL 2 AI Upscaler (Off / Balanced / High / Ultra + Adaptive 1080p/2K/4K + Fullscreen Option)
 * @author PAI
 *
 * @param defaultModel
 * @text Default AI Upscaler Mode
 * @desc EdgeSPAN v1 Real/3DCG mode active at startup (Off / Balanced / High / Ultra).
 * @type select
 * @option Off
 * @value off
 * @option Balanced (2x Real/3DCG - Fast)
 * @value 2x_EdgeSPAN_Balanced_Real_v1
 * @option High (2x Real/3DCG - DySample HQ)
 * @value 2x_EdgeSPAN_High_Real_v1
 * @option Ultra (2x Real/3DCG - Max Quality)
 * @value 2x_EdgeSPAN_Ultra_Real_v1
 * @default 2x_EdgeSPAN_Balanced_Real_v1
 *
 * @param modelsBasePath
 * @text Models Folder Path
 * @desc Relative path to the folder containing *_gl3.js EdgeSPAN v1 bundles.
 * @type string
 * @default js/upscaler/models/
 *
 * @param engineScriptPath
 * @text Engine Script Path
 * @desc Relative path to PAI_EdgeSPAN_WebGL2_Engine.js (auto-loaded if not in index.html).
 * @type string
 * @default js/libs/PAI_EdgeSPAN_WebGL2_Engine.js
 *
 * @param showHudByDefault
 * @text Show FPS & Model HUD
 * @desc Show the real-time FPS, 1% Low, GPU ms, and active model overlay on startup.
 * @type boolean
 * @default true
 *
 * @param enableHotkeys
 * @text Enable Benchmark Hotkeys
 * @desc F6: Toggle ON/OFF | F7: Cycle Off/Balanced/High/Ultra | F8: Split A/B | F9: Toggle HUD
 * @type boolean
 * @default true
 *
 * @param addToOptions
 * @text Add To In-Game Options
 * @desc Adds "AI Upscaler" (Off / Balanced / High / Ultra) and "Fullscreen" (ON / OFF) to RPG Maker MZ's Options menu.
 * @type boolean
 * @default true
 *
 * @help
 * ============================================================================
 * PAI EdgeSPAN v1.0.0 (Real/3DCG Edition) — Pure WebGL 2 AI Upscaler
 * ============================================================================
 * In-Game Options:
 *   - AI Upscaler : Off -> Balanced -> High -> Ultra
 *   - Fullscreen  : ON / OFF (synced live with F4)
 *
 * Adaptive Monitor Output:
 *   Automatically matches the physical pixel resolution of the game viewport
 *   using ResizeObserver (devicePixelContentBoxSize) + DPI-aware fallback:
 *     - > 2K (e.g. 4K monitor) : 720p -> 1440p (AI) -> 4K (AMD FSR 1.0 EASU)
 *     -   2K (2560x1440)       : 720p -> 1440p (AI 1:1 Direct Pass-Through)
 *     - < 2K (e.g. 1080p)      : 720p -> 1440p (AI) -> 1080p (Rotated-Grid SSAA)
 *
 * Frame-Rate Sync:
 *   Automatically hooks PixiJS renderer.render() to match the game's true
 *   render rate 1:1 (60 FPS on 60 FPS games, higher if the game runs higher).
 *
 * Hotkeys (when enabled):
 *   F4        : Toggle Fullscreen (native RPG Maker MZ)
 *   F6        : Toggle AI Upscaler ON / OFF
 *   F7        : Cycle Off -> Balanced -> High -> Ultra (Shift+F7: previous)
 *   F8        : Toggle Split-Screen Before/After A/B comparison
 *   F9        : Toggle FPS / GPU ms / Resolution telemetry HUD
 * ============================================================================
 */

(() => {
  'use strict';

  const PLUGIN_NAME = 'PAI_EdgeSPAN_Upscaler';
  const PLUGIN_VERSION = '1.0.0';
  const params = (typeof PluginManager !== 'undefined')
    ? PluginManager.parameters(PLUGIN_NAME)
    : {};

  const ALL_MODES = [
    'off',
    '2x_EdgeSPAN_Balanced_Real_v1',
    '2x_EdgeSPAN_High_Real_v1',
    '2x_EdgeSPAN_Ultra_Real_v1',
  ];

  const MODE_LABELS = {
    'off': 'Off',
    '2x_EdgeSPAN_Balanced_Real_v1': 'Balanced',
    '2x_EdgeSPAN_High_Real_v1': 'High',
    '2x_EdgeSPAN_Ultra_Real_v1': 'Ultra',
  };

  const CFG = {
    defaultMode: ALL_MODES.includes(String(params.defaultModel || ''))
      ? String(params.defaultModel)
      : '2x_EdgeSPAN_Balanced_Real_v1',
    modelsBasePath: String(params.modelsBasePath || 'js/upscaler/models/').replace(/\/?$/, '/'),
    engineScriptPath: String(params.engineScriptPath || 'js/libs/PAI_EdgeSPAN_WebGL2_Engine.js'),
    showHudByDefault: params.showHudByDefault !== 'false',
    enableHotkeys: params.enableHotkeys !== 'false',
    addToOptions: params.addToOptions !== 'false',
  };

  /**
   * Computes the optimal physical output resolution for any monitor, aspect ratio,
   * and Windows DPI scaling (100%..300%), with DPI-aware deadzone snapping and
   * safe 4K upper clamp.
   */
  function computeAdaptiveOutputSize(physW, physH, aiW, aiH, dpr) {
    const safeAiW = Math.max(16, Math.round(aiW || 2560));
    const safeAiH = Math.max(16, Math.round(aiH || 1440));
    const pW = Math.round(physW || 0);
    const pH = Math.round(physH || 0);
    if (pW < 16 || pH < 16) {
      return { w: safeAiW, h: safeAiH, mode: '1:1' };
    }

    const scaleDpr = Math.max(1, Number(dpr) || 1);
    const tol = Math.max(4, Math.ceil(scaleDpr * 2.5));
    const aspect = safeAiW / safeAiH;

    // 1. Fit exact game aspect ratio inside the measured physical viewport
    let fitW = pW;
    let fitH = Math.round(fitW / aspect);
    if (fitH > pH + 1) {
      fitH = pH;
      fitW = Math.round(fitH * aspect);
    }

    // 2. Snap to 1:1 AI native resolution if within DPI-aware tolerance
    if (Math.abs(fitW - safeAiW) <= tol && Math.abs(fitH - safeAiH) <= tol) {
      return { w: safeAiW, h: safeAiH, mode: '1:1' };
    }

    // 3. Snap to standard 16:9 heights when within DPI-aware tolerance (for 16:9 games)
    if (Math.abs(aspect - (16 / 9)) < 0.02) {
      const stdHeights = [2160, 1440, 1080, 720];
      for (let i = 0; i < stdHeights.length; i++) {
        const sh = stdHeights[i];
        if (Math.abs(fitH - sh) <= tol) {
          fitH = sh;
          fitW = Math.round(sh * aspect);
          break;
        }
      }
    }

    // 4. Cap safely at 4K (3840x2160) preserving exact aspect ratio
    const maxW = 3840;
    const maxH = 2160;
    if (fitW > maxW || fitH > maxH) {
      const s = Math.min(maxW / fitW, maxH / fitH);
      fitW = Math.round(fitW * s);
      fitH = Math.round(fitH * s);
    }

    // 5. Ensure even integer dimensions >= 16
    fitW = Math.max(16, (fitW + 1) & ~1);
    fitH = Math.max(16, (fitH + 1) & ~1);
    if (fitW > maxW) fitW = maxW;
    if (fitH > maxH) fitH = maxH;

    if (fitW === safeAiW && fitH === safeAiH) {
      return { w: safeAiW, h: safeAiH, mode: '1:1' };
    }
    if (fitW > safeAiW || fitH > safeAiH) {
      return { w: fitW, h: fitH, mode: 'EASU' };
    }
    return { w: fitW, h: fitH, mode: 'SSAA' };
  }

  const loadedScripts = new Set();

  function loadScriptOnce(src) {
    if (loadedScripts.has(src)) return Promise.resolve();
    return new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.type = 'text/javascript';
      s.src = src;
      s.async = false;
      s.onload = () => {
        loadedScripts.add(src);
        resolve();
      };
      s.onerror = () => reject(new Error('Failed to load script: ' + src));
      document.body.appendChild(s);
    });
  }

  class PAIEdgeSPANController {
    constructor() {
      this.mode = CFG.defaultMode;
      this.lastActiveModel = (this.mode !== 'off') ? this.mode : '2x_EdgeSPAN_Balanced_Real_v1';
      this.hudVisible = CFG.showHudByDefault;
      this.splitCompare = false;
      this.splitPos = 0.5;

      this.canvas = null;
      this.engine = null;
      this.hudEl = null;
      this.ready = false;
      this.loadingModel = false;
      this.failedReason = null;

      this._hookedRenderer = false;
      this._loadedModelName = null;
      this._lastFrameTs = 0;
      this._frameTimes = [];
      this._cpuTimes = [];
      this._hudUpdateAccum = 0;

      this._observedPhysW = 0;
      this._observedPhysH = 0;
      this._resizeObserver = null;
      this._resizeDebounceTimer = null;
    }

    get enabled() {
      return this.mode !== 'off';
    }

    async init() {
      if (this.canvas || this.failedReason) return;
      try {
        if (typeof window.PAIEdgeSPANWebGL2Engine === 'undefined') {
          await loadScriptOnce(CFG.engineScriptPath);
        }
        if (typeof window.PAIEdgeSPANWebGL2Engine === 'undefined') {
          throw new Error('PAIEdgeSPANWebGL2Engine not found after loading ' + CFG.engineScriptPath);
        }

        const c = document.createElement('canvas');
        c.id = 'paiEdgeSpanCanvas';
        c.style.position = 'fixed';
        c.style.pointerEvents = 'none';
        c.style.zIndex = '2';
        c.style.margin = 'auto';
        c.style.top = '0';
        c.style.left = '0';
        c.style.right = '0';
        c.style.bottom = '0';
        c.style.imageRendering = 'auto';
        c.style.display = 'none';
        document.body.appendChild(c);

        c.addEventListener('webglcontextlost', (e) => {
          e.preventDefault();
          this.ready = false;
          c.style.display = 'none';
        });

        this.canvas = c;
        this.engine = new window.PAIEdgeSPANWebGL2Engine(c);
        this._attachViewportObservers();
        this.syncCanvasLayout(true);
        this._createHud();
        this._tryHookPixiRenderer();
        await this.setMode(this.mode);
      } catch (err) {
        this.failedReason = String(err && err.message ? err.message : err);
        console.warn('[PAI_EdgeSPAN_Upscaler] Disabled (fallback to native canvas):', this.failedReason);
        if (this.canvas) {
          this.canvas.style.display = 'none';
        }
      }
    }

    _attachViewportObservers() {
      const src = (typeof Graphics !== 'undefined') ? Graphics._canvas : null;
      if (src && typeof ResizeObserver !== 'undefined' && !this._resizeObserver) {
        const ro = new ResizeObserver((entries) => {
          for (let i = 0; i < entries.length; i++) {
            const entry = entries[i];
            if (entry.devicePixelContentBoxSize && entry.devicePixelContentBoxSize.length > 0) {
              const box = entry.devicePixelContentBoxSize[0];
              if (box.inlineSize >= 16 && box.blockSize >= 16) {
                this._observedPhysW = Math.round(box.inlineSize);
                this._observedPhysH = Math.round(box.blockSize);
              }
            }
          }
          this._scheduleLayoutSync(false);
        });
        try {
          ro.observe(src, { box: 'device-pixel-content-box' });
        } catch (_e) {
          ro.observe(src);
        }
        this._resizeObserver = ro;
      }

      window.addEventListener('resize', () => this._scheduleLayoutSync(false));
      const onFsChange = () => {
        this._observedPhysW = 0;
        this._observedPhysH = 0;
        this._scheduleLayoutSync(true);
        if (typeof SceneManager !== 'undefined' && SceneManager._scene && SceneManager._scene._optionsWindow) {
          SceneManager._scene._optionsWindow.refresh();
        }
      };
      document.addEventListener('fullscreenchange', onFsChange);
      document.addEventListener('webkitfullscreenchange', onFsChange);
    }

    _scheduleLayoutSync(immediate) {
      if (this._resizeDebounceTimer) {
        clearTimeout(this._resizeDebounceTimer);
        this._resizeDebounceTimer = null;
      }
      if (immediate) {
        this.syncCanvasLayout(true);
      } else {
        this._resizeDebounceTimer = setTimeout(() => {
          this._resizeDebounceTimer = null;
          this.syncCanvasLayout(true);
        }, 120);
      }
    }

    _measurePhysicalViewport() {
      if (this._observedPhysW >= 16 && this._observedPhysH >= 16) {
        return { w: this._observedPhysW, h: this._observedPhysH };
      }
      const src = (typeof Graphics !== 'undefined') ? Graphics._canvas : null;
      if (!src) return { w: 0, h: 0 };
      const rect = src.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      return {
        w: Math.round(rect.width * dpr),
        h: Math.round(rect.height * dpr),
      };
    }

    _tryHookPixiRenderer() {
      if (this._hookedRenderer) return true;
      const renderer = Graphics._app && Graphics._app.renderer;
      if (!renderer || typeof renderer.render !== 'function') return false;
      const origRender = renderer.render.bind(renderer);
      renderer.render = (...args) => {
        const res = origRender(...args);
        this.onGameFrameRendered();
        return res;
      };
      this._hookedRenderer = true;
      return true;
    }

    async setMode(mode) {
      if (!ALL_MODES.includes(mode)) return;
      this.mode = mode;
      if (mode !== 'off') this.lastActiveModel = mode;

      if (typeof ConfigManager !== 'undefined') {
        ConfigManager.paiEdgeSpanMode = mode;
      }

      if (mode === 'off') {
        if (this.canvas) this.canvas.style.display = 'none';
        this._frameTimes.length = 0;
        this._cpuTimes.length = 0;
        this._updateHudText();
        return;
      }

      if (!this.engine) return;
      if (this._loadedModelName === mode && this.ready) {
        this.syncCanvasLayout(true);
        this._updateHudText();
        return;
      }

      this.loadingModel = true;
      this._updateHudText();
      try {
        const reg = window.PAIEdgeSPANRegistry || {};
        if (!reg[mode]) {
          await loadScriptOnce(CFG.modelsBasePath + mode + '_gl3.js');
        }
        const bundle = window.PAIEdgeSPANRegistry && window.PAIEdgeSPANRegistry[mode];
        if (!bundle) {
          throw new Error('Model bundle did not register: ' + mode);
        }
        this.engine.loadModel(bundle);
        this._loadedModelName = mode;
        this.ready = true;
        this._frameTimes.length = 0;
        this._cpuTimes.length = 0;
      } catch (err) {
        console.error('[PAI_EdgeSPAN_Upscaler] Model load failed:', err);
        this.ready = false;
      } finally {
        this.loadingModel = false;
        this.syncCanvasLayout(true);
        this._updateHudText();
      }
    }

    toggleEnabled() {
      if (this.mode === 'off') {
        this.setMode(this.lastActiveModel || '2x_EdgeSPAN_Balanced_Real_v1');
      } else {
        this.setMode('off');
      }
    }

    cycleMode(delta) {
      const idx = Math.max(0, ALL_MODES.indexOf(this.mode));
      const next = ALL_MODES[(idx + delta + ALL_MODES.length) % ALL_MODES.length];
      this.setMode(next);
    }

    setSplitCompare(flag, pos) {
      this.splitCompare = !!flag;
      if (typeof pos === 'number') this.splitPos = Math.max(0.05, Math.min(0.95, pos));
      if (this.engine) {
        this.engine.splitMode = this.splitCompare;
        this.engine.splitPos = this.splitPos;
      }
      this._updateHudText();
    }

    setHudVisible(flag) {
      this.hudVisible = !!flag;
      if (this.hudEl) {
        this.hudEl.style.display = this.hudVisible ? 'block' : 'none';
      }
    }

    syncCanvasLayout(updateTarget) {
      if (!this.canvas || typeof Graphics === 'undefined' || !Graphics._canvas) return;
      const src = Graphics._canvas;
      this.canvas.style.width = src.style.width || (src.width + 'px');
      this.canvas.style.height = src.style.height || (src.height + 'px');
      this.canvas.style.display = (this.enabled && this.ready) ? 'block' : 'none';

      if (updateTarget && this.engine) {
        const scale = (this.engine.plan && this.engine.plan.scale) ? this.engine.plan.scale : 2;
        const aiW = (src.width || 1280) * scale;
        const aiH = (src.height || 720) * scale;
        const phys = this._measurePhysicalViewport();
        const dpr = window.devicePixelRatio || 1;
        const target = computeAdaptiveOutputSize(phys.w, phys.h, aiW, aiH, dpr);
        this.engine.setTargetOutputSize(target.w, target.h);
      }
    }

    _createHud() {
      if (this.hudEl) return;
      const el = document.createElement('div');
      el.id = 'paiEdgeSpanHud';
      el.style.position = 'fixed';
      el.style.top = '10px';
      el.style.left = '10px';
      el.style.zIndex = '9999';
      el.style.pointerEvents = 'none';
      el.style.padding = '8px 12px';
      el.style.borderRadius = '8px';
      el.style.background = 'rgba(10, 14, 22, 0.78)';
      el.style.border = '1px solid rgba(0, 235, 255, 0.35)';
      el.style.color = '#eaf6ff';
      el.style.fontFamily = 'Consolas, Menlo, monospace';
      el.style.fontSize = '12px';
      el.style.lineHeight = '1.45';
      el.style.whiteSpace = 'pre';
      el.style.boxShadow = '0 4px 16px rgba(0,0,0,0.45)';
      el.style.display = this.hudVisible ? 'block' : 'none';
      document.body.appendChild(el);
      this.hudEl = el;
      this._updateHudText();
    }

    _updateHudText() {
      if (!this.hudEl || !this.hudVisible) return;
      let fps = 0;
      let low1 = 0;
      if (this._frameTimes.length > 0) {
        const sum = this._frameTimes.reduce((a, b) => a + b, 0);
        fps = 1000 / Math.max(0.001, sum / this._frameTimes.length);
        const sorted = this._frameTimes.slice().sort((a, b) => b - a);
        const worst = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.05))];
        low1 = 1000 / Math.max(0.001, worst);
      }

      let timingStr = '0.00 ms';
      if (this.enabled && this.engine) {
        if (this.engine.hasRealGpuTimer && this.engine.lastGpuMs > 0) {
          timingStr = `GPU: ${this.engine.lastGpuMs.toFixed(2)} ms`;
        } else if (this._cpuTimes.length > 0) {
          const avg = this._cpuTimes.reduce((a, b) => a + b, 0) / this._cpuTimes.length;
          timingStr = `CPU: ${avg.toFixed(2)} ms`;
        }
      }

      const status = this.loadingModel
        ? 'LOADING...'
        : (!this.enabled ? 'OFF (Native)' : (this.splitCompare ? 'ON [SPLIT A/B]' : 'ON'));
      const scale = (this.engine && this.engine.plan) ? this.engine.plan.scale : 1;
      const inW = (typeof Graphics !== 'undefined' && Graphics._canvas) ? Graphics._canvas.width : 0;
      const inH = (typeof Graphics !== 'undefined' && Graphics._canvas) ? Graphics._canvas.height : 0;
      const aiW = this.enabled ? inW * scale : inW;
      const aiH = this.enabled ? inH * scale : inH;

      let resLine = `${inW}x${inH} (Native)`;
      if (this.enabled && this.engine) {
        const outMode = this.engine.lastOutputMode || '1:1';
        const outW = this.engine.lastOutW || aiW;
        const outH = this.engine.lastOutH || aiH;
        if (outMode === '1:1' || (outW === aiW && outH === aiH)) {
          resLine = `${inW}x${inH} -> ${aiW}x${aiH} (AI 1:1)`;
        } else {
          resLine = `${inW}x${inH} -> ${aiW}x${aiH} (AI) -> ${outW}x${outH} (${outMode})`;
        }
      }

      this.hudEl.textContent =
        `PAI EdgeSPAN v${PLUGIN_VERSION} (3DCG) | ${status}\n` +
        `Mode  : ${MODE_LABELS[this.mode] || this.mode}\n` +
        `FPS   : ${fps.toFixed(1)}  (1% Low: ${low1.toFixed(1)})  | ${timingStr}\n` +
        `Res   : ${resLine}\n` +
        `[F4] Fullscreen  [F6] On/Off  [F7] Mode  [F8] Split  [F9] HUD`;
    }

    onGameFrameRendered() {
      if (document.hidden) return;
      const now = performance.now();

      if (this.enabled && this.ready && this.engine && Graphics._canvas) {
        const t0 = performance.now();
        this.engine.render(Graphics._canvas);
        const t1 = performance.now();
        this._cpuTimes.push(t1 - t0);
        if (this._cpuTimes.length > 60) this._cpuTimes.shift();
      } else {
        this._cpuTimes.push(0);
        if (this._cpuTimes.length > 60) this._cpuTimes.shift();
      }

      if (this._lastFrameTs > 0) {
        const dt = now - this._lastFrameTs;
        if (dt > 0 && dt < 500) {
          this._frameTimes.push(dt);
          if (this._frameTimes.length > 60) this._frameTimes.shift();
        }
      }
      this._lastFrameTs = now;

      this._hudUpdateAccum += 1;
      if (this._hudUpdateAccum >= 10) {
        this._hudUpdateAccum = 0;
        this._updateHudText();
      }
    }

    onTickFallback() {
      if (!this._hookedRenderer) {
        if (this._tryHookPixiRenderer()) return;
        this.onGameFrameRendered();
      }
    }
  }

  const controller = new PAIEdgeSPANController();

  window.PAI_EdgeSPAN = {
    VERSION: PLUGIN_VERSION,
    setMode: (mode) => controller.setMode(mode),
    toggleEnabled: () => controller.toggleEnabled(),
    cycleMode: (d) => controller.cycleMode(d || 1),
    setSplitCompare: (v, pos) => controller.setSplitCompare(v, pos),
    setHudVisible: (v) => controller.setHudVisible(v),
    getModes: () => ALL_MODES.slice(),
    computeAdaptiveOutputSize,
    controller,
  };

  if (typeof Graphics !== 'undefined') {
    const _Graphics_createAllElements = Graphics._createAllElements;
    Graphics._createAllElements = function () {
      _Graphics_createAllElements.call(this);
      controller.init();
    };

    const _Graphics_updateCanvas = Graphics._updateCanvas;
    Graphics._updateCanvas = function () {
      _Graphics_updateCanvas.call(this);
      controller.syncCanvasLayout(false);
      controller._scheduleLayoutSync(false);
    };

    const _Graphics_onTick = Graphics._onTick;
    Graphics._onTick = function (deltaTime) {
      _Graphics_onTick.call(this, deltaTime);
      controller.onTickFallback();
    };
  }

  if (CFG.enableHotkeys && typeof window !== 'undefined' && window.addEventListener) {
    window.addEventListener('keydown', (e) => {
      if (e.key === 'F6') {
        e.preventDefault();
        controller.toggleEnabled();
      } else if (e.key === 'F7') {
        e.preventDefault();
        controller.cycleMode(e.shiftKey ? -1 : 1);
      } else if (e.key === 'F8') {
        e.preventDefault();
        controller.setSplitCompare(!controller.splitCompare, 0.5);
      } else if (e.key === 'F9') {
        e.preventDefault();
        controller.setHudVisible(!controller.hudVisible);
      }
    });
  }

  if (CFG.addToOptions && typeof ConfigManager !== 'undefined' && typeof Window_Options !== 'undefined') {
    ConfigManager.paiEdgeSpanMode = controller.mode;

    const _ConfigManager_makeData = ConfigManager.makeData;
    ConfigManager.makeData = function () {
      const config = _ConfigManager_makeData.call(this);
      config.paiEdgeSpanMode = this.paiEdgeSpanMode;
      return config;
    };

    const _ConfigManager_applyData = ConfigManager.applyData;
    ConfigManager.applyData = function (config) {
      _ConfigManager_applyData.call(this, config);
      if (config.paiEdgeSpanMode && ALL_MODES.includes(config.paiEdgeSpanMode)) {
        this.paiEdgeSpanMode = config.paiEdgeSpanMode;
      }
      controller.setMode(this.paiEdgeSpanMode);
    };

    const isFullscreenActive = () => {
      if (typeof Graphics !== 'undefined' && typeof Graphics._isFullScreen === 'function') {
        return !!Graphics._isFullScreen();
      }
      return !!(document.fullscreenElement || document.webkitFullscreenElement);
    };

    const toggleNativeFullscreen = () => {
      if (typeof Graphics !== 'undefined') {
        if (isFullscreenActive()) {
          if (typeof Graphics._cancelFullScreen === 'function') Graphics._cancelFullScreen();
        } else {
          if (typeof Graphics._requestFullScreen === 'function') Graphics._requestFullScreen();
        }
      }
    };

    const _Window_Options_addGeneralOptions = Window_Options.prototype.addGeneralOptions;
    Window_Options.prototype.addGeneralOptions = function () {
      _Window_Options_addGeneralOptions.call(this);
      this.addCommand('AI Upscaler', 'paiEdgeSpanMode');
      this.addCommand('Fullscreen', 'paiFullscreen');
    };

    const _Window_Options_statusText = Window_Options.prototype.statusText;
    Window_Options.prototype.statusText = function (index) {
      const sym = this.commandSymbol(index);
      if (sym === 'paiEdgeSpanMode') {
        const val = this.getConfigValue(sym);
        return MODE_LABELS[val] || val;
      }
      if (sym === 'paiFullscreen') {
        return this.booleanStatusText(isFullscreenActive());
      }
      return _Window_Options_statusText.call(this, index);
    };

    const _Window_Options_processOk = Window_Options.prototype.processOk;
    Window_Options.prototype.processOk = function () {
      const sym = this.commandSymbol(this.index());
      if (sym === 'paiEdgeSpanMode') {
        this._cyclePaiMode(1);
        return;
      }
      if (sym === 'paiFullscreen') {
        toggleNativeFullscreen();
        this.redrawItem(this.index());
        SoundManager.playCursor();
        return;
      }
      _Window_Options_processOk.call(this);
    };

    const _Window_Options_cursorRight = Window_Options.prototype.cursorRight;
    Window_Options.prototype.cursorRight = function () {
      const sym = this.commandSymbol(this.index());
      if (sym === 'paiEdgeSpanMode') {
        this._cyclePaiMode(1);
        return;
      }
      if (sym === 'paiFullscreen') {
        if (!isFullscreenActive()) {
          toggleNativeFullscreen();
          this.redrawItem(this.index());
          SoundManager.playCursor();
        }
        return;
      }
      _Window_Options_cursorRight.call(this);
    };

    const _Window_Options_cursorLeft = Window_Options.prototype.cursorLeft;
    Window_Options.prototype.cursorLeft = function () {
      const sym = this.commandSymbol(this.index());
      if (sym === 'paiEdgeSpanMode') {
        this._cyclePaiMode(-1);
        return;
      }
      if (sym === 'paiFullscreen') {
        if (isFullscreenActive()) {
          toggleNativeFullscreen();
          this.redrawItem(this.index());
          SoundManager.playCursor();
        }
        return;
      }
      _Window_Options_cursorLeft.call(this);
    };

    Window_Options.prototype._cyclePaiMode = function (delta) {
      const cur = this.getConfigValue('paiEdgeSpanMode');
      const idx = Math.max(0, ALL_MODES.indexOf(cur));
      const next = ALL_MODES[(idx + delta + ALL_MODES.length) % ALL_MODES.length];
      this.changeValue('paiEdgeSpanMode', next);
      controller.setMode(next);
    };
  }
})();
