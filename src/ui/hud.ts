import { ObserverRelativityMetrics, BbhPhase } from '../space/relativityPhysics';
import { SpaceBeaconScreenPos } from '../space/spaceLevel';
import { SpaceNavHudState, SpaceTargetId } from '../space/spaceNavigation';

export type GraphicsPreset = 'ultra' | 'high' | 'balanced' | 'laptop';

export interface HudCallbacks {
  onStartGame: () => void;
  onOpenChat: () => void;
  onInteractSeal: () => void;
  onToggleMute: () => boolean;
  onVolumeChange: (v: number) => void;
  onSensitivity: (v: number) => void;
  onInvertY: (v: boolean) => void;
  onGraphicsPreset: (preset: GraphicsPreset) => void;
  onModalToggle: (open: boolean) => void;
  onReplayBbhMerger?: () => void;
  onSelectSpaceTarget?: (id: SpaceTargetId) => void;
  onToggleSpaceAutopilot?: () => void;
  onUnlockSpaceTarget?: () => void;
}

export class GameHUD {
  private root: HTMLElement;
  private titleOverlay!: HTMLElement;
  private diveBtn!: HTMLButtonElement;
  private hudLayer!: HTMLElement;
  private depthEl!: HTMLElement;
  private speedEl!: HTMLElement;
  private muteBtn!: HTMLButtonElement;
  private staminaWrap!: HTMLElement;
  private staminaFg!: SVGCircleElement;
  private modalEl!: HTMLElement;
  private volumeSliderEl!: HTMLInputElement;
  private gpuBadgeEl!: HTMLElement;
  private fpsBadgeEl!: HTMLElement;
  private presetBtns: HTMLButtonElement[] = [];

  private zenHidden = false;
  private modalOpen = false;
  private chatActive = false;
  private inSpaceMode = false;
  private controlsBar!: HTMLElement;
  private oceanPillEl!: HTMLElement;
  private latticeKeyPillEl!: HTMLElement;
  private latticeKeyIconEl!: HTMLElement;
  private latticeKeyTextEl!: HTMLElement;
  private spaceTelemetryEl!: HTMLElement;
  private spaceVelEl!: HTMLElement;
  private spaceGammaEl!: HTMLElement;
  private spaceGravDilEl!: HTMLElement;
  private spaceRedshiftEl!: HTMLElement;
  private spaceClockEl!: HTMLElement;
  private spaceBbhEl!: HTMLElement;
  private spaceModeTagEl!: HTMLElement;
  private spaceAlertEl!: HTMLElement;
  private spaceBeaconsEl!: HTMLElement;
  private beaconEls = new Map<string, HTMLElement>();
  private lockReticleEl!: HTMLElement;
  private lockReticleBoxEl!: HTMLElement;
  private lockReticleNameEl!: HTMLElement;
  private lockReticleMetaEl!: HTMLElement;
  private lockReticlePhaseEl!: HTMLElement;
  private spaceNavBarEl!: HTMLElement;
  private spaceNavDotEl!: HTMLElement;
  private spaceNavNameEl!: HTMLElement;
  private spaceNavDistEl!: HTMLElement;
  private spaceAutopilotBtn!: HTMLButtonElement;
  private spaceUnlockBtn!: HTMLButtonElement;
  private interactPromptBtn!: HTMLButtonElement;
  private interactPromptLabel!: HTMLElement;
  private echoToastEl!: HTMLElement;
  private echoToastTimer: number | null = null;
  private nearbySealAvailable = false;
  private callbacks: HudCallbacks;

  constructor(root: HTMLElement, callbacks: HudCallbacks) {
    this.root = root;
    this.callbacks = callbacks;
    this.buildDOM();
  }

  private buildDOM(): void {
    this.root.innerHTML = `
      <div class="title-overlay" id="title-overlay">
        <div class="title-card">
          <div class="title-kicker">Anime Ocean Sanctuary</div>
          <h1 class="title-main">Yuki the Seal</h1>
          <p class="title-sub">
            Swim freely between sunlit coral shallows, palm-fringed Japanese shrine islands,
            sunken stone terraces, and a glowing deep-sea trench alongside playful marine life.
          </p>
          <button class="dive-btn" id="dive-btn" disabled>Loading Ocean...</button>
          <div class="title-hint-row">
            <span><span class="keycap">WASD</span>Swim</span>
            <span><span class="keycap">Space</span>Ascend &amp; Breach</span>
            <span><span class="keycap">C</span>Dive</span>
            <span><span class="keycap">Shift</span>Hydro-Dash</span>
            <span><span class="keycap">F</span>Seal Bark</span>
            <span><span class="keycap">R</span>Barrel Roll</span>
          </div>
        </div>
      </div>

      <div class="hud-layer" id="hud-layer" style="display:none">
        <div class="space-beacons-layer" id="space-beacons-layer" style="display:none">
          <div class="space-lock-reticle" id="space-lock-reticle" style="display:none">
            <div class="lock-reticle-box" id="lock-reticle-box">
              <span class="lock-corner tl"></span>
              <span class="lock-corner tr"></span>
              <span class="lock-corner bl"></span>
              <span class="lock-corner br"></span>
            </div>
            <div class="lock-reticle-info">
              <div class="lock-reticle-name" id="lock-reticle-name"></div>
              <div class="lock-reticle-meta" id="lock-reticle-meta"></div>
              <div class="lock-reticle-phase" id="lock-reticle-phase" style="display:none"></div>
            </div>
          </div>
        </div>

        <div class="hud-top-left">
          <div class="pill-badge" id="ocean-pill">
            <span>🌊</span>
            <span class="depth-val" id="depth-val">4.4m</span>
            <span style="opacity:0.35">|</span>
            <span class="speed-val" id="speed-val">0.0 kt</span>
          </div>

          <div class="pill-badge lattice-key-pill" id="lattice-key-pill" style="display:none">
            <span id="lattice-key-icon">🔑</span>
            <span class="lattice-key-text" id="lattice-key-text">ML-KEM Keys · Wormhole Cave</span>
          </div>

          <div class="space-telemetry" id="space-telemetry" style="display:none">
            <div class="space-tel-row space-tel-main">
              <span class="space-vel" id="space-vel">0.000c</span>
              <span class="space-sep">|</span>
              <span class="space-metric" id="space-gamma">γ = 1.000</span>
              <span class="space-sep">|</span>
              <span class="space-metric" id="space-grav-dil">GR 1/α = 1.00×</span>
            </div>
            <div class="space-tel-row space-tel-sub">
              <span id="space-redshift">z_g = 0.000 · dt/dτ = 1.00×</span>
            </div>
            <div class="space-tel-row space-tel-clocks">
              <span id="space-clocks">Yuki τ 00:00.0 · Coord t 00:00.0</span>
            </div>
            <div class="space-tel-row space-tel-status">
              <span class="space-bbh-pill" id="space-bbh-pill">BBH: INSPIRAL</span>
              <span class="space-mode-pill" id="space-mode-pill">Inertial Assist</span>
            </div>
          </div>
        </div>

        <div class="space-alert-banner" id="space-alert-banner"></div>

        <div class="hud-top-right">
          <button class="chat-open-pill" id="chat-open-btn" title="Talk to Yuki (T)">
            <span>💬</span>
            <span>Chat with Yuki</span>
            <span class="pill-key">T</span>
          </button>
          <button class="icon-btn" id="mute-btn" title="Toggle Audio (M)">🔊</button>
          <button class="icon-btn" id="settings-btn" title="Settings (Esc)">⚙️</button>
        </div>

        <div class="stamina-wrap" id="stamina-wrap">
          <svg viewBox="0 0 60 60">
            <circle class="stamina-bg" cx="30" cy="30" r="23"></circle>
            <circle class="stamina-fg" id="stamina-fg" cx="30" cy="30" r="23" stroke-dasharray="144.51" stroke-dashoffset="0"></circle>
          </svg>
        </div>

        <div class="seal-echo-toast" id="seal-echo-toast" aria-live="polite"></div>

        <button class="seal-interact-prompt" id="seal-interact-prompt" type="button" aria-hidden="true">
          <span class="pill-key">E</span>
          <span id="seal-interact-label">Talk to Otto (Seehund)</span>
        </button>

        <div class="space-nav-bar" id="space-nav-bar" style="display:none">
          <span class="space-nav-dot" id="space-nav-dot"></span>
          <span class="space-nav-name" id="space-nav-name">Kerr Black Hole</span>
          <span class="space-nav-dist" id="space-nav-dist">1450u</span>
          <button class="space-nav-btn autopilot" id="space-autopilot-btn" type="button" title="Toggle Relativistic Autopilot (P)">
            🚀 Autopilot <span class="pill-key">P</span>
          </button>
          <button class="space-nav-btn unlock" id="space-unlock-btn" type="button" title="Unlock Target (L)">
            ✕ <span class="pill-key">L</span>
          </button>
        </div>

        <div class="controls-bar" id="controls-bar">
          <span><span class="keycap">WASD</span>Swim</span>
          <span><span class="keycap">Mouse</span>Orbit</span>
          <span><span class="keycap">Space / C</span>Up / Down</span>
          <span><span class="keycap">Shift</span>Dash</span>
          <span><span class="keycap">F</span>Bark</span>
          <span><span class="keycap">T</span>Chat</span>
          <span><span class="keycap">H</span>Zen HUD</span>
        </div>
      </div>

      <div class="modal-backdrop" id="modal-backdrop">
        <div class="modal-panel">
          <div class="modal-header">
            <h2 class="modal-title">Settings</h2>
            <button class="close-btn" id="close-modal-btn">Resume Swimming</button>
          </div>

          <div class="section-label">Audio &amp; Controls</div>
          <div class="setting-row">
            <span>Volume</span>
            <input type="range" id="volume-slider" min="0" max="1" step="0.02" value="0.68" />
          </div>
          <div class="setting-row">
            <span>Camera Sensitivity</span>
            <input type="range" id="sens-slider" min="0.3" max="2.2" step="0.1" value="1.0" />
          </div>
          <div class="setting-row">
            <span>Invert Camera Y-Axis</span>
            <input type="checkbox" id="invert-y-check" />
          </div>

          <div class="section-label">Graphics &amp; GPU</div>
          <div class="setting-row">
            <span>Quality Preset</span>
            <div class="preset-group">
              <button class="preset-btn active" data-preset="ultra">Ultra (GB10)</button>
              <button class="preset-btn" data-preset="high">High</button>
              <button class="preset-btn" data-preset="balanced">Balanced</button>
              <button class="preset-btn" data-preset="laptop">Laptop (iGPU)</button>
            </div>
          </div>
          <div class="setting-row" style="opacity:0.86; font-size:12.5px">
            <span>Live Frame Rate</span>
            <span id="fps-badge" style="color:#88ffe0; font-weight:700">-- fps</span>
          </div>
          <div class="setting-row" style="border-bottom:none; opacity:0.82; font-size:12.5px">
            <span>Active WebGL GPU</span>
            <span id="gpu-badge" style="color:var(--aqua-accent); font-weight:700">Detecting...</span>
          </div>
        </div>
      </div>
    `;

    this.titleOverlay = this.root.querySelector('#title-overlay')!;
    this.diveBtn = this.root.querySelector('#dive-btn')!;
    this.hudLayer = this.root.querySelector('#hud-layer')!;
    this.depthEl = this.root.querySelector('#depth-val')!;
    this.speedEl = this.root.querySelector('#speed-val')!;
    this.muteBtn = this.root.querySelector('#mute-btn')!;
    this.staminaWrap = this.root.querySelector('#stamina-wrap')!;
    this.staminaFg = this.root.querySelector('#stamina-fg')!;
    this.modalEl = this.root.querySelector('#modal-backdrop')!;
    this.volumeSliderEl = this.root.querySelector('#volume-slider') as HTMLInputElement;
    this.gpuBadgeEl = this.root.querySelector('#gpu-badge')!;
    this.fpsBadgeEl = this.root.querySelector('#fps-badge')!;
    this.controlsBar = this.root.querySelector('#controls-bar')!;
    this.oceanPillEl = this.root.querySelector('#ocean-pill')!;
    this.latticeKeyPillEl = this.root.querySelector('#lattice-key-pill')!;
    this.latticeKeyIconEl = this.root.querySelector('#lattice-key-icon')!;
    this.latticeKeyTextEl = this.root.querySelector('#lattice-key-text')!;
    this.spaceTelemetryEl = this.root.querySelector('#space-telemetry')!;
    this.spaceVelEl = this.root.querySelector('#space-vel')!;
    this.spaceGammaEl = this.root.querySelector('#space-gamma')!;
    this.spaceGravDilEl = this.root.querySelector('#space-grav-dil')!;
    this.spaceRedshiftEl = this.root.querySelector('#space-redshift')!;
    this.spaceClockEl = this.root.querySelector('#space-clocks')!;
    this.spaceBbhEl = this.root.querySelector('#space-bbh-pill')!;
    this.spaceModeTagEl = this.root.querySelector('#space-mode-pill')!;
    this.spaceAlertEl = this.root.querySelector('#space-alert-banner')!;
    this.spaceBeaconsEl = this.root.querySelector('#space-beacons-layer')!;
    this.lockReticleEl = this.root.querySelector('#space-lock-reticle')!;
    this.lockReticleBoxEl = this.root.querySelector('#lock-reticle-box')!;
    this.lockReticleNameEl = this.root.querySelector('#lock-reticle-name')!;
    this.lockReticleMetaEl = this.root.querySelector('#lock-reticle-meta')!;
    this.lockReticlePhaseEl = this.root.querySelector('#lock-reticle-phase')!;
    this.spaceNavBarEl = this.root.querySelector('#space-nav-bar')!;
    this.spaceNavDotEl = this.root.querySelector('#space-nav-dot')!;
    this.spaceNavNameEl = this.root.querySelector('#space-nav-name')!;
    this.spaceNavDistEl = this.root.querySelector('#space-nav-dist')!;
    this.spaceAutopilotBtn = this.root.querySelector('#space-autopilot-btn')!;
    this.spaceUnlockBtn = this.root.querySelector('#space-unlock-btn')!;
    this.spaceAutopilotBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      this.callbacks.onToggleSpaceAutopilot?.();
    });
    this.spaceUnlockBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      this.callbacks.onUnlockSpaceTarget?.();
    });
    this.interactPromptBtn = this.root.querySelector('#seal-interact-prompt')!;
    this.interactPromptLabel = this.root.querySelector('#seal-interact-label')!;
    this.echoToastEl = this.root.querySelector('#seal-echo-toast')!;
    this.interactPromptBtn.addEventListener('click', () => {
      if (this.nearbySealAvailable && !this.chatActive && !this.modalOpen) {
        this.callbacks.onInteractSeal();
      }
    });

    this.diveBtn.addEventListener('click', () => {
      this.titleOverlay.classList.add('hidden');
      this.hudLayer.style.display = 'block';
      this.callbacks.onStartGame();
    });

    this.muteBtn.addEventListener('click', () => {
      const muted = this.callbacks.onToggleMute();
      this.muteBtn.textContent = muted ? '🔇' : '🔊';
    });

    this.root.querySelector('#chat-open-btn')!.addEventListener('click', () => this.callbacks.onOpenChat());
    this.root.querySelector('#settings-btn')!.addEventListener('click', () => this.setModalOpen(true));
    this.root.querySelector('#close-modal-btn')!.addEventListener('click', () => this.setModalOpen(false));

    this.volumeSliderEl.addEventListener('input', (e) => {
      this.callbacks.onVolumeChange(parseFloat((e.target as HTMLInputElement).value));
    });
    (this.root.querySelector('#sens-slider') as HTMLInputElement).addEventListener('input', (e) => {
      this.callbacks.onSensitivity(parseFloat((e.target as HTMLInputElement).value));
    });
    (this.root.querySelector('#invert-y-check') as HTMLInputElement).addEventListener('change', (e) => {
      this.callbacks.onInvertY((e.target as HTMLInputElement).checked);
    });

    this.presetBtns = Array.from(this.root.querySelectorAll('.preset-btn')) as HTMLButtonElement[];
    for (const btn of this.presetBtns) {
      btn.addEventListener('click', () => {
        this.setActiveGraphicsPreset(btn.dataset.preset as GraphicsPreset);
        this.callbacks.onGraphicsPreset(btn.dataset.preset as GraphicsPreset);
      });
    }

    window.addEventListener('keydown', (e) => {
      if (this.titleOverlay && !this.titleOverlay.classList.contains('hidden')) return;
      // Ignore hotkeys while typing inside the chat input!
      const activeTag = (document.activeElement?.tagName || '').toLowerCase();
      if (activeTag === 'input' || activeTag === 'textarea') return;
      if (this.chatActive) return;

      if (e.code === 'KeyT') {
        e.preventDefault();
        this.callbacks.onOpenChat();
      } else if (e.code === 'KeyE') {
        if (this.nearbySealAvailable && !this.modalOpen) {
          e.preventDefault();
          this.callbacks.onInteractSeal();
        }
      } else if (e.code === 'KeyH') {
        this.zenHidden = !this.zenHidden;
        this.hudLayer.classList.toggle('zen-hidden', this.zenHidden);
      } else if (e.code === 'KeyM') {
        const muted = this.callbacks.onToggleMute();
        this.muteBtn.textContent = muted ? '🔇' : '🔊';
      } else if (e.code === 'KeyV' && this.inSpaceMode) {
        this.callbacks.onReplayBbhMerger?.();
      } else if (e.code === 'Escape') {
        if (document.pointerLockElement) return;
        this.setModalOpen(!this.modalOpen);
      }
    });
  }

  public setReady(): void {
    this.diveBtn.disabled = false;
    this.diveBtn.textContent = 'Dive Into the Ocean';
  }

  public setGpuName(name: string): void {
    this.gpuBadgeEl.textContent = name;
  }

  public setVolumeValue(vol: number): void {
    if (this.volumeSliderEl) {
      this.volumeSliderEl.value = String(Math.max(0, Math.min(1, vol)));
    }
  }

  public setActiveGraphicsPreset(preset: GraphicsPreset): void {
    for (const btn of this.presetBtns) {
      btn.classList.toggle('active', btn.dataset.preset === preset);
    }
  }

  public setPerfReadout(fps: number, detail: string): void {
    if (!this.fpsBadgeEl) return;
    this.fpsBadgeEl.textContent = `${Math.round(fps)} fps · ${detail}`;
  }

  public setModalOpen(open: boolean): void {
    this.modalOpen = open;
    this.modalEl.classList.toggle('open', open);
    if (open && document.pointerLockElement) {
      document.exitPointerLock();
    }
    this.callbacks.onModalToggle(open);
  }

  public setChatActive(active: boolean): void {
    this.chatActive = active;
    if (this.controlsBar) {
      this.controlsBar.style.opacity = active ? '0' : '1';
      this.controlsBar.style.pointerEvents = active ? 'none' : 'auto';
    }
    const openBtn = this.root.querySelector('#chat-open-btn') as HTMLElement | null;
    if (openBtn) {
      openBtn.style.display = active ? 'none' : 'flex';
    }
    if (active) {
      this.setNearbySealPrompt(null);
    }
  }

  public setNearbySealPrompt(label: string | null): void {
    const show = Boolean(label) && !this.chatActive && !this.modalOpen;
    this.nearbySealAvailable = show;
    if (label) {
      this.interactPromptLabel.textContent = label;
    }
    this.interactPromptBtn.classList.toggle('visible', show);
    this.interactPromptBtn.setAttribute('aria-hidden', show ? 'false' : 'true');
  }

  public showSealEchoToast(text: string, allowInChat = false): void {
    if (this.modalOpen || (this.chatActive && !allowInChat)) return;
    this.echoToastEl.textContent = text;
    this.echoToastEl.classList.add('visible');
    if (this.echoToastTimer !== null) {
      window.clearTimeout(this.echoToastTimer);
    }
    const durationMs = Math.max(5200, Math.min(8200, text.length * 62));
    this.echoToastTimer = window.setTimeout(() => {
      this.echoToastEl.classList.remove('visible');
      this.echoToastTimer = null;
    }, durationMs);
  }

  public updateTelemetry(
    depthMeters: number,
    speedMps: number,
    stamina: number,
    isAirborne: boolean,
    staminaExhausted = false
  ): void {
    if (isAirborne) {
      this.depthEl.textContent = `↑ ${Math.max(0, -depthMeters).toFixed(1)}m`;
    } else {
      this.depthEl.textContent = `${Math.max(0, depthMeters).toFixed(1)}m`;
    }
    const knots = speedMps * 1.94384;
    this.speedEl.textContent = `${knots.toFixed(1)} kt`;

    const showWheel = stamina < 0.99 || staminaExhausted;
    this.staminaWrap.classList.toggle('visible', showWheel);
    const circ = 144.51;
    this.staminaFg.setAttribute('stroke-dashoffset', String(circ * (1 - stamina)));
    this.staminaFg.classList.toggle('low', stamina < 0.28 || staminaExhausted);
  }

  public setSpaceMode(inSpace: boolean): void {
    this.inSpaceMode = inSpace;
    this.oceanPillEl.style.display = inSpace ? 'none' : 'flex';
    if (inSpace) {
      this.latticeKeyPillEl.style.display = 'none';
    }
    this.spaceTelemetryEl.style.display = inSpace ? 'flex' : 'none';
    this.spaceBeaconsEl.style.display = inSpace ? 'block' : 'none';
    this.echoToastEl.classList.toggle('space-toast', inSpace);
    if (inSpace) {
      this.staminaWrap.classList.remove('visible');
      this.controlsBar.innerHTML = `
        <span><span class="keycap">WASD</span>Thrust</span>
        <span><span class="keycap">Shift</span>Photon Drive</span>
        <span><span class="keycap">L / Tab</span>Lock Target</span>
        <span><span class="keycap">P</span>Autopilot</span>
        <span><span class="keycap">X</span>Brake</span>
        <span><span class="keycap">G</span>Geodesic</span>
        <span><span class="keycap">V</span>Reset BBH</span>
        <span><span class="keycap">F</span>Sonar</span>
        <span><span class="keycap">T</span>Chat</span>
        <span><span class="keycap">H</span>Zen</span>
      `;
    } else {
      this.spaceAlertEl.classList.remove('visible');
      this.lockReticleEl.style.display = 'none';
      this.spaceNavBarEl.style.display = 'none';
      this.controlsBar.innerHTML = `
        <span><span class="keycap">WASD</span>Swim</span>
        <span><span class="keycap">Mouse</span>Orbit</span>
        <span><span class="keycap">Space / C</span>Up / Down</span>
        <span><span class="keycap">Shift</span>Dash</span>
        <span><span class="keycap">F</span>Bark</span>
        <span><span class="keycap">T</span>Chat</span>
        <span><span class="keycap">H</span>Zen HUD</span>
      `;
    }
  }

  public updateLatticeCompass(
    visible: boolean,
    text: string,
    icon = '🔑',
    tone: 'anomaly' | 'spark' | 'key' = 'key'
  ): void {
    if (this.inSpaceMode || !visible) {
      this.latticeKeyPillEl.style.display = 'none';
      return;
    }
    this.latticeKeyPillEl.style.display = 'flex';
    this.latticeKeyPillEl.classList.toggle('tone-anomaly', tone === 'anomaly');
    this.latticeKeyPillEl.classList.toggle('tone-spark', tone === 'spark');
    this.latticeKeyIconEl.textContent = icon;
    this.latticeKeyTextEl.textContent = text;
  }

  private formatClock(sec: number): string {
    const mins = Math.floor(sec / 60);
    const rem = sec - mins * 60;
    return `${String(mins).padStart(2, '0')}:${rem.toFixed(1).padStart(4, '0')}`;
  }

  public updateSpaceTelemetry(
    metrics: ObserverRelativityMetrics,
    bbhPhase: BbhPhase,
    geodesicFreeFall: boolean,
    beacons: SpaceBeaconScreenPos[],
    navState?: SpaceNavHudState
  ): void {
    if (!this.inSpaceMode) return;

    this.spaceVelEl.textContent = `${metrics.beta.toFixed(3)}c`;
    this.spaceVelEl.style.color =
      metrics.beta > 0.85 ? '#d4b8ff' : metrics.beta > 0.45 ? '#8ef4ff' : '#ffe382';

    this.spaceGammaEl.textContent = `γ = ${metrics.gamma.toFixed(2)}`;
    const grDil = 1.0 / Math.max(0.05, metrics.lapseAlpha);
    this.spaceGravDilEl.textContent = `GR 1/α = ${grDil.toFixed(2)}×`;

    const fwdDopp = Math.sqrt((1 + metrics.beta) / Math.max(1e-4, 1 - metrics.beta)) / Math.max(0.05, metrics.lapseAlpha);
    const beamD4 = Math.pow(fwdDopp, 4);
    const beamStr = beamD4 >= 1000 ? `${(beamD4 / 1000).toFixed(1)}k×` : `${beamD4.toFixed(1)}×`;
    this.spaceRedshiftEl.textContent = `z_g = ${metrics.gravRedshiftZ.toFixed(3)} · dt/dτ = ${metrics.timeDilationRate.toFixed(2)}× · Beam ${beamStr}`;
    this.spaceRedshiftEl.style.color =
      metrics.timeDilationRate >= 3.0 ? '#ffe08a' : metrics.timeDilationRate >= 1.5 ? '#9ef5ff' : '';
    const twinDrift = Math.max(0, metrics.coordTime - metrics.properTime);
    const driftStr = twinDrift >= 0.5 ? `  ·  Δt +${this.formatClock(twinDrift)}` : '';
    this.spaceClockEl.textContent = `Yuki τ ${this.formatClock(metrics.properTime)}  ·  Coord t ${this.formatClock(metrics.coordTime)}${driftStr}`;

    const strain = Math.hypot(metrics.gwStrainPlus, metrics.gwStrainCross);
    this.spaceBbhEl.textContent = `BBH: ${bbhPhase.toUpperCase()} · h ${(strain * 1000).toFixed(1)}e-3`;
    this.spaceBbhEl.classList.toggle('chirping', bbhPhase === 'chirp' || bbhPhase === 'merger');

    this.spaceModeTagEl.textContent = geodesicFreeFall ? 'Pure GR Geodesic' : 'Inertial Assist';
    this.spaceModeTagEl.classList.toggle('geodesic', geodesicFreeFall);

    // Ergosphere / Event Horizon / Relativistic Regime Alert Banner
    if (metrics.inErgosphere) {
      this.spaceAlertEl.textContent = `⚡ INSIDE KERR ERGOSPHERE — Lense-Thirring Frame Dragging ${(metrics.frameDragSpeed * 100).toFixed(0)}% c!`;
      this.spaceAlertEl.classList.add('visible');
    } else if (metrics.nearHorizonWarning) {
      this.spaceAlertEl.textContent = `⚠️ EXTREME SPACETIME CURVATURE — Strong Gravitational Time Dilation (${grDil.toFixed(1)}×) & Blueshift!`;
      this.spaceAlertEl.classList.add('visible');
    } else {
      this.spaceAlertEl.classList.remove('visible');
    }

    // Update Relativistically-Aberrated Diegetic Space Beacons (clickable to Lock On!)
    const hideBeacons = this.chatActive || this.modalOpen || this.zenHidden;
    this.spaceBeaconsEl.style.opacity = hideBeacons ? '0' : '1';
    for (const b of beacons) {
      let el = this.beaconEls.get(b.id);
      if (!el) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'space-beacon';
        btn.title = 'Click to Lock Camera (L)';
        btn.innerHTML = `<span class="beacon-dot"></span><span class="beacon-text"><span class="beacon-name"></span><span class="beacon-sub"></span></span>`;
        const targetId = b.id;
        btn.addEventListener('click', (e) => {
          e.stopPropagation();
          this.callbacks.onSelectSpaceTarget?.(targetId);
        });
        this.spaceBeaconsEl.appendChild(btn);
        this.beaconEls.set(b.id, btn);
        el = btn;
      }
      if (!b.visible || hideBeacons) {
        el.style.display = 'none';
      } else {
        el.style.display = 'flex';
        el.classList.toggle('secondary', !b.isPrimary);
        el.style.left = `${(b.x * 100).toFixed(2)}%`;
        el.style.top = `${(b.y * 100).toFixed(2)}%`;
        (el.querySelector('.beacon-dot') as HTMLElement).style.background = b.color;
        (el.querySelector('.beacon-dot') as HTMLElement).style.boxShadow = `0 0 10px ${b.color}`;
        (el.querySelector('.beacon-name') as HTMLElement).textContent = b.label;
        (el.querySelector('.beacon-sub') as HTMLElement).textContent = `${b.sublabel} · ${Math.round(b.distance)}u`;
      }
    }

    // Update Outer Wilds–style Target Lock-On Diamond Reticle & Autopilot Control Bar!
    if (navState && navState.lockedId && !hideBeacons) {
      this.lockReticleEl.style.display = 'flex';
      this.lockReticleEl.style.left = `${(navState.screenX * 100).toFixed(2)}%`;
      this.lockReticleEl.style.top = `${(navState.screenY * 100).toFixed(2)}%`;
      this.lockReticleEl.style.setProperty('--lock-color', navState.color);
      this.lockReticleEl.classList.toggle('offscreen', !navState.onScreen);
      this.lockReticleEl.classList.toggle('autopilot', navState.autopilotActive);
      this.lockReticleEl.classList.toggle('braking', navState.autopilotPhase === 'braking');
      this.lockReticleBoxEl.style.transform = navState.onScreen
        ? ''
        : `rotate(${(navState.edgeAngleRad * 180 / Math.PI + 90).toFixed(1)}deg)`;

      this.lockReticleNameEl.textContent = navState.label;
      const distStr = `${Math.round(navState.distance)}u`;
      const absClose = Math.abs(navState.closingSpeed);
      let velStr: string;
      if (absClose < 3.5) {
        velStr = '● MATCHED';
      } else {
        const sign = navState.closingSpeed > 0 ? '+' : '-';
        const betaPart = Math.abs(navState.closingBeta) >= 0.08 ? ` (${Math.abs(navState.closingBeta).toFixed(2)}c)` : '';
        velStr = `${navState.closingSpeed > 0 ? '▼' : '▲'} ${sign}${Math.round(absClose)} u/s${betaPart}`;
      }
      this.lockReticleMetaEl.textContent = `${distStr}  ·  ${velStr}`;
      this.lockReticleMetaEl.classList.toggle('receding', navState.closingSpeed < -3.5);
      this.lockReticleMetaEl.classList.toggle('matched', absClose < 3.5);

      if (navState.autopilotActive) {
        const phaseLabels: Record<string, string> = {
          aligning: 'AUTOPILOT · ALIGNING',
          accelerating: 'AUTOPILOT · PHOTON ACCEL',
          braking: 'AUTOPILOT · RETRO-BRAKING',
          matching: 'AUTOPILOT · VELOCITY MATCH',
        };
        this.lockReticlePhaseEl.textContent = phaseLabels[navState.autopilotPhase] ?? 'AUTOPILOT ACTIVE';
        this.lockReticlePhaseEl.style.display = 'inline-block';
      } else {
        this.lockReticlePhaseEl.style.display = 'none';
      }

      this.spaceNavBarEl.style.display = 'flex';
      this.spaceNavDotEl.style.background = navState.color;
      this.spaceNavDotEl.style.boxShadow = `0 0 10px ${navState.color}`;
      this.spaceNavNameEl.textContent = navState.label;
      this.spaceNavDistEl.textContent = distStr;
      this.spaceAutopilotBtn.classList.toggle('engaged', navState.autopilotActive);
      this.spaceAutopilotBtn.innerHTML = navState.autopilotActive
        ? `⏹ Abort Autopilot <span class="pill-key">P</span>`
        : `🚀 Autopilot <span class="pill-key">P</span>`;
    } else {
      this.lockReticleEl.style.display = 'none';
      this.spaceNavBarEl.style.display = 'none';
    }
  }
}
