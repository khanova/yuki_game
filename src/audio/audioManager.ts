import * as THREE from 'three';
import { RelativisticAudioEngine } from './relativisticAudio';
import { RelativisticPhysicsEngine, ObserverRelativityMetrics } from '../space/relativityPhysics';

/**
 * Web Audio API soundscape & SFX engine for Yuki the Seal:
 * - Seamless sea-themed lofi hip-hop BGM with dynamic Surface <-> Underwater low-pass filter sweep!
 * - Smooth crossfade between coastal surface waves & deep underwater ambience!
 * - Relativistic Space Soundscape (SR/GR Doppler-shifted 3-body radio harmonics, Kerr frame-dragging
 *   hum, LIGO retarded-time BBH gravitational-wave chirp, and proper-frame helmet seal barks!).
 */

export class AudioManager {
  private ctx: AudioContext | null = null;
  private buffers = new Map<string, AudioBuffer>();

  private masterGain: GainNode | null = null;
  private musicGain: GainNode | null = null;
  private oceanBgmGain: GainNode | null = null;
  private spaceMusicGain: GainNode | null = null;
  private musicFilter: BiquadFilterNode | null = null;
  private sfxGain: GainNode | null = null;
  private uwAmbGain: GainNode | null = null;
  private surfAmbGain: GainNode | null = null;
  private readonly spaceAudio = new RelativisticAudioEngine();
  private inSpaceMode = false;

  private started = false;
  private muted = false;
  public volume = 0.68;

  private currentFilterFreq = 2200;
  private currentUnderRatio = 1.0;

  private readonly manifest: Record<string, string> = {
    bgm: '/audio/ocean_lofi_bgm.ogg',
    underwater_amb: '/audio/underwater_ambience.ogg',
    surface_amb: '/audio/surface_ambience.ogg',
    bark_1: '/audio/seal_bark_1.ogg',
    bark_2: '/audio/seal_bark_2.ogg',
    bark_3: '/audio/seal_bark_3.ogg',
    splash_breach: '/audio/splash_breach.ogg',
    splash_dive: '/audio/splash_dive.ogg',
    dash: '/audio/dash_whoosh.ogg',
    dolphin_1: '/audio/dolphin_chirp_1.ogg',
    dolphin_2: '/audio/dolphin_chirp_2.ogg',
  };

  private loadedPromise: Promise<void> | null = null;

  public async preload(): Promise<void> {
    if (this.loadedPromise) return this.loadedPromise;
    this.loadedPromise = this._loadAll();
    return this.loadedPromise;
  }

  private ensureContext(): AudioContext {
    if (!this.ctx) {
      const AC = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      this.ctx = new AC();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = this.muted ? 0.0 : this.volume;
      this.masterGain.connect(this.ctx.destination);

      // Unified Music chain (level-matched between Ocean BGM & Relativistic Space Score at ~-16 LUFS):
      //  - Ocean lofi BGM -> musicFilter -> oceanBgmGain -> musicGain -> masterGain (single Volume slider)
      //  - Relativistic Space Score -> spaceMusicGain -> musicGain -> masterGain
      this.musicGain = this.ctx.createGain();
      this.musicGain.gain.value = 0.88;
      this.musicGain.connect(this.masterGain);

      this.musicFilter = this.ctx.createBiquadFilter();
      this.musicFilter.type = 'lowpass';
      this.musicFilter.frequency.value = 2600;
      this.musicFilter.Q.value = 0.85;

      this.oceanBgmGain = this.ctx.createGain();
      this.oceanBgmGain.gain.value = 0.86;
      this.musicFilter.connect(this.oceanBgmGain);
      this.oceanBgmGain.connect(this.musicGain);

      this.spaceMusicGain = this.ctx.createGain();
      this.spaceMusicGain.gain.value = 1.0;
      this.spaceMusicGain.connect(this.musicGain);

      // SFX bus (balanced relative to music and scaled by the same single Volume slider!)
      this.sfxGain = this.ctx.createGain();
      this.sfxGain.gain.value = 0.92;
      this.sfxGain.connect(this.masterGain);

      // Ambience crossfade buses
      this.uwAmbGain = this.ctx.createGain();
      this.uwAmbGain.gain.value = 0.34;
      this.uwAmbGain.connect(this.sfxGain);

      this.surfAmbGain = this.ctx.createGain();
      this.surfAmbGain.gain.value = 0.0;
      this.surfAmbGain.connect(this.sfxGain);

      this.spaceAudio.init(this.ctx, this.sfxGain, this.spaceMusicGain);
    }
    return this.ctx;
  }

  private async _loadAll(): Promise<void> {
    const ctx = this.ensureContext();
    const entries = Object.entries(this.manifest);
    await Promise.all(
      entries.map(async ([key, url]) => {
        try {
          const resp = await fetch(url);
          if (!resp.ok) return;
          const arr = await resp.arrayBuffer();
          const decoded = await ctx.decodeAudioData(arr);
          this.buffers.set(key, decoded);
        } catch (err) {
          console.warn(`Audio load skipped for ${key}:`, err);
        }
      })
    );
  }

  public async start(): Promise<void> {
    const ctx = this.ensureContext();
    if (ctx.state === 'suspended') {
      await ctx.resume();
    }
    if (this.started) return;
    if (this.loadedPromise) await this.loadedPromise;
    else await this.preload();

    this.started = true;

    const startLoop = (key: string, dest: AudioNode | null) => {
      const buf = this.buffers.get(key);
      if (!buf || !dest || !this.ctx) return;
      const src = this.ctx.createBufferSource();
      src.buffer = buf;
      src.loop = true;
      src.connect(dest);
      src.start(0);
    };

    startLoop('bgm', this.musicFilter);
    startLoop('underwater_amb', this.uwAmbGain);
    startLoop('surface_amb', this.surfAmbGain);

    // Sync initial Ocean vs Space audio bus gains cleanly even if started after entering Space!
    this.setSpaceMode(this.inSpaceMode);
  }

  public setMuted(mute: boolean): void {
    this.muted = mute;
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(mute ? 0 : this.volume, this.ctx.currentTime, 0.06);
    }
  }

  public isMuted(): boolean {
    return this.muted;
  }

  public setVolume(vol: number): void {
    this.volume = Math.max(0, Math.min(1, vol));
    if (this.masterGain && this.ctx && !this.muted) {
      this.masterGain.gain.setTargetAtTime(this.volume, this.ctx.currentTime, 0.06);
    }
  }

  public setSpaceMode(inSpace: boolean): void {
    this.inSpaceMode = inSpace;
    this.spaceAudio.setActive(inSpace);
    if (!this.ctx || !this.oceanBgmGain || !this.uwAmbGain || !this.surfAmbGain) return;
    const now = this.ctx.currentTime;
    if (inSpace) {
      this.oceanBgmGain.gain.setTargetAtTime(0.0, now, 0.30);
      this.uwAmbGain.gain.setTargetAtTime(0.0, now, 0.20);
      this.surfAmbGain.gain.setTargetAtTime(0.0, now, 0.20);
    } else {
      const targetOceanGain = 0.78 + this.currentUnderRatio * 0.10;
      this.oceanBgmGain.gain.setTargetAtTime(targetOceanGain, now, 0.32);
    }
  }

  public playWormholeTraversal(toSpace: boolean): void {
    if (!this.started) return;
    this.spaceAudio.playWormholeTraversal(toSpace);
  }

  public playLatticeKeyGranted(): void {
    if (!this.started || !this.ctx || !this.sfxGain) return;
    const now = this.ctx.currentTime;
    // Crisp post-quantum lattice keygen ascending crystalline arpeggio (D5-F#5-A5-D6-E6)
    const notes = [587.33, 739.99, 880.0, 1174.66, 1318.51];
    notes.forEach((freq, i) => {
      if (!this.ctx || !this.sfxGain) return;
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = i % 2 === 0 ? 'sine' : 'triangle';
      osc.frequency.setValueAtTime(freq, now + i * 0.075);
      gain.gain.setValueAtTime(0.0001, now + i * 0.075);
      gain.gain.exponentialRampToValueAtTime(0.14, now + i * 0.075 + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + i * 0.075 + 0.36);
      osc.connect(gain);
      gain.connect(this.sfxGain);
      osc.start(now + i * 0.075);
      osc.stop(now + i * 0.075 + 0.38);
    });
  }

  public playLatticeSealUnlock(): void {
    if (!this.started || !this.ctx || !this.sfxGain) return;
    const now = this.ctx.currentTime;
    // Resonant emerald-cyan lattice barrier dissolution chord
    const notes = [293.66, 440.0, 587.33, 880.0, 1174.66];
    notes.forEach((freq, i) => {
      if (!this.ctx || !this.sfxGain) return;
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq, now + i * 0.06);
      osc.frequency.exponentialRampToValueAtTime(freq * 1.12, now + i * 0.06 + 0.85);
      gain.gain.setValueAtTime(0.0001, now + i * 0.06);
      gain.gain.exponentialRampToValueAtTime(0.12, now + i * 0.06 + 0.05);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + i * 0.06 + 0.92);
      osc.connect(gain);
      gain.connect(this.sfxGain);
      osc.start(now + i * 0.06);
      osc.stop(now + i * 0.06 + 0.96);
    });
  }

  public playLatticeSealBounce(): void {
    if (!this.started || !this.ctx || !this.sfxGain) return;
    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    const gain = this.ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(240, now);
    osc.frequency.exponentialRampToValueAtTime(115, now + 0.24);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(0.16, now + 0.015);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.26);
    osc.connect(gain);
    gain.connect(this.sfxGain);
    osc.start(now);
    osc.stop(now + 0.28);
  }

  public updateSpaceAudio(
    dtProper: number,
    camera: THREE.PerspectiveCamera,
    yukiPos: THREE.Vector3,
    yukiThrust: number,
    physics: RelativisticPhysicsEngine,
    metrics: ObserverRelativityMetrics
  ): void {
    if (!this.started || !this.inSpaceMode) return;
    this.spaceAudio.update(dtProper, camera, yukiPos, yukiThrust, physics, metrics);
  }

  /**
   * Pressurized spacesuit helmet seal bark: stays at Yuki's unchanged proper pitch (Principle of Relativity!)
   * with cozy helmet-comms bandpass EQ!
   */
  public playHelmetSealBark(): void {
    if (!this.started || !this.ctx || !this.sfxGain) return;
    const idx = 1 + Math.floor(Math.random() * 3);
    const buf = this.buffers.get(`bark_${idx}`);
    if (!buf) return;
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.playbackRate.value = 0.96 + Math.random() * 0.08;
    const bp = this.ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.value = 1150;
    bp.Q.value = 1.1;
    const g = this.ctx.createGain();
    g.gain.value = 0.92;
    src.connect(bp);
    bp.connect(g);
    g.connect(this.sfxGain);
    src.start(0);
  }

  /**
   * Smoothly sweep lofi BGM warmth & ocean ambience as camera transitions
   * between sunlit surface waves and deep underwater coral reefs!
   */
  public updateEnvironment(cameraY: number, dt: number): void {
    if (!this.started || this.inSpaceMode || !this.ctx || !this.musicFilter || !this.oceanBgmGain || !this.uwAmbGain || !this.surfAmbGain) return;
    const isUnder = cameraY < 0.08 ? 1.0 : 0.0;
    const depth = Math.max(0, -cameraY);

    this.currentUnderRatio += (isUnder - this.currentUnderRatio) * (1.0 - Math.exp(-5.5 * dt));

    // Bright crisp lofi hip-hop at surface (17.5 kHz) -> cozy warm mellow underwater filter (2.6k -> 1.4k in deep canyon!)
    const deepCutoff = Math.max(1350, 2900 - depth * 65);
    const targetFreq = this.currentUnderRatio * deepCutoff + (1.0 - this.currentUnderRatio) * 17500;
    this.currentFilterFreq += (targetFreq - this.currentFilterFreq) * (1.0 - Math.exp(-6.0 * dt));

    const now = this.ctx.currentTime;
    this.musicFilter.frequency.setTargetAtTime(this.currentFilterFreq, now, 0.05);
    // Gentle +1 dB makeup gain underwater so Ocean BGM loudness stays aligned across surface, underwater & Space!
    this.oceanBgmGain.gain.setTargetAtTime(0.78 + this.currentUnderRatio * 0.10, now, 0.08);
    this.uwAmbGain.gain.setTargetAtTime(0.32 * this.currentUnderRatio, now, 0.08);
    this.surfAmbGain.gain.setTargetAtTime(0.28 * (1.0 - this.currentUnderRatio), now, 0.08);
  }

  private playOneShot(key: string, volume = 1.0, rateMin = 0.94, rateMax = 1.06): void {
    if (!this.started || !this.ctx || !this.sfxGain) return;
    const buf = this.buffers.get(key);
    if (!buf) return;
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.playbackRate.value = rateMin + Math.random() * (rateMax - rateMin);
    const g = this.ctx.createGain();
    g.gain.value = volume;
    src.connect(g);
    g.connect(this.sfxGain);
    src.start(0);
  }

  public playSealBark(): void {
    const idx = 1 + Math.floor(Math.random() * 3);
    this.playOneShot(`bark_${idx}`, 0.85, 0.94, 1.08);
  }

  public playSplashBreach(scale = 1.0): void {
    this.playOneShot('splash_breach', 0.72 * Math.min(scale, 1.2), 0.92, 1.08);
  }

  public playSplashDive(scale = 1.0): void {
    this.playOneShot('splash_dive', 0.75 * Math.min(scale, 1.2), 0.92, 1.08);
  }

  public playDash(): void {
    this.playOneShot('dash', 0.62, 0.95, 1.08);
  }

  public playDolphinChirp(): void {
    const idx = 1 + Math.floor(Math.random() * 2);
    this.playOneShot(`dolphin_${idx}`, 0.56, 0.94, 1.07);
  }

  /**
   * Gentle, cozy two-note crystal/synth harmonic chime when DGX Spark starts speaking.
   */
  public playSparkChime(): void {
    if (!this.started || !this.ctx || !this.sfxGain) return;
    const now = this.ctx.currentTime;
    const notes = [659.25, 880.0]; // Soft E5 -> A5 warm interval
    notes.forEach((freq, i) => {
      if (!this.ctx || !this.sfxGain) return;
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq, now + i * 0.085);
      gain.gain.setValueAtTime(0.0001, now + i * 0.085);
      gain.gain.exponentialRampToValueAtTime(0.11, now + i * 0.085 + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + i * 0.085 + 0.24);
      osc.connect(gain);
      gain.connect(this.sfxGain);
      osc.start(now + i * 0.085);
      osc.stop(now + i * 0.085 + 0.26);
    });
  }
}
