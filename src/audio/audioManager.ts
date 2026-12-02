/**
 * Web Audio API soundscape & SFX engine for Yuki the Seal:
 * - Seamless sea-themed lofi hip-hop BGM with dynamic Surface <-> Underwater low-pass filter sweep!
 * - Smooth crossfade between coastal surface waves & deep underwater ambience!
 * - Pitch-varied cute seal barks, dolphin chirps, splashes, hydro-dash, & BotW chimes!
 */

export class AudioManager {
  private ctx: AudioContext | null = null;
  private buffers = new Map<string, AudioBuffer>();

  private masterGain: GainNode | null = null;
  private musicGain: GainNode | null = null;
  private musicFilter: BiquadFilterNode | null = null;
  private sfxGain: GainNode | null = null;
  private uwAmbGain: GainNode | null = null;
  private surfAmbGain: GainNode | null = null;

  private started = false;
  private muted = false;
  public musicVolume = 0.62;
  public sfxVolume = 0.78;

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
      this.masterGain.gain.value = 1.0;
      this.masterGain.connect(this.ctx.destination);

      // Music chain: bgm -> musicFilter (underwater LP sweep!) -> musicGain -> master
      this.musicFilter = this.ctx.createBiquadFilter();
      this.musicFilter.type = 'lowpass';
      this.musicFilter.frequency.value = 2600;
      this.musicFilter.Q.value = 0.85;

      this.musicGain = this.ctx.createGain();
      this.musicGain.gain.value = this.musicVolume;
      this.musicFilter.connect(this.musicGain);
      this.musicGain.connect(this.masterGain);

      // SFX bus
      this.sfxGain = this.ctx.createGain();
      this.sfxGain.gain.value = this.sfxVolume;
      this.sfxGain.connect(this.masterGain);

      // Ambience crossfade buses
      this.uwAmbGain = this.ctx.createGain();
      this.uwAmbGain.gain.value = 0.34;
      this.uwAmbGain.connect(this.sfxGain);

      this.surfAmbGain = this.ctx.createGain();
      this.surfAmbGain.gain.value = 0.0;
      this.surfAmbGain.connect(this.sfxGain);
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
  }

  public setMuted(mute: boolean): void {
    this.muted = mute;
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(mute ? 0 : 1, this.ctx.currentTime, 0.06);
    }
  }

  public isMuted(): boolean {
    return this.muted;
  }

  public setMusicVolume(vol: number): void {
    this.musicVolume = vol;
    if (this.musicGain && this.ctx) {
      this.musicGain.gain.setTargetAtTime(vol, this.ctx.currentTime, 0.08);
    }
  }

  public setSfxVolume(vol: number): void {
    this.sfxVolume = vol;
    if (this.sfxGain && this.ctx) {
      this.sfxGain.gain.setTargetAtTime(vol, this.ctx.currentTime, 0.08);
    }
  }

  /**
   * Smoothly sweep lofi BGM warmth & ocean ambience as camera transitions
   * between sunlit surface waves and deep underwater coral reefs!
   */
  public updateEnvironment(cameraY: number, dt: number): void {
    if (!this.started || !this.ctx || !this.musicFilter || !this.uwAmbGain || !this.surfAmbGain) return;
    const isUnder = cameraY < 0.08 ? 1.0 : 0.0;
    const depth = Math.max(0, -cameraY);

    this.currentUnderRatio += (isUnder - this.currentUnderRatio) * (1.0 - Math.exp(-5.5 * dt));

    // Bright crisp lofi hip-hop at surface (17.5 kHz) -> cozy warm mellow underwater filter (2.6k -> 1.4k in deep canyon!)
    const deepCutoff = Math.max(1350, 2900 - depth * 65);
    const targetFreq = this.currentUnderRatio * deepCutoff + (1.0 - this.currentUnderRatio) * 17500;
    this.currentFilterFreq += (targetFreq - this.currentFilterFreq) * (1.0 - Math.exp(-6.0 * dt));

    const now = this.ctx.currentTime;
    this.musicFilter.frequency.setTargetAtTime(this.currentFilterFreq, now, 0.05);
    this.uwAmbGain.gain.setTargetAtTime(0.36 * this.currentUnderRatio, now, 0.08);
    this.surfAmbGain.gain.setTargetAtTime(0.32 * (1.0 - this.currentUnderRatio), now, 0.08);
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
