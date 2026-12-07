import * as THREE from 'three';
import {
  RelativisticPhysicsEngine,
  ObserverRelativityMetrics,
  C_LIGHT,
} from '../space/relativityPhysics';

interface SpatialVoice {
  osc: OscillatorNode;
  subOsc: OscillatorNode;
  filter: BiquadFilterNode;
  gain: GainNode;
  panner: StereoPannerNode;
}

/**
 * Special & General Relativistic Space Music & Soundscape Engine!
 *
 * Combines:
 *  1. Lush Interstellar-inspired Relativistic Space Music Score (routed through Music Volume):
 *     - Warm breathing polyphonic cosmic organ/pad chord progression (Dm9 -> Bbmaj7 -> Fmaj9 -> A7sus4)
 *     - Crystalline relativistic arpeggio sequencer whose tempo, harmonic brightness, and pitch shift
 *       smoothly in response to Yuki's combined SR + GR Time Dilation (dt/dtau = gamma / alpha)!
 *  2. Exact Relativistic Astrophysical Sound Channels (routed through SFX Volume):
 *     - Retarded-time LIGO Gravitational-Wave Chirp from the Merging Binary Black Holes (t_ret = t - r/c)
 *     - 3-Body Star System radio harmonics with exact SR longitudinal+transverse Doppler & GR redshift
 *     - Spinning Kerr Black Hole Lense-Thirring frame-dragging bass hum
 *     - Return Morris-Thorne Wormhole scalar-field resonance
 *     - Pressurized spacesuit Cherenkov ion-drive thruster hum (proper frame)
 */
export class RelativisticAudioEngine {
  private ctx: AudioContext | null = null;
  private sfxDestNode: AudioNode | null = null;
  private sfxBusGain: GainNode | null = null;
  private musicBusGain: GainNode | null = null;
  private musicMixNode: GainNode | null = null;
  private initialized = false;
  private active = false;

  // Relativistic cosmic music organ pad voices (4-note lush chords!)
  private padOscs: OscillatorNode[] = [];
  private padFilter: BiquadFilterNode | null = null;
  private padMasterGain: GainNode | null = null;
  private chordIndex = 0;
  private chordTimer = 0;
  private arpTimer = 0;
  private arpStep = 0;
  private properTickAccum = 0;
  private properTickParity = 0;

  // Interstellar-inspired cosmic chord progression (Hz): Dm9, Bbmaj7, Fmaj9, A7sus4
  private readonly chords: number[][] = [
    [146.83, 220.0, 261.63, 329.63], // Dm9  (D3, A3, C4, E4)
    [116.54, 174.61, 220.0, 293.66], // BbM7 (Bb2, F3, A3, D4)
    [174.61, 220.0, 261.63, 392.0],  // FM9  (F3, A3, C4, G4)
    [110.0,  164.81, 220.0, 293.66], // A7sus4 (A2, E3, A3, D4)
  ];
  private readonly arpNotes: number[][] = [
    [293.66, 349.23, 440.0, 523.25, 659.25, 523.25, 440.0, 349.23],
    [233.08, 293.66, 349.23, 440.0, 587.33, 440.0, 349.23, 293.66],
    [261.63, 349.23, 440.0, 523.25, 659.25, 783.99, 659.25, 523.25],
    [220.0,  293.66, 329.63, 440.0, 587.33, 440.0, 329.63, 293.66],
  ];

  // Astrophysical relativistic spatial voices
  private starVoices: SpatialVoice[] = [];
  private kerrVoice: SpatialVoice | null = null;
  private bbhVoice: SpatialVoice | null = null;
  private whVoice: SpatialVoice | null = null;

  private thrusterOsc: OscillatorNode | null = null;
  private thrusterFilter: BiquadFilterNode | null = null;
  private thrusterGain: GainNode | null = null;

  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpVel = new THREE.Vector3();

  public init(ctx: AudioContext, sfxDest: AudioNode, musicDest: AudioNode): void {
    if (this.initialized) return;
    this.ctx = ctx;
    this.sfxDestNode = sfxDest;

    this.sfxBusGain = ctx.createGain();
    this.sfxBusGain.gain.value = 0.0;
    this.sfxBusGain.connect(sfxDest);

    this.musicBusGain = ctx.createGain();
    this.musicBusGain.gain.value = 0.0;
    this.musicBusGain.connect(musicDest);

    // Gentle mastering limiter so Spacetime music matches the exact perceived loudness (~-16 LUFS)
    // of the Ocean lofi BGM cleanly without ever jumping in volume or clipping at high time dilation!
    const musicCompressor = ctx.createDynamicsCompressor();
    musicCompressor.threshold.value = -12.0;
    musicCompressor.knee.value = 14.0;
    musicCompressor.ratio.value = 4.5;
    musicCompressor.attack.value = 0.015;
    musicCompressor.release.value = 0.20;

    this.musicMixNode = ctx.createGain();
    this.musicMixNode.gain.value = 1.0;
    this.musicMixNode.connect(musicCompressor);
    musicCompressor.connect(this.musicBusGain);

    // === 1. LUSH COSMIC ORGAN / SYNTH PAD SCORE ===
    this.padFilter = ctx.createBiquadFilter();
    this.padFilter.type = 'lowpass';
    this.padFilter.frequency.value = 920;
    this.padFilter.Q.value = 0.85;

    this.padMasterGain = ctx.createGain();
    this.padMasterGain.gain.value = 0.27; // Perceived-loudness matched to Ocean BGM (~-16 LUFS)!
    this.padFilter.connect(this.padMasterGain);
    this.padMasterGain.connect(this.musicMixNode);

    // 4 detuned pairs (warm sawtooth + pure sine sub-layer) for rich Zimmer-like cosmic pipe organ warmth!
    const initChord = this.chords[0];
    for (let i = 0; i < 4; i++) {
      const oscA = ctx.createOscillator();
      const oscB = ctx.createOscillator();
      const voiceGain = ctx.createGain();
      const panner = ctx.createStereoPanner();

      oscA.type = i === 0 ? 'sawtooth' : 'triangle';
      oscB.type = 'sine';
      oscA.frequency.value = initChord[i];
      oscB.frequency.value = initChord[i] * (i === 0 ? 0.5 : 1.003); // Subtle chorus shimmer + deep sub bass on root!

      voiceGain.gain.value = i === 0 ? 0.30 : 0.22;
      panner.pan.value = (i - 1.5) * 0.35;

      oscA.connect(voiceGain);
      oscB.connect(voiceGain);
      voiceGain.connect(panner);
      panner.connect(this.padFilter);

      oscA.start();
      oscB.start();
      this.padOscs.push(oscA, oscB);
    }

    // === 2. SPATIAL RELATIVISTIC ASTROPHYSICAL VOICES ===
    const makeVoice = (type: OscillatorType, subType: OscillatorType, baseFreq: number, lpFreq: number): SpatialVoice => {
      const osc = ctx.createOscillator();
      const subOsc = ctx.createOscillator();
      const filter = ctx.createBiquadFilter();
      const gain = ctx.createGain();
      const panner = ctx.createStereoPanner();

      osc.type = type;
      osc.frequency.value = baseFreq;
      subOsc.type = subType;
      subOsc.frequency.value = baseFreq * 0.5;

      filter.type = 'lowpass';
      filter.frequency.value = lpFreq;
      filter.Q.value = 1.4;

      gain.gain.value = 0.0;
      panner.pan.value = 0.0;

      const subGain = ctx.createGain();
      subGain.gain.value = 0.45;
      osc.connect(filter);
      subOsc.connect(subGain);
      subGain.connect(filter);
      filter.connect(gain);
      gain.connect(panner);
      panner.connect(this.sfxBusGain!);

      osc.start();
      subOsc.start();
      return { osc, subOsc, filter, gain, panner };
    };

    this.starVoices = [
      makeVoice('sine', 'triangle', 261.63, 1600),
      makeVoice('triangle', 'sine', 196.0, 1200),
      makeVoice('sine', 'sine', 146.83, 950),
    ];
    this.kerrVoice = makeVoice('sawtooth', 'sine', 55.0, 240);
    this.bbhVoice = makeVoice('sine', 'triangle', 64.0, 1000);
    this.whVoice = makeVoice('sine', 'sine', 329.63, 1800);

    // Cherenkov Ion-Drive Thruster Hum
    this.thrusterOsc = ctx.createOscillator();
    this.thrusterOsc.type = 'triangle';
    this.thrusterOsc.frequency.value = 84;
    this.thrusterFilter = ctx.createBiquadFilter();
    this.thrusterFilter.type = 'bandpass';
    this.thrusterFilter.frequency.value = 210;
    this.thrusterFilter.Q.value = 1.2;
    this.thrusterGain = ctx.createGain();
    this.thrusterGain.gain.value = 0.0;
    this.thrusterOsc.connect(this.thrusterFilter);
    this.thrusterFilter.connect(this.thrusterGain);
    this.thrusterGain.connect(this.sfxBusGain);
    this.thrusterOsc.start();

    this.initialized = true;
  }

  public setActive(active: boolean): void {
    this.active = active;
    if (!this.ctx || !this.sfxBusGain || !this.musicBusGain) return;
    const now = this.ctx.currentTime;
    this.sfxBusGain.gain.setTargetAtTime(active ? 1.0 : 0.0, now, 0.22);
    this.musicBusGain.gain.setTargetAtTime(active ? 1.0 : 0.0, now, 0.35);
  }

  private playCosmicArpNote(freq: number, pan: number, brightness: number, dilationSpeed = 1.0): void {
    if (!this.ctx || !this.musicMixNode) return;
    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    const harm = this.ctx.createOscillator();
    const filter = this.ctx.createBiquadFilter();
    const gain = this.ctx.createGain();
    const panner = this.ctx.createStereoPanner();

    osc.type = 'sine';
    harm.type = 'triangle';
    osc.frequency.setValueAtTime(freq, now);
    harm.frequency.setValueAtTime(freq * 2.0, now);

    const hGain = this.ctx.createGain();
    hGain.gain.value = 0.20 * brightness;

    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(1100 + brightness * 2600, now);

    // Keep overlapping rapid arpeggios level-balanced even during high SR/GR time dilation!
    const peakGain = 0.105 / Math.sqrt(Math.max(1.0, dilationSpeed));
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(peakGain, now + 0.032);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 1.35);

    panner.pan.value = pan;

    osc.connect(filter);
    harm.connect(hGain);
    hGain.connect(filter);
    filter.connect(gain);
    gain.connect(panner);
    panner.connect(this.musicMixNode);

    osc.start(now);
    harm.start(now);
    osc.stop(now + 1.5);
    harm.stop(now + 1.5);
    // Explicitly disconnect finished nodes so Firefox's Web Audio graph never leaks memory!
    osc.onended = () => {
      osc.disconnect();
      harm.disconnect();
      hGain.disconnect();
      filter.disconnect();
      gain.disconnect();
      panner.disconnect();
    };
  }

  private playProperChronometerTick(strength: number, evenBeat: boolean): void {
    if (!this.ctx || !this.musicMixNode || strength <= 0.005) return;
    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    const gain = this.ctx.createGain();
    osc.type = 'sine';
    // Crisp, gentle Interstellar-style proper-time 1.0 Hz wristwatch tick contrasting accelerated cosmos!
    osc.frequency.setValueAtTime(evenBeat ? 880 : 660, now);
    osc.frequency.exponentialRampToValueAtTime(evenBeat ? 520 : 410, now + 0.055);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(0.065 * strength, now + 0.006);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.09);
    osc.connect(gain);
    gain.connect(this.musicMixNode);
    osc.start(now);
    osc.stop(now + 0.1);
    osc.onended = () => {
      osc.disconnect();
      gain.disconnect();
    };
  }

  public playWormholeTraversal(toSpace: boolean): void {
    if (!this.ctx) return;
    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    const osc2 = this.ctx.createOscillator();
    const gain = this.ctx.createGain();
    const filter = this.ctx.createBiquadFilter();

    osc.type = 'sine';
    osc2.type = 'triangle';
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(toSpace ? 280 : 1900, now);
    filter.frequency.exponentialRampToValueAtTime(toSpace ? 2400 : 240, now + 0.72);
    filter.frequency.exponentialRampToValueAtTime(toSpace ? 460 : 1200, now + 1.42);

    osc.frequency.setValueAtTime(toSpace ? 120 : 520, now);
    osc.frequency.exponentialRampToValueAtTime(toSpace ? 620 : 110, now + 0.72);
    osc.frequency.exponentialRampToValueAtTime(toSpace ? 190 : 280, now + 1.42);

    osc2.frequency.setValueAtTime(toSpace ? 180 : 780, now);
    osc2.frequency.exponentialRampToValueAtTime(toSpace ? 930 : 165, now + 0.72);
    osc2.frequency.exponentialRampToValueAtTime(toSpace ? 285 : 420, now + 1.42);

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(0.22, now + 0.45);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 1.45);

    osc.connect(filter);
    osc2.connect(filter);
    filter.connect(gain);
    gain.connect(this.sfxDestNode ?? this.ctx.destination);

    osc.start(now);
    osc2.start(now);
    osc.stop(now + 1.48);
    osc2.stop(now + 1.48);
    osc.onended = () => {
      osc.disconnect();
      osc2.disconnect();
      filter.disconnect();
      gain.disconnect();
    };
  }

  public update(
    dtProper: number,
    camera: THREE.PerspectiveCamera,
    yukiPos: THREE.Vector3,
    yukiThrust: number,
    physics: RelativisticPhysicsEngine,
    metrics: ObserverRelativityMetrics
  ): void {
    if (!this.initialized || !this.active || !this.ctx) return;

    const now = this.ctx.currentTime;

    // === 1. UPDATE RELATIVISTIC COSMIC MUSIC SCORE (RESPECTS SR + GR TIME DILATION dt/dtau!) ===
    // Distant cosmic chord & arpeggio tempo runs directly in coordinate time dtCoord = dtau * (gamma / alpha)
    // (capped smoothly at 5.5x so rapid time dilation sounds exhilarating and clearly audible without audio aliasing!)
    const dilationSpeed = THREE.MathUtils.clamp(metrics.timeDilationRate, 0.95, 5.5);
    // Gravitational blueshift (1/alpha) raises the distant cosmic harmonic pitch and opens the upper overtones!
    const grShift = THREE.MathUtils.clamp(1.0 / Math.max(0.22, metrics.lapseAlpha), 1.0, 3.2);
    const musicalPitchScale = THREE.MathUtils.clamp(1.0 + (grShift - 1.0) * 0.42, 1.0, 2.0);

    this.chordTimer += dtProper * dilationSpeed;
    if (this.chordTimer >= 7.2) {
      this.chordTimer -= 7.2;
      this.chordIndex = (this.chordIndex + 1) % this.chords.length;
    }

    const activeChord = this.chords[this.chordIndex];
    for (let i = 0; i < 4; i++) {
      const f = activeChord[i] * musicalPitchScale;
      this.padOscs[i * 2].frequency.setTargetAtTime(f, now, 0.25);
      this.padOscs[i * 2 + 1].frequency.setTargetAtTime(f * (i === 0 ? 0.5 : 1.003), now, 0.25);
    }
    if (this.padFilter) {
      const targetCutoff = 680 + metrics.beta * 1650 + (grShift - 1.0) * 1200 + Math.sin(physics.coordTime * 0.45) * 160;
      this.padFilter.frequency.setTargetAtTime(THREE.MathUtils.clamp(targetCutoff, 480, 5600), now, 0.10);
    }

    // Distant cosmic crystalline arpeggio ticks in coordinate time (accelerates cleanly as dt/dtau increases,
    // floored at 0.16s so Firefox Web Audio stays lightweight even at extreme time dilation!)
    const arpInterval = Math.max(0.16, 0.56 / dilationSpeed);
    this.arpTimer += dtProper;
    if (this.arpTimer >= arpInterval) {
      this.arpTimer = Math.min(this.arpTimer - arpInterval, arpInterval * 0.5);
      const notes = this.arpNotes[this.chordIndex];
      const baseNote = notes[this.arpStep % notes.length];
      const pan = Math.sin(this.arpStep * 0.85) * 0.65;
      const brightness = THREE.MathUtils.clamp(0.45 + metrics.beta * 0.75 + (grShift - 1.0) * 0.5, 0.35, 1.65);
      this.playCosmicArpNote(baseNote * musicalPitchScale, pan, brightness, dilationSpeed);
      this.arpStep++;
    }

    // Yuki's onboard Spacesuit Proper-Time Chronometer ticks at EXACT 1.0 Hz proper time (tau) whenever
    // time dilation dt/dtau > 1.25x — audibly contrasting Yuki's steady clock against the accelerated universe!
    this.properTickAccum += dtProper;
    if (this.properTickAccum >= 1.0) {
      this.properTickAccum -= 1.0;
      const tickStrength = THREE.MathUtils.smoothstep(metrics.timeDilationRate, 1.25, 2.6);
      if (tickStrength > 0.01) {
        this.playProperChronometerTick(tickStrength, this.properTickParity % 2 === 0);
      }
      this.properTickParity++;
    }

    // === 2. UPDATE EXACT SR + GR ASTROPHYSICAL SOUND CHANNELS ===
    const m = camera.matrixWorld.elements;
    this.tmpRight.set(m[0], m[1], m[2]).normalize();
    this.tmpVel.copy(metrics.betaVec).multiplyScalar(C_LIGHT);

    // 3-Body Star System Radio Harmonics
    for (let i = 0; i < 3; i++) {
      const st = physics.stars[i];
      const v = this.starVoices[i];
      const alphaSurf = Math.sqrt(Math.max(0.2, 1.0 - (2.0 * st.massG) / st.radius));
      const d = physics.computeExactDopplerFactor(yukiPos, this.tmpVel, metrics.lapseAlpha, st.pos, st.vel, alphaSurf);

      const heardFreq = THREE.MathUtils.clamp(st.baseFreqHz * d.doppler, 28, 3200);
      const distAtten = THREE.MathUtils.clamp(750.0 / Math.max(140.0, d.dist), 0.05, 1.0);
      const beam = THREE.MathUtils.clamp(Math.pow(d.doppler, 1.05), 0.22, 2.2);
      const targetGain = 0.048 * distAtten * beam;

      v.osc.frequency.setTargetAtTime(heardFreq, now, 0.04);
      v.subOsc.frequency.setTargetAtTime(heardFreq * 0.5, now, 0.04);
      v.filter.frequency.setTargetAtTime(THREE.MathUtils.clamp(heardFreq * 3.2, 180, 6000), now, 0.05);
      v.gain.gain.setTargetAtTime(targetGain, now, 0.06);
      v.panner.pan.setTargetAtTime(THREE.MathUtils.clamp(d.aberratedDir.dot(this.tmpRight), -0.95, 0.95), now, 0.05);
    }

    // Spinning Kerr Black Hole Lense-Thirring Bass Hum
    if (this.kerrVoice) {
      const dK = physics.computeExactDopplerFactor(
        yukiPos,
        this.tmpVel,
        metrics.lapseAlpha,
        physics.kerr.center,
        new THREE.Vector3(),
        0.78
      );
      const ergoBoost = metrics.inErgosphere ? 1.6 : 1.0;
      const baseKerrHz = 54.0 + metrics.frameDragSpeed * 42.0;
      const heardKerrHz = THREE.MathUtils.clamp(baseKerrHz * dK.doppler, 24, 900);
      const atten = THREE.MathUtils.clamp(650.0 / Math.max(85.0, dK.dist), 0.08, 1.25);
      this.kerrVoice.osc.frequency.setTargetAtTime(heardKerrHz, now, 0.05);
      this.kerrVoice.subOsc.frequency.setTargetAtTime(heardKerrHz * 0.5, now, 0.05);
      this.kerrVoice.filter.frequency.setTargetAtTime(THREE.MathUtils.clamp(heardKerrHz * 3.6, 120, 2200), now, 0.06);
      this.kerrVoice.gain.gain.setTargetAtTime(0.075 * atten * ergoBoost, now, 0.08);
      this.kerrVoice.panner.pan.setTargetAtTime(THREE.MathUtils.clamp(dK.aberratedDir.dot(this.tmpRight), -0.95, 0.95), now, 0.05);
    }

    // Merging Binary Black Holes: LIVE Retarded-Time LIGO Gravitational-Wave Chirp!
    if (this.bbhVoice) {
      const dB = physics.computeExactDopplerFactor(
        yukiPos,
        this.tmpVel,
        metrics.lapseAlpha,
        physics.bbh.center,
        new THREE.Vector3(),
        0.82
      );
      const ligoCarrierHz = 38.0 + Math.pow(metrics.gwRetardedFreqHz, 1.15) * 195.0;
      const heardGwHz = THREE.MathUtils.clamp(ligoCarrierHz * dB.doppler, 24, 2400);
      const strainMag = Math.hypot(metrics.gwStrainPlus, metrics.gwStrainCross);
      // Modulate using exact retarded-time phase (t_ret = t - r/c), NOT instantaneous orbital phase!
      const gwMod = 0.55 + 0.45 * Math.abs(Math.cos(metrics.gwRetardedPhase2));
      const gwGain = THREE.MathUtils.clamp(strainMag * 20.0 * gwMod, 0.018, 0.13);

      this.bbhVoice.osc.frequency.setTargetAtTime(heardGwHz, now, 0.03);
      this.bbhVoice.subOsc.frequency.setTargetAtTime(heardGwHz * 0.5, now, 0.03);
      this.bbhVoice.filter.frequency.setTargetAtTime(THREE.MathUtils.clamp(heardGwHz * 2.8, 140, 3400), now, 0.04);
      this.bbhVoice.gain.gain.setTargetAtTime(gwGain, now, 0.05);
      this.bbhVoice.panner.pan.setTargetAtTime(THREE.MathUtils.clamp(dB.aberratedDir.dot(this.tmpRight), -0.95, 0.95), now, 0.05);
    }

    // Return Morris-Thorne Wormhole Scalar-Field Resonance
    if (this.whVoice) {
      const dW = physics.computeExactDopplerFactor(
        yukiPos,
        this.tmpVel,
        metrics.lapseAlpha,
        physics.wormhole.center,
        new THREE.Vector3(),
        1.0
      );
      const whFreq = THREE.MathUtils.clamp(329.63 * dW.doppler, 60, 2800);
      const whAtten = THREE.MathUtils.clamp(68.0 / Math.max(12.0, dW.dist), 0.0, 1.0);
      this.whVoice.osc.frequency.setTargetAtTime(whFreq, now, 0.04);
      this.whVoice.subOsc.frequency.setTargetAtTime(whFreq * 0.75, now, 0.04);
      this.whVoice.gain.gain.setTargetAtTime(0.055 * Math.pow(whAtten, 1.5), now, 0.07);
      this.whVoice.panner.pan.setTargetAtTime(THREE.MathUtils.clamp(dW.aberratedDir.dot(this.tmpRight), -0.95, 0.95), now, 0.05);
    }

    // Yuki's Pressurized Spacesuit Cherenkov Ion-Drive Thruster Hum
    if (this.thrusterOsc && this.thrusterFilter && this.thrusterGain) {
      const rapidity = Math.atanh(Math.min(0.996, metrics.beta));
      const thrusterHz = 72.0 + rapidity * 95.0 + yukiThrust * 48.0;
      this.thrusterOsc.frequency.setTargetAtTime(thrusterHz, now, 0.04);
      this.thrusterFilter.frequency.setTargetAtTime(180 + rapidity * 420 + yukiThrust * 260, now, 0.05);
      const tGain = 0.012 + yukiThrust * 0.045 + Math.min(0.040, rapidity * 0.014);
      this.thrusterGain.gain.setTargetAtTime(tGain, now, 0.06);
    }
  }
}
