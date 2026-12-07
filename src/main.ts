import './style.css';
import './cursor.css';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';

import { SharedOceanUniforms } from './shaders/toonMaterial';
import { OceanSurface, getWaveHeight } from './world/oceanSurface';
import { OceanBorders } from './world/oceanBorders';
import { SparkCave } from './world/sparkCave';
import { WormholeCave } from './world/wormholeCave';
import { SkyAndLights } from './world/skyAndLights';
import { OceanParticles } from './world/particles';
import { OceanEnvironment } from './world/environment';
import { YukiController } from './entities/yukiController';
import { NpcSeal, OTTO_SEEHUND_PROFILE } from './entities/npcSeal';
import { MarineLifeManager } from './entities/marineLife';
import { AudioManager } from './audio/audioManager';
import { GameHUD, GraphicsPreset } from './ui/hud';
import { YukiChatSession, describeShortDirection } from './chat/yukiChat';
import { createOttoRelaySession } from './chat/sealEncounterChat';
import { createSparkRelaySession } from './chat/sparkChat';
import { WhisperRelaySession } from './chat/whisperRelay';
import { createGameChatUI } from './chat/chatCoordinator';
import { YukiChatUI } from './ui/chatUI';
import { RelativisticPhysicsEngine, ObserverRelativityMetrics } from './space/relativityPhysics';
import { SpaceLevelManager } from './space/spaceLevel';
import { SpaceNavigationController, SpaceTargetId } from './space/spaceNavigation';
import { WormholeTransitionOverlay } from './space/wormholeTransition';
import { applyViewPreset } from './viewPresets';

async function initGame() {
  const container = document.getElementById('game-container')!;
  const hudRoot = document.getElementById('hud-root')!;

  // 1. High-Performance WebGL2 Renderer tuned for NVIDIA GB10 GPU (with Laptop iGPU/No-GPU preset & Firefox protection!)
  const isFirefox = /firefox/i.test(navigator.userAgent);
  const renderer = new THREE.WebGLRenderer({
    antialias: !isFirefox,
    powerPreference: 'high-performance',
  });
  let currentGraphicsPreset: GraphicsPreset = 'ultra';
  let spaceBgResScale = 1.0;
  let laptopOceanDpr = 1.0;
  let laptopSpaceBgScale = 0.75;
  let contextLost = false;
  const computeSpaceQualityScale = (preset: GraphicsPreset): number => {
    if (preset === 'ultra') return isFirefox ? 0.85 : 1.0;
    if (preset === 'high') return 0.75;
    if (preset === 'balanced') return 0.65;
    return 0.62;
  };
  const computeTargetPixelRatio = (spaceMode: boolean): number => {
    const dpr = window.devicePixelRatio || 1;
    if (currentGraphicsPreset === 'laptop') {
      return Math.min(dpr, spaceMode ? 1.0 : laptopOceanDpr);
    }
    const presetCap =
      currentGraphicsPreset === 'ultra' ? 2.0 : currentGraphicsPreset === 'high' ? 1.35 : 1.0;
    const browserCap = isFirefox ? (spaceMode ? 1.0 : 1.25) : spaceMode ? 1.25 : 2.0;
    return Math.min(dpr, presetCap, browserCap);
  };
  renderer.setPixelRatio(computeTargetPixelRatio(false));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.94;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  container.appendChild(renderer.domElement);

  renderer.domElement.addEventListener('webglcontextlost', (ev) => {
    ev.preventDefault();
    contextLost = true;
    console.warn('[Yuki the Seal] WebGL context lost — waiting for graceful restoration...');
  });
  renderer.domElement.addEventListener('webglcontextrestored', () => {
    contextLost = false;
    console.log('[Yuki the Seal] WebGL context restored!');
  });

  const gl = renderer.getContext();
  let gpuName = 'WebGL2 Hardware Accelerated';
  const dbgExt = gl.getExtension('WEBGL_debug_renderer_info');
  if (dbgExt) {
    gpuName = gl.getParameter(dbgExt.UNMASKED_RENDERER_WEBGL) || gpuName;
  }
  console.log('[Yuki the Seal] Active WebGL GPU:', gpuName);

  // 2. Scene & Camera
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(56, window.innerWidth / window.innerHeight, 0.2, 650);

  // 3. Relativistic Physics Engine, Space Level Ray-Tracer, Lock-On/Autopilot & Morris-Thorne Traversal Overlay
  const physics = new RelativisticPhysicsEngine();
  const spaceLevel = new SpaceLevelManager();
  const spaceNav = new SpaceNavigationController();
  scene.add(spaceLevel.foregroundGroup);
  const wormholeTransition = new WormholeTransitionOverlay();

  // Post-Processing Pipeline (Subtle HDR bloom for lanterns, bioluminescent corals, Kerr accretion disk & Starbow!)
  const composer = new EffectComposer(renderer);
  const spaceBgPass = new RenderPass(spaceLevel.bgScene, spaceLevel.bgCamera);
  spaceBgPass.enabled = false;
  const renderPass = new RenderPass(scene, camera);
  const bloomPass = new UnrealBloomPass(
    new THREE.Vector2(window.innerWidth, window.innerHeight),
    0.22,
    0.48,
    1.12
  );
  const outputPass = new OutputPass();
  composer.addPass(spaceBgPass);
  composer.addPass(renderPass);
  composer.addPass(bloomPass);
  composer.addPass(outputPass);
  let usePostProcessing = true;

  // 4. World (Create environment BEFORE oceanSurface so heightmap texture is immediately ready!),
  //    Natural Swirling Current Borders, Secret Spark Cave, Relativity Wormhole Cave, Particles, Audio, Yuki & Marine Life
  const audio = new AudioManager();
  const skyAndLights = new SkyAndLights(scene);

  const environment = new OceanEnvironment();
  scene.add(environment.group);

  const oceanSurface = new OceanSurface();
  scene.add(oceanSurface.mesh);

  const oceanBorders = new OceanBorders();
  scene.add(oceanBorders.group);

  const sparkCave = new SparkCave();
  scene.add(sparkCave.group);

  let hud!: GameHUD;

  const wormholeCave = new WormholeCave({
    onSealDiscovered: () => {
      audio.playLatticeSealBounce();
      sparkCave.setSignalBeaconActive(true);
      hud.showSealEchoToast(
        '🔒 Sealed by ML-KEM-1024 Lattice Cryptography! A decryption signal from DGX Spark appeared on your compass — swim over and ask Spark for the keys!'
      );
      yuki.recordEvent(
        'You just discovered a glowing hexagonal ML-KEM-1024 cryptographic barrier sealing a mysterious basalt sea-cave! Your compass now shows a signal from DGX Spark across the lagoon — swim over and ask Spark for the decryption keys.'
      );
    },
    onBlockedBySeal: () => {
      audio.playLatticeSealBounce();
      sparkCave.setSignalBeaconActive(true);
      hud.showSealEchoToast(
        '🔒 Sealed by ML-KEM-1024 Lattice Cryptography! Follow the DGX Spark signal across the lagoon (↓5m) and ask Spark for the decryption keys.'
      );
    },
    onSealUnlocked: () => {
      audio.playLatticeSealUnlock();
      sparkCave.setSignalBeaconActive(false);
      hud.showSealEchoToast(
        '🔓 ML-KEM-1024 Lattice Key Verified! Wormhole Cave seal dissolved — swim inside to enter Relativistic Space!'
      );
      yuki.recordEvent('Your lattice cryptography keys from DGX Spark just dissolved the cryptographic seal on the Relativity Wormhole Cave!');
    },
  });
  scene.add(wormholeCave.group);

  const particles = new OceanParticles();
  scene.add(particles.group);

  let gameStarted = false;
  let modalPaused = false;
  let chatActive = false;
  let inSpaceLevel = false;
  let portalCooldown = 0;
  let wormholeHintShown = false;
  let lastSpaceMetrics: ObserverRelativityMetrics | null = null;
  let elapsed = 0;
  let spaceEntryProperTime = 0;
  let spaceEntryCoordTime = 0;

  let marineLife!: MarineLifeManager;
  let yuki!: YukiController;
  let otto!: NpcSeal;
  let chatUI!: YukiChatUI;

  const chatSession = new YukiChatSession();
  const encounterSession = createOttoRelaySession();
  const sparkSession = createSparkRelaySession(() => ({
    sealDiscovered: wormholeCave.sealDiscovered,
    hasLatticeKey: wormholeCave.hasLatticeKey,
  }));
  const relaySessions: WhisperRelaySession[] = [encounterSession, sparkSession];

  hud = new GameHUD(hudRoot, {
    onStartGame: async () => {
      gameStarted = true;
      yuki.setControlActive(true);
      await audio.start();
      setTimeout(() => yuki.triggerBark(), 320);
    },
    onOpenChat: () => {
      if (!gameStarted || modalPaused) return;
      if (chatUI.isChatOpen()) chatUI.close();
      else chatUI.open();
    },
    onInteractSeal: () => {
      if (!gameStarted || modalPaused || chatUI.isChatOpen() || inSpaceLevel) return;
      if (sparkCave.isInteractableFrom(yuki.position)) {
        chatUI.openRelay(sparkSession);
      } else if (otto.isInteractableFrom(yuki.position)) {
        chatUI.openRelay(encounterSession);
      }
    },
    onReplayBbhMerger: () => {
      if (!inSpaceLevel) return;
      physics.resetBinaryInspiral();
      hud.showSealEchoToast('🕳️ Binary Black Hole Inspiral Reset — Listen for the LIGO Gravitational-Wave Chirp!');
    },
    onSelectSpaceTarget: (id: SpaceTargetId) => {
      if (!inSpaceLevel || modalPaused || chatActive) return;
      const t = spaceNav.getTargetById(id, physics);
      if (!t) return;
      if (spaceNav.lockedTargetId === id) {
        spaceNav.unlock();
        hud.showSealEchoToast('🔓 Target Lock Released');
      } else {
        spaceNav.lockTarget(id);
        hud.showSealEchoToast(`🎯 Locked onto ${t.label} — Press [P] for Autopilot or [L] to Unlock`);
      }
    },
    onToggleSpaceAutopilot: () => {
      if (!inSpaceLevel || modalPaused || chatActive) return;
      const m = lastSpaceMetrics ?? physics.computeObserverMetrics(yuki.position, yuki.velocity);
      const res = spaceNav.toggleAutopilot(camera, physics, m);
      if (res.engaged && res.targetLabel) {
        hud.showSealEchoToast(`🚀 Autopilot Engaged → ${res.targetLabel} (Align · Accelerate · Retro-Brake)`);
      } else {
        hud.showSealEchoToast('⏹ Autopilot Disengaged — Manual Control Restored');
      }
    },
    onUnlockSpaceTarget: () => {
      if (!inSpaceLevel) return;
      if (spaceNav.lockedTargetId) {
        spaceNav.unlock();
        hud.showSealEchoToast('🔓 Target Lock Released');
      }
    },
    onToggleMute: () => {
      const next = !audio.isMuted();
      audio.setMuted(next);
      return next;
    },
    onVolumeChange: (v) => {
      audio.setVolume(v);
      try {
        window.localStorage.setItem('yuki_audio_volume', String(v));
      } catch {
        // Ignore storage restrictions
      }
    },
    onSensitivity: (v) => {
      yuki.sensitivity = v;
    },
    onInvertY: (v) => {
      yuki.invertY = v;
    },
    onGraphicsPreset: (preset: GraphicsPreset) => {
      applyGraphicsPreset(preset, true);
    },
    onModalToggle: (open) => {
      modalPaused = open;
      if (open && chatUI?.isChatOpen()) {
        chatUI.close();
      }
      if (gameStarted && !chatActive) {
        yuki.setControlActive(!open);
      }
    },
  });
  hud.setGpuName(gpuName);
  try {
    const savedVol = parseFloat(window.localStorage.getItem('yuki_audio_volume') ?? '');
    if (Number.isFinite(savedVol) && savedVol >= 0 && savedVol <= 1) {
      audio.setVolume(savedVol);
      hud.setVolumeValue(savedVol);
    }
  } catch {
    // Ignore storage restrictions
  }

  const detectInitialGraphicsPreset = (gpu: string): GraphicsPreset => {
    try {
      const saved = window.localStorage.getItem('yuki_graphics_preset');
      if (saved === 'ultra' || saved === 'high' || saved === 'balanced' || saved === 'laptop') {
        return saved;
      }
    } catch {
      // Ignore storage restrictions
    }
    if (/swiftshader|llvmpipe|softpipe|microsoft basic|warp|intel|uhd|iris|hd graphics|mali|adreno/i.test(gpu)) {
      return 'laptop';
    }
    return 'ultra';
  };

  const applyGraphicsPreset = (preset: GraphicsPreset, persist: boolean) => {
    currentGraphicsPreset = preset;
    const isLaptop = preset === 'laptop';
    if (preset === 'ultra') {
      usePostProcessing = true;
      bloomPass.enabled = true;
      renderer.shadowMap.enabled = true;
      spaceBgResScale = 1.0;
    } else if (preset === 'high') {
      usePostProcessing = true;
      bloomPass.enabled = true;
      renderer.shadowMap.enabled = true;
      spaceBgResScale = 1.0;
    } else if (preset === 'balanced') {
      usePostProcessing = false;
      bloomPass.enabled = false;
      renderer.shadowMap.enabled = false;
      spaceBgResScale = 0.88;
    } else {
      // Laptop (iGPU — e.g. Intel Iris Xe / AMD Radeon iGPU):
      // Crisp 1.0 DPR + full Ocean water visuals on a 140x140 mesh, no shadows/bloom,
      // 75% Space ray-tracer behind native-res Spacesuit Yuki & HUD, with gentle adaptive DRS!
      usePostProcessing = false;
      bloomPass.enabled = false;
      renderer.shadowMap.enabled = false;
      laptopOceanDpr = 1.0;
      laptopSpaceBgScale = 0.75;
      spaceBgResScale = laptopSpaceBgScale;
    }

    const isSoftwareGpu = /swiftshader|llvmpipe|softpipe|microsoft basic|warp/i.test(gpuName);
    oceanSurface.setLowPowerMode(isLaptop, isLaptop && isSoftwareGpu);
    particles.setLowPowerMode(isLaptop);
    spaceLevel.setQualityScale(computeSpaceQualityScale(preset));
    renderer.setPixelRatio(computeTargetPixelRatio(inSpaceLevel));
    if (usePostProcessing) {
      composer.setSize(window.innerWidth, window.innerHeight);
      bloomPass.setSize(window.innerWidth, window.innerHeight);
    }
    hud.setActiveGraphicsPreset(preset);

    if (persist) {
      try {
        window.localStorage.setItem('yuki_graphics_preset', preset);
      } catch {
        // Ignore storage restrictions
      }
    }
  };

  applyGraphicsPreset(detectInitialGraphicsPreset(gpuName), false);

  chatUI = createGameChatUI({
    hudRoot,
    camera,
    audio,
    hud,
    sparkCave,
    wormholeCave,
    physics,
    chatSession,
    encounterSession,
    sparkSession,
    relaySessions,
    getYuki: () => yuki,
    getOtto: () => otto,
    getMarineLife: () => marineLife,
    getGameStarted: () => gameStarted,
    getModalPaused: () => modalPaused,
    getInSpaceLevel: () => inSpaceLevel,
    getLastSpaceMetrics: () => lastSpaceMetrics,
    setChatActive: (active) => {
      chatActive = active;
    },
  });

  // Pre-check local vLLM health once on startup
  void chatSession.checkHealth().then((res) => {
    if (res.ok && res.model) {
      for (const s of relaySessions) {
        s.modelName = res.model;
      }
    }
    chatUI.setServerStatus(res.ok, res.ok ? 'Local DGX Spark' : 'Offline on :8042');
  });

  renderer.domElement.addEventListener('dblclick', () => {
    if (!gameStarted || modalPaused || chatActive) return;
    if (!document.pointerLockElement) {
      renderer.domElement.requestPointerLock?.();
    } else {
      document.exitPointerLock?.();
    }
  });

  yuki = new YukiController({
    onBark: (pos) => {
      if (inSpaceLevel) {
        audio.playHelmetSealBark();
        spaceLevel.triggerRadioSonarPing(pos, physics.coordTime);
        return;
      }
      audio.playSealBark();
      particles.spawnSonarRing(pos.clone().addScaledVector(yuki.forward, 0.9), yuki.forward, '#7cf8ff');
      marineLife.onYukiBark(pos, particles);
      if (!chatActive && otto && !otto.inConversation) {
        otto.onYukiBark(pos, particles);
        const dist = otto.distanceTo(pos);
        if (dist > otto.profile.interactRadius) {
          const dirStr = describeShortDirection(pos, yuki.forward, otto.position);
          hud.showSealEchoToast(`⚓ ${otto.profile.name} answered your bark — ${dirStr}`);
        }
      }
    },
    onSplashBreach: () => audio.playSplashBreach(1.0),
    onSplashDive: () => audio.playSplashDive(1.0),
    onDashStart: () => audio.playDash(),
  });
  scene.add(yuki.group);

  otto = new NpcSeal(OTTO_SEEHUND_PROFILE);
  scene.add(otto.group);

  marineLife = new MarineLifeManager({
    onDolphinChirp: () => {
      if (gameStarted && !chatActive && !inSpaceLevel) audio.playDolphinChirp();
    },
    onDolphinSplash: () => {
      if (gameStarted && !inSpaceLevel) audio.playSplashBreach(0.55);
    },
  });
  scene.add(marineLife.group);

  // 5. Load all high-quality sculpted GLB models + preload audio in parallel!
  const loader = new GLTFLoader();
  await Promise.all([
    yuki.load(loader),
    otto.load(loader),
    sparkCave.load(loader),
    wormholeCave.load(loader),
    environment.loadProps(loader),
    marineLife.loadAll(loader),
    audio.preload(),
  ]);

  hud.setReady();

  // Pre-compile & warm up the heavy Space ray-tracer + Wormhole + Spacesuit shaders asynchronously
  // on a background thread right after Ocean loads so crossing the Wormhole renders Space on frame 1!
  const oceanOnlyObjects: THREE.Object3D[] = [
    skyAndLights.group,
    skyAndLights.sunLight,
    skyAndLights.hemiLight,
    environment.group,
    oceanSurface.mesh,
    oceanBorders.group,
    sparkCave.group,
    wormholeCave.group,
    particles.group,
    otto.group,
    marineLife.group,
  ];
  window.setTimeout(() => {
    if (contextLost || inSpaceLevel) return;
    void wormholeTransition
      .warmUp(renderer)
      .then(() => {
        if (contextLost || inSpaceLevel) return;
        return spaceLevel.warmUp(renderer, scene, camera, yuki.getSpaceModelRoot(), oceanOnlyObjects);
      })
      .catch(() => {
        // Non-fatal fallback: WebGL will still compile on demand
      });
  }, 350);

  // Optional Space Level camera aim helper (used by presets & instant snap)
  const aimCameraAt = (target: THREE.Vector3) => {
    const d = target.clone().sub(yuki.position);
    const horiz = Math.max(Math.hypot(d.x, d.z), 0.001);
    yuki.camYaw = Math.atan2(-d.x, -d.z);
    yuki.camPitch = THREE.MathUtils.clamp(-Math.atan2(d.y, horiz) + 0.06, -0.75, 0.85);
  };

  const toggleQuickLock = (id: SpaceTargetId) => {
    if (spaceNav.lockedTargetId === id) {
      spaceNav.unlock();
      hud.showSealEchoToast('🔓 Target Lock Released');
      return;
    }
    const target = spaceNav.getTargetById(id, physics);
    if (!target) return;
    spaceNav.lockTarget(id);
    hud.showSealEchoToast(`🎯 Locked onto ${target.label} — Press [P] for Autopilot`);
  };

  window.addEventListener('keydown', (e) => {
    if (!gameStarted || modalPaused || chatActive) return;
    const tag = (document.activeElement?.tagName || '').toLowerCase();
    if (tag === 'input' || tag === 'textarea') return;
    if (inSpaceLevel) {
      if (e.code === 'Digit1') {
        toggleQuickLock('kerr');
      } else if (e.code === 'Digit2') {
        toggleQuickLock('stars');
      } else if (e.code === 'Digit3') {
        toggleQuickLock('bbh');
      } else if (e.code === 'Digit4') {
        toggleQuickLock('wormhole');
      } else if (e.code === 'KeyL') {
        e.preventDefault();
        const m = lastSpaceMetrics ?? physics.computeObserverMetrics(yuki.position, yuki.velocity);
        const near = spaceNav.findNearestTargetToReticle(camera, physics, m, 0.30);
        if (near && near.id !== spaceNav.lockedTargetId) {
          spaceNav.lockTarget(near.id);
          hud.showSealEchoToast(`🎯 Locked onto ${near.label} — Press [P] for Autopilot`);
        } else if (spaceNav.lockedTargetId) {
          spaceNav.unlock();
          hud.showSealEchoToast('🔓 Target Lock Released');
        } else {
          const fallback = spaceNav.findNearestTargetToReticle(camera, physics, m, 0.70);
          if (fallback) {
            spaceNav.lockTarget(fallback.id);
            hud.showSealEchoToast(`🎯 Locked onto ${fallback.label} — Press [P] for Autopilot`);
          } else {
            hud.showSealEchoToast('👀 Look near a star, black hole, or tile and press [L] — or press [Tab] to cycle targets!');
          }
        }
      } else if (e.code === 'Tab') {
        e.preventDefault();
        const nextId = spaceNav.cycleTarget();
        const nextT = spaceNav.getTargetById(nextId, physics);
        if (nextT) {
          hud.showSealEchoToast(`🎯 Locked onto ${nextT.label} — Press [P] for Autopilot`);
        }
      } else if (e.code === 'KeyP') {
        e.preventDefault();
        const m = lastSpaceMetrics ?? physics.computeObserverMetrics(yuki.position, yuki.velocity);
        const res = spaceNav.toggleAutopilot(camera, physics, m);
        if (res.engaged && res.targetLabel) {
          hud.showSealEchoToast(`🚀 Autopilot Engaged → ${res.targetLabel} (Align · Accelerate · Retro-Brake)`);
        } else {
          hud.showSealEchoToast('⏹ Autopilot Disengaged — Manual Control Restored');
        }
      } else if (e.code === 'KeyU' || e.code === 'Backspace') {
        if (spaceNav.lockedTargetId) {
          e.preventDefault();
          spaceNav.unlock();
          hud.showSealEchoToast('🔓 Target Lock Released');
        }
      }
    }
  });

  // Clean instant scene swap executed right at the Morris-Thorne wormhole throat midpoint (l = 0)!
  const applyLevelSwitch = (toSpace: boolean) => {
    inSpaceLevel = toSpace;
    portalCooldown = 3.5;

    // Toggle Ocean World objects vs Space World objects cleanly!
    const showOcean = !toSpace;
    skyAndLights.group.visible = showOcean;
    skyAndLights.sunLight.visible = showOcean;
    skyAndLights.hemiLight.visible = showOcean;
    environment.group.visible = showOcean;
    oceanSurface.mesh.visible = showOcean;
    oceanBorders.group.visible = showOcean;
    sparkCave.group.visible = showOcean;
    wormholeCave.group.visible = showOcean;
    particles.group.visible = showOcean;
    otto.group.visible = showOcean;
    marineLife.group.visible = showOcean;

    spaceLevel.setActive(toSpace);
    spaceLevel.setQualityScale(computeSpaceQualityScale(currentGraphicsPreset));
    renderer.setPixelRatio(computeTargetPixelRatio(toSpace));
    if (usePostProcessing) {
      composer.setSize(window.innerWidth, window.innerHeight);
      bloomPass.setSize(window.innerWidth, window.innerHeight);
    }
    spaceBgPass.enabled = toSpace;
    renderPass.clear = !toSpace;
    renderPass.clearDepth = toSpace;
    bloomPass.strength = toSpace ? 0.34 : 0.22;
    bloomPass.threshold = toSpace ? 0.90 : 1.12;
    renderer.toneMappingExposure = toSpace ? 1.04 : 0.94;
    camera.far = toSpace ? 25000 : 650;
    camera.updateProjectionMatrix();

    if (toSpace) {
      spaceNav.reset();
      // Snapshot clocks on crossing into Space so returning through the wormhole manifests the Twin Paradox!
      spaceEntryProperTime = physics.properTime;
      spaceEntryCoordTime = physics.coordTime;
      // Emerging from the Space-side Morris-Thorne Wormhole facing -Z straight at the Spinning Kerr Black Hole,
      // 3-Body Star System on the left, Merging Binary Black Holes on the right, Return Wormhole right behind!
      yuki.setSpaceMode(true, new THREE.Vector3(0, 0, 24), Math.PI);
      // Immediately align camera & space ray-tracer uniforms at the wormhole midpoint so frame 1 is spotless!
      yuki.snapCamera(camera);
      const entryMetrics = physics.computeObserverMetrics(yuki.position, yuki.velocity);
      lastSpaceMetrics = entryMetrics;
      spaceLevel.update(0, camera, yuki.group, yuki.position, 0.1, physics, entryMetrics);
      yuki.setSpaceGwStrainMatrix(spaceLevel.currentGwStrainMat);
      yuki.recordEvent('You just crossed through the Morris-Thorne traversable wormhole into curved relativistic deep space wearing your pressurized seal spacesuit!');
      hud.showSealEchoToast('🌌 Entered Relativistic Spacetime via Morris–Thorne Wormhole — Press [L] to Lock On, [P] for Autopilot!');
    } else {
      spaceNav.reset();
      const dProper = Math.max(0, physics.properTime - spaceEntryProperTime);
      const dCoord = Math.max(0, physics.coordTime - spaceEntryCoordTime);
      const twinExtra = Math.max(0, dCoord - dProper);
      // Advance Ocean Sanctuary world clock by the extra dilated coordinate time (Twin Paradox!)
      elapsed += twinExtra;
      const exitPose = wormholeCave.getExitSpawnPose();
      yuki.setSpaceMode(false, exitPose.pos, exitPose.yaw);
      yuki.snapCamera(camera);
      if (twinExtra >= 1.5) {
        const msg = `Twin Paradox: ${dProper.toFixed(1)}s passed for Yuki, ${dCoord.toFixed(1)}s passed outside (+${twinExtra.toFixed(1)}s)!`;
        yuki.recordEvent(`You returned through the Morris-Thorne wormhole to the Ocean Sanctuary! ${msg}`);
        hud.showSealEchoToast(`🌊 Returned to Ocean! ${msg}`);
      } else {
        yuki.recordEvent('You returned safely through the Morris-Thorne wormhole back into the glowing Ocean Sanctuary cave!');
        hud.showSealEchoToast('🌊 Returned through Morris–Thorne Wormhole to the Ocean Sanctuary!');
      }
    }

    audio.setSpaceMode(toSpace);
    hud.setSpaceMode(toSpace);
    chatSession.markContextDirty();
  };

  const triggerWormholeTraversal = (toSpace: boolean) => {
    if (wormholeTransition.isActive()) return;
    if (chatUI.isChatOpen()) chatUI.close();
    yuki.setControlActive(false);
    audio.playWormholeTraversal(toSpace);
    wormholeTransition.start(
      toSpace ? 'to-space' : 'to-ocean',
      () => applyLevelSwitch(toSpace),
      () => {
        if (gameStarted && !modalPaused && !chatActive) {
          yuki.setControlActive(true);
        }
      }
    );
  };

  window.addEventListener('resize', () => {
    const w = window.innerWidth;
    const h = window.innerHeight;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(computeTargetPixelRatio(inSpaceLevel));
    renderer.setSize(w, h);
    composer.setSize(w, h);
    bloomPass.setSize(w, h);
    spaceLevel.resize(w, h);
    wormholeTransition.resize(w, h);
  });

  (window as unknown as Record<string, unknown>).__yukiGame = {
    scene,
    camera,
    yuki,
    otto,
    sparkCave,
    wormholeCave,
    physics,
    spaceLevel,
    spaceNav,
    marineLife,
    environment,
    oceanBorders,
    chatSession,
    encounterSession,
    sparkSession,
    chatUI,
    gpuName,
    getInSpace: () => inSpaceLevel,
    enterSpaceLevel: () => applyLevelSwitch(true),
    enterOceanLevel: () => applyLevelSwitch(false),
    traverseToSpace: () => triggerWormholeTraversal(true),
    traverseToOcean: () => triggerWormholeTraversal(false),
  };

  // Ensure Web Audio unlocks cleanly on ANY first click/keypress (even when jumping straight via ?view=...)!
  const unlockAudioOnce = () => {
    void audio.start();
  };
  window.addEventListener('pointerdown', unlockAudioOnce, { once: true });
  window.addEventListener('keydown', unlockAudioOnce, { once: true });

  // Optional direct view preset via URL query param (?view=wormhole | locked-cave | space | kerr | bbh | stars | relspeed)
  applyViewPreset(new URLSearchParams(window.location.search).get('view'), {
    yuki,
    wormholeCave,
    physics,
    applyLevelSwitch,
    aimCameraAt,
    onStartFromPreset: () => {
      gameStarted = true;
    },
  });

  // Depth-responsive underwater fog palette (sunlit turquoise shallows -> deep abyssal twilight indigo!)
  const fogShallow = new THREE.Color('#127e99');
  const fogMid = new THREE.Color('#095276');
  const fogAbyss = new THREE.Color('#041c42');
  const deepShallow = new THREE.Color('#063458');
  const deepAbyss = new THREE.Color('#020d26');

  const clock = new THREE.Clock();
  let fpsAccumTime = 0;
  let fpsFrames = 0;
  let smoothedFps = 60;

  function animate() {
    requestAnimationFrame(animate);
    if (contextLost) return;
    const rawDt = clock.getDelta();
    const dt = Math.min(rawDt, 0.05);

    // Lightweight rolling FPS meter & gentle Dynamic Resolution Scaling (DRS) in Laptop preset!
    fpsAccumTime += Math.min(rawDt, 0.25);
    fpsFrames += 1;
    if (fpsAccumTime >= 0.55) {
      const instFps = fpsFrames / Math.max(fpsAccumTime, 1e-4);
      smoothedFps = smoothedFps * 0.45 + instFps * 0.55;
      fpsAccumTime = 0;
      fpsFrames = 0;

      if (currentGraphicsPreset === 'laptop' && gameStarted && !modalPaused && !wormholeTransition.isActive()) {
        if (inSpaceLevel) {
          if (smoothedFps < 42 && laptopSpaceBgScale > 0.62) {
            laptopSpaceBgScale = Math.max(0.62, +(laptopSpaceBgScale - 0.04).toFixed(2));
          } else if (smoothedFps > 55 && laptopSpaceBgScale < 0.86) {
            laptopSpaceBgScale = Math.min(0.86, +(laptopSpaceBgScale + 0.03).toFixed(2));
          }
        } else {
          const prevDpr = laptopOceanDpr;
          if (smoothedFps < 42 && laptopOceanDpr > 0.80) {
            laptopOceanDpr = Math.max(0.80, +(laptopOceanDpr - 0.05).toFixed(2));
          } else if (smoothedFps > 55 && laptopOceanDpr < 1.0) {
            laptopOceanDpr = Math.min(1.0, +(laptopOceanDpr + 0.04).toFixed(2));
          }
          if (laptopOceanDpr !== prevDpr) {
            renderer.setPixelRatio(computeTargetPixelRatio(false));
          }
        }
      }

      const scaleInfo = inSpaceLevel
        ? `BG ${Math.round((currentGraphicsPreset === 'laptop' ? laptopSpaceBgScale : spaceBgResScale) * 100)}% · DPR ${renderer.getPixelRatio().toFixed(2)}`
        : `DPR ${renderer.getPixelRatio().toFixed(2)}`;
      hud.setPerfReadout(smoothedFps, scaleInfo);
    }

    if (!modalPaused) {
      elapsed += dt;
      portalCooldown = Math.max(0, portalCooldown - dt);
    }

    wormholeTransition.update(dt, elapsed);

    if (inSpaceLevel) {
      if (!modalPaused && !wormholeTransition.isActive()) {
        const flight = yuki.updateSpace(dt, camera, physics, spaceNav);
        const { metrics } = flight;
        lastSpaceMetrics = metrics;
        spaceLevel.update(dt, camera, yuki.group, yuki.position, yuki.spaceThrustLevel, physics, metrics);
        yuki.setSpaceGwStrainMatrix(spaceLevel.currentGwStrainMat);
        audio.updateSpaceAudio(dt, camera, yuki.position, yuki.spaceThrustLevel, physics, metrics);

        if (flight.autopilotDisengagedByInput) {
          hud.showSealEchoToast('⏹ Manual Override — Autopilot Disengaged');
        } else if (flight.autopilotArrivedLabel) {
          hud.showSealEchoToast(`✨ Arrived at ${flight.autopilotArrivedLabel} — Autopilot Disengaged!`);
        }

        if (gameStarted) {
          const beacons = spaceLevel.computeAberratedBeacons(camera, physics, metrics, spaceNav);
          const navHud = spaceNav.computeHudState(camera, yuki.position, yuki.velocity, physics, metrics);
          hud.updateSpaceTelemetry(metrics, physics.bbh.phase, yuki.geodesicFreeFall, beacons, navHud);
          hud.setNearbySealPrompt(null);
        }

        // Check event horizon crossing (safe relativistic Hawking-horizon rescue back to wormhole entry!)
        if (metrics.crossedHorizon) {
          spaceNav.reset();
          yuki.setSpaceMode(true, new THREE.Vector3(0, 0, 24), Math.PI);
          hud.showSealEchoToast('🕳️ Crossed Event Horizon — Spacetime Rescue back to Morris–Thorne Wormhole Entry!');
        } else if (
          gameStarted &&
          !chatActive &&
          portalCooldown <= 0 &&
          yuki.position.distanceTo(physics.wormhole.center) <= physics.wormhole.throatRadius + 0.85
        ) {
          triggerWormholeTraversal(false);
        }
      } else {
        // Keep ray-tracer aligned during pause or wormhole transition
        const m = lastSpaceMetrics ?? physics.computeObserverMetrics(yuki.position, yuki.velocity);
        spaceLevel.update(0, camera, yuki.group, yuki.position, 0.1, physics, m);
        yuki.setSpaceGwStrainMatrix(spaceLevel.currentGwStrainMat);
      }

      if (usePostProcessing) {
        composer.render();
      } else {
        const bgScale = currentGraphicsPreset === 'laptop' ? laptopSpaceBgScale : spaceBgResScale;
        renderer.autoClear = true;
        spaceLevel.renderBackground(renderer, bgScale);
        renderer.autoClear = false;
        renderer.clearDepth();
        renderer.render(scene, camera);
        renderer.autoClear = true;
      }
      wormholeTransition.render(renderer);
      return;
    }

    // === OCEAN SANCTUARY LEVEL ===
    SharedOceanUniforms.uTime.value = elapsed;

    if (!modalPaused) {
      // Keep the distant relativistic cosmos gently alive so looking INTO the wormhole shows LIVE orbiting stars & BHs,
      // without decaying the BBH inspiral separation before Yuki even enters Space!
      physics.stepCosmos(dt * 0.75, false);

      const worldDt = chatActive ? dt * 0.28 : dt;
      yuki.update(dt, elapsed, camera, particles, environment.geysers, environment.obstacles, oceanBorders, sparkCave, wormholeCave);
      otto.update(otto.inConversation ? dt : worldDt, elapsed, yuki.position, particles, environment.obstacles, sparkCave, wormholeCave);
      sparkCave.update(elapsed);
      wormholeCave.update(dt, elapsed, physics, yuki.position);
      marineLife.update(worldDt, elapsed, yuki.position, yuki.velocity, yuki.isDashing, particles, environment.obstacles);
      environment.update(worldDt, elapsed, particles);
      oceanBorders.update(dt, elapsed);
      oceanSurface.update(yuki.position);
      particles.update(dt, yuki.position, camera.position);

      if (gameStarted && !chatActive && !wormholeTransition.isActive()) {
        if (!wormholeHintShown && wormholeCave.isInsideCave(yuki.position)) {
          wormholeHintShown = true;
          hud.showSealEchoToast('🌌 Morris–Thorne Traversable Wormhole ahead — swim into the throat to enter Relativistic Space!');
        }
        if (portalCooldown <= 0 && wormholeCave.isTouchingThroat(yuki.position)) {
          triggerWormholeTraversal(true);
        }
      }
    }

    // Smooth underwater/surface regime synced to the LIVE Gerstner wave height at the camera!
    const camWaveY = getWaveHeight(camera.position.x, camera.position.z, elapsed);
    const camBelowWave = camWaveY - camera.position.y;
    const camUnder = THREE.MathUtils.smoothstep(camBelowWave, 0.02, 0.28);
    SharedOceanUniforms.uCameraUnderWater.value = camUnder;

    const camDepth = Math.max(0, camBelowWave);
    const midT = THREE.MathUtils.clamp((camDepth - 5.0) / 11.0, 0, 1);
    const abyssT = THREE.MathUtils.clamp((camDepth - 15.0) / 18.0, 0, 1);
    SharedOceanUniforms.uUnderwaterFogColor.value
      .copy(fogShallow)
      .lerp(fogMid, midT)
      .lerp(fogAbyss, abyssT);
    SharedOceanUniforms.uDeepFogColor.value.copy(deepShallow).lerp(deepAbyss, abyssT);

    skyAndLights.update(camera.position, yuki.position, modalPaused ? 0 : dt, camUnder, camDepth);
    audio.updateEnvironment(camera.position.y - camWaveY, dt);

    if (gameStarted) {
      hud.updateTelemetry(-yuki.position.y, yuki.currentSpeed, yuki.stamina, yuki.isAirborne, yuki.staminaExhausted);
      if (wormholeCave.sealUnlocked) {
        const dirThroat = describeShortDirection(yuki.position, yuki.forward, wormholeCave.wormholeWorldPos);
        const distThroat = Math.round(yuki.position.distanceTo(wormholeCave.wormholeWorldPos));
        hud.updateLatticeCompass(true, `Wormhole Open · ${distThroat}m (${dirThroat})`, '🌌', 'key');
      } else if (wormholeCave.hasLatticeKey) {
        const dirHint = describeShortDirection(yuki.position, yuki.forward, wormholeCave.tunnelMouthWorldPos);
        const distCave = Math.round(yuki.position.distanceTo(wormholeCave.tunnelMouthWorldPos));
        hud.updateLatticeCompass(
          true,
          `ML-KEM Keys · Wormhole Cave ${distCave}m (${dirHint}, ↓7.5m)`,
          '🔑',
          'key'
        );
      } else if (wormholeCave.sealDiscovered) {
        const targetPos = sparkCave.isInsideCave(yuki.position)
          ? sparkCave.sparkWorldPos
          : sparkCave.tunnelMouthWorldPos;
        const dirSpark = describeShortDirection(yuki.position, yuki.forward, targetPos);
        const distSpark = Math.round(yuki.position.distanceTo(targetPos));
        const depthTag = sparkCave.isInsideCave(yuki.position) ? 'surface ↑' : '↓5m';
        hud.updateLatticeCompass(
          true,
          `DGX Spark Signal · ${distSpark}m (${dirSpark}, ${depthTag})`,
          '⚡',
          'spark'
        );
      } else {
        const dirAnomaly = describeShortDirection(yuki.position, yuki.forward, wormholeCave.tunnelMouthWorldPos);
        const distAnomaly = Math.round(yuki.position.distanceTo(wormholeCave.tunnelMouthWorldPos));
        hud.updateLatticeCompass(
          true,
          `Strange Resonance · ${distAnomaly}m (${dirAnomaly}, ↓7.5m)`,
          '📡',
          'anomaly'
        );
      }
      if (!chatActive && !modalPaused) {
        if (sparkCave.isInteractableFrom(yuki.position)) {
          hud.setNearbySealPrompt('Talk to DGX Spark ⚡');
        } else if (otto.isInteractableFrom(yuki.position)) {
          hud.setNearbySealPrompt(`Talk to ${otto.profile.name} (${otto.profile.title})`);
        } else {
          hud.setNearbySealPrompt(null);
        }
      } else {
        hud.setNearbySealPrompt(null);
      }
    }

    if (usePostProcessing) {
      composer.render();
    } else {
      renderer.render(scene, camera);
    }
    wormholeTransition.render(renderer);
  }

  animate();
}

initGame().catch((err) => {
  console.error('[Yuki the Seal] Initialization failed:', err);
});
