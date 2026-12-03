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
import { YukiChatSession, describeShortDirection, describeRelativeDirection } from './chat/yukiChat';
import { createOttoRelaySession } from './chat/sealEncounterChat';
import { createSparkRelaySession } from './chat/sparkChat';
import { WhisperRelaySession } from './chat/whisperRelay';
import { YukiChatUI } from './ui/chatUI';
import { RelativisticPhysicsEngine, ObserverRelativityMetrics } from './space/relativityPhysics';
import { SpaceLevelManager } from './space/spaceLevel';
import { WormholeTransitionOverlay } from './space/wormholeTransition';

async function initGame() {
  const container = document.getElementById('game-container')!;
  const hudRoot = document.getElementById('hud-root')!;

  // 1. High-Performance WebGL2 Renderer tuned for NVIDIA GB10 GPU (with Firefox VRAM/TDR protection!)
  const isFirefox = /firefox/i.test(navigator.userAgent);
  const renderer = new THREE.WebGLRenderer({
    antialias: !isFirefox,
    powerPreference: 'high-performance',
  });
  let currentGraphicsPreset: GraphicsPreset = 'ultra';
  let contextLost = false;
  const computeTargetPixelRatio = (spaceMode: boolean): number => {
    const dpr = window.devicePixelRatio || 1;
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

  // 3. Relativistic Physics Engine, Space Level Ray-Tracer & Morris-Thorne Traversal Overlay
  const physics = new RelativisticPhysicsEngine();
  const spaceLevel = new SpaceLevelManager();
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
    onBlockedBySeal: () => {
      audio.playLatticeSealBounce();
      hud.showSealEchoToast(
        '🔒 Sealed by ML-KEM-1024 Lattice Cryptography! Visit DGX Spark in Spark Grotto (northwest cave) for the decryption keys.'
      );
    },
    onSealUnlocked: () => {
      audio.playLatticeSealUnlock();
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
  const sparkSession = createSparkRelaySession();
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
    onToggleMute: () => {
      const next = !audio.isMuted();
      audio.setMuted(next);
      return next;
    },
    onMusicVolume: (v) => audio.setMusicVolume(v),
    onSfxVolume: (v) => audio.setSfxVolume(v),
    onSensitivity: (v) => {
      yuki.sensitivity = v;
    },
    onInvertY: (v) => {
      yuki.invertY = v;
    },
    onGraphicsPreset: (preset: GraphicsPreset) => {
      currentGraphicsPreset = preset;
      if (preset === 'ultra') {
        usePostProcessing = true;
        bloomPass.enabled = true;
        renderer.shadowMap.enabled = true;
        spaceLevel.setQualityScale(isFirefox ? 0.85 : 1.0);
      } else if (preset === 'high') {
        usePostProcessing = true;
        bloomPass.enabled = true;
        renderer.shadowMap.enabled = true;
        spaceLevel.setQualityScale(0.75);
      } else {
        usePostProcessing = false;
        renderer.shadowMap.enabled = false;
        spaceLevel.setQualityScale(0.58);
      }
      renderer.setPixelRatio(computeTargetPixelRatio(inSpaceLevel));
      composer.setSize(window.innerWidth, window.innerHeight);
      bloomPass.setSize(window.innerWidth, window.innerHeight);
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

  chatUI = new YukiChatUI(hudRoot, chatSession, {
    onOpenSolo: () => {
      chatActive = true;
      hud.setChatActive(true);
      yuki.setControlActive(false);
      yuki.enterChatMode();
      audio.playSealBark();
    },
    onOpenRelay: (relay) => {
      chatActive = true;
      hud.setChatActive(true);
      yuki.setControlActive(false);
      if (relay === encounterSession) {
        const pose = otto.computeMeetingPose(yuki.position);
        otto.enterConversation(pose.npcTargetPos, pose.npcTargetYaw);
        yuki.enterSealEncounter(pose.yukiTargetPos, pose.yukiTargetYaw, otto.position, camera.position);
        yuki.recordEvent('You swam up to meet Otto, a friendly German Seehund wearing a navy sailor cap!');
      } else if (relay === sparkSession) {
        const pose = sparkCave.computeChatPose();
        yuki.enterObjectChat(pose.yukiAnchorPos, pose.yukiTargetYaw, pose.camPos, pose.camTarget);
        sparkCave.setActivity('idle');
        if (!wormholeCave.hasLatticeKey) {
          wormholeCave.grantLatticeKeys(false);
          audio.playLatticeKeyGranted();
          hud.showSealEchoToast(
            '🔑 DGX Spark gave you ML-KEM-1024 Lattice Crypto Keys! Wormhole Cave located east-southeast across the lagoon (↓7.5m arch).'
          );
          yuki.recordEvent(
            'DGX Spark just generated ML-KEM-1024 post-quantum lattice cryptography keys for you and told you the secret Relativity Wormhole Cave is directly east-southeast across the Central Lagoon at 7.5m depth!'
          );
        } else {
          yuki.recordEvent('You surfaced inside the secret Spark Grotto cave to chat with the dry champagne-gold DGX Spark!');
        }
      }
      audio.playSealBark();
    },
    onClose: (_mode, relay) => {
      chatActive = false;
      hud.setChatActive(false);
      if (relay === encounterSession) {
        otto.exitConversation();
      } else if (relay === sparkSession) {
        sparkCave.setActivity('idle');
      }
      yuki.exitChatMode();
      if (gameStarted && !modalPaused) {
        yuki.setControlActive(true);
      }
    },
    onSendSoloMessage: (text: string) => {
      chatUI.beginReply();
      yuki.setChatActivity('thinking', 'curious');

      const wildlifeSummary = marineLife.getNearbyWildlifeSummary(yuki.position);
      const recentEvent = yuki.getRecentEvent();
      const otherCharacters = [
        {
          name: `${otto.profile.name} (${otto.profile.title})`,
          description: 'friendly German North Sea harbor seal wearing a navy sailor cap, swimming freely around the sanctuary',
          pos: otto.position,
        },
        {
          name: 'DGX Spark',
          description: 'friendly champagne-gold desktop computer sitting dry on a rock ledge inside the hidden Spark Grotto cave',
          pos: sparkCave.sparkWorldPos,
        },
      ];
      const characterMemories = relaySessions.map((s) => s.getMemoryRecord());
      let startedSpeaking = false;

      let customSpaceContext: string | undefined;
      if (inSpaceLevel) {
        const m = lastSpaceMetrics ?? physics.computeObserverMetrics(yuki.position, yuki.velocity);
        const kerrDir = describeRelativeDirection(yuki.position, yuki.forward, physics.kerr.center);
        const starsDir = describeRelativeDirection(yuki.position, yuki.forward, physics.starsBarycenter);
        const bbhDir = describeRelativeDirection(yuki.position, yuki.forward, physics.bbh.center);
        const whDir = describeRelativeDirection(yuki.position, yuki.forward, physics.wormhole.center);
        customSpaceContext = [
          `[Scene around Yuki — Relativistic Space Level]:`,
          `You swam through the Morris-Thorne traversable wormhole and are now floating inside your adorable pressurized EVA seal spacesuit in curved relativistic spacetime!`,
          `Live Einstein telemetry: speed = ${(m.beta * 100).toFixed(1)}% speed of light (γ = ${m.gamma.toFixed(2)}), gravitational lapse α = ${m.lapseAlpha.toFixed(3)} (gravitational redshift z_g = ${m.gravRedshiftZ.toFixed(3)}, time dilation dt/dτ = ${m.timeDilationRate.toFixed(2)}×), Yuki proper clock = ${m.properTime.toFixed(1)}s vs coordinate clock = ${m.coordTime.toFixed(1)}s.`,
          `Nearby General Relativity wonders:`,
          `- Spinning Kerr Black Hole (a* = 0.96, asymmetric Doppler-beamed accretion disk & frame-dragging ergosphere): ${kerrDir}`,
          `- Large Non-Collapsing 3-Body Star System (Rigel-A blue giant, Sol-B golden star, Antares-C crimson giant obeying 1PN Einstein-Infeld-Hoffmann equations): ${starsDir}`,
          `- Two Merging Binary Black Holes (currently in ${physics.bbh.phase} phase, radiating quadrupole gravitational waves): ${bbhDir}`,
          `- Two fixed monumental Zima Blue (#16B4F1) ceramic pool-tile squares floating behind the Kerr Black Hole and the Merging Binary Black Holes — with a little white pool-cleaning robot peacefully gliding back and forth scrubbing the Zima Blue tiles behind the merging black holes!`,
          `- Return Morris-Thorne Traversable Wormhole back to the Ocean Sanctuary Cave: ${whDir}`,
          recentEvent ? `Recent moment: ${recentEvent}` : '',
        ]
          .filter(Boolean)
          .join('\n');
      }

      void chatSession.sendMessage(
        text,
        yuki.position,
        yuki.forward,
        wildlifeSummary,
        recentEvent,
        {
          onThoughtDelta: (thoughts) => {
            chatUI.updateThoughts(thoughts);
          },
          onContentDelta: (cleanText, mood) => {
            if (!startedSpeaking && cleanText.trim().length > 0) {
              startedSpeaking = true;
              if (inSpaceLevel) audio.playHelmetSealBark();
              else audio.playSealBark();
            }
            yuki.setChatActivity('speaking', mood);
            chatUI.updateContent(cleanText, mood);
          },
          onDone: (turn) => {
            yuki.setChatActivity('idle', turn.mood ?? 'happy');
            chatUI.finishReply(turn);
          },
          onError: (errMsg) => {
            yuki.setChatActivity('idle', 'neutral');
            chatUI.showError(errMsg);
          },
        },
        otherCharacters,
        characterMemories,
        customSpaceContext
      );
    },
    onSendRelayWhisper: (relay, whisperText) => {
      const yukiWildlifeSummary = marineLife.getNearbyWildlifeSummary(yuki.position);
      const isOtto = relay === encounterSession;
      const isSpark = relay === sparkSession;

      const npcPos = isSpark ? sparkCave.sparkWorldPos : otto.position;
      const npcForward = isSpark ? sparkCave.sparkForward : otto.forward;
      const npcWildlifeSummary = marineLife.getNearbyWildlifeSummary(isSpark ? sparkCave.center : otto.position);

      const yukiOtherCharacters = [
        {
          name: relay.theme.npcSpeakerLabel,
          description: isSpark
            ? 'friendly champagne-gold desktop computer sitting dry atop the coastal rock ledge right in front of you inside the sea-cave air pocket'
            : 'friendly German North Sea harbor seal wearing a navy sailor cap, facing you right now',
          pos: npcPos,
        },
      ];
      const npcOtherCharacters = [
        {
          name: 'Yuki',
          description: isSpark
            ? 'adorable super-round snow-white ringed seal floating in the calm cave pool right in front of your dry rock ledge'
            : 'adorable super-round snow-white ringed seal facing you right now',
          pos: yuki.position,
        },
        ...(isSpark
          ? [
              {
                name: `${otto.profile.name} (${otto.profile.title})`,
                description: 'friendly German North Sea harbor seal wearing a navy sailor cap swimming outside in the ocean',
                pos: otto.position,
              },
            ]
          : [
              {
                name: 'DGX Spark',
                description: 'friendly champagne-gold computer perched dry inside the hidden underwater sea-cave island',
                pos: sparkCave.sparkWorldPos,
              },
            ]),
      ];

      let yukiStartedSpeaking = false;
      let npcStartedSpeaking = false;

      void relay.sendWhisperToYuki(
        whisperText,
        chatSession.thinkingMode,
        {
          yukiPos: yuki.position,
          yukiForward: yuki.forward,
          yukiWildlifeSummary,
          yukiOtherCharacters,
          npcPos,
          npcForward,
          npcWildlifeSummary,
          npcOtherCharacters,
        },
        {
          onYukiStart: () => {
            chatUI.beginRelayYukiStage();
            yuki.setChatActivity('thinking', 'curious');
            if (isOtto) otto.setConversationActivity('listening', 'curious');
            if (isSpark) sparkCave.setActivity('idle');
          },
          onYukiThoughtDelta: (thoughts) => {
            chatUI.updateThoughts(thoughts);
          },
          onYukiDelta: (cleanText, mood) => {
            if (!yukiStartedSpeaking && cleanText.trim().length > 0) {
              yukiStartedSpeaking = true;
              audio.playSealBark();
            }
            yuki.setChatActivity('speaking', mood);
            if (isOtto) otto.setConversationActivity('listening', 'curious');
            if (isSpark) sparkCave.setActivity('idle');
            chatUI.updateRelayYukiDelta(cleanText);
          },
          onYukiDone: (entry) => {
            yuki.setChatActivity('listening', 'curious');
            chatUI.finishRelayYukiStage(entry);
          },
          onNpcStart: () => {
            chatUI.beginRelayNpcStage();
            yuki.setChatActivity('listening', 'curious');
            if (isOtto) otto.setConversationActivity('listening', 'curious');
            if (isSpark) sparkCave.setActivity('thinking');
          },
          onNpcDelta: (cleanText, mood) => {
            if (!npcStartedSpeaking && cleanText.trim().length > 0) {
              npcStartedSpeaking = true;
              if (isOtto) audio.playSealBark();
              else if (isSpark) audio.playSparkChime();
            }
            yuki.setChatActivity('listening', mood);
            if (isOtto) otto.setConversationActivity('speaking', mood);
            if (isSpark) sparkCave.setActivity('speaking');
            chatUI.updateRelayNpcDelta(cleanText);
          },
          onNpcDone: (_entry) => {
            yuki.setChatActivity('idle', 'happy');
            if (isOtto) otto.setConversationActivity('idle', 'happy');
            if (isSpark) sparkCave.setActivity('idle');
            chatUI.finishRelayTurn();
          },
          onError: (errMsg) => {
            yuki.setChatActivity('idle', 'neutral');
            if (isOtto) otto.setConversationActivity('idle', 'neutral');
            if (isSpark) sparkCave.setActivity('idle');
            chatUI.showError(errMsg);
          },
        }
      );
    },
    onResetMemory: (_mode, relay) => {
      yuki.setChatActivity('idle', 'happy');
      if (relay === encounterSession) {
        otto.setConversationActivity('idle', 'happy');
      } else if (relay === sparkSession) {
        sparkCave.setActivity('idle');
      }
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

  // Optional Space Level camera aim helper (keys 1-4) so exploring vast 3D relativistic space is effortless!
  const aimCameraAt = (target: THREE.Vector3) => {
    const d = target.clone().sub(yuki.position);
    const horiz = Math.max(Math.hypot(d.x, d.z), 0.001);
    yuki.camYaw = Math.atan2(-d.x, -d.z);
    yuki.camPitch = THREE.MathUtils.clamp(-Math.atan2(d.y, horiz) + 0.06, -0.75, 0.85);
  };

  window.addEventListener('keydown', (e) => {
    if (!gameStarted || modalPaused || chatActive) return;
    const tag = (document.activeElement?.tagName || '').toLowerCase();
    if (tag === 'input' || tag === 'textarea') return;
    if (inSpaceLevel) {
      if (e.code === 'Digit1') {
        aimCameraAt(physics.kerr.center);
        hud.showSealEchoToast('🌀 Aligned toward Spinning Kerr Black Hole (a* = 0.96)');
      } else if (e.code === 'Digit2') {
        aimCameraAt(physics.starsBarycenter);
        hud.showSealEchoToast('✨ Aligned toward Non-Collapsing 1PN EIH 3-Body Star System');
      } else if (e.code === 'Digit3') {
        aimCameraAt(physics.bbh.center);
        hud.showSealEchoToast('🕳️ Aligned toward Two Merging Binary Black Holes');
      } else if (e.code === 'Digit4') {
        aimCameraAt(physics.wormhole.center);
        hud.showSealEchoToast('🌌 Aligned toward Morris–Thorne Return Wormhole');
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
    spaceLevel.setQualityScale(
      currentGraphicsPreset === 'ultra' ? (isFirefox ? 0.85 : 1.0) : currentGraphicsPreset === 'high' ? 0.75 : 0.58
    );
    renderer.setPixelRatio(computeTargetPixelRatio(toSpace));
    composer.setSize(window.innerWidth, window.innerHeight);
    bloomPass.setSize(window.innerWidth, window.innerHeight);
    spaceBgPass.enabled = toSpace;
    renderPass.clear = !toSpace;
    renderPass.clearDepth = toSpace;
    bloomPass.strength = toSpace ? 0.34 : 0.22;
    bloomPass.threshold = toSpace ? 0.90 : 1.12;
    renderer.toneMappingExposure = toSpace ? 1.04 : 0.94;

    if (toSpace) {
      // Snapshot clocks on crossing into Space so returning through the wormhole manifests the Twin Paradox!
      spaceEntryProperTime = physics.properTime;
      spaceEntryCoordTime = physics.coordTime;
      // Emerging from the Space-side Morris-Thorne Wormhole facing -Z straight at the Spinning Kerr Black Hole,
      // 3-Body Star System on the left, Merging Binary Black Holes on the right, Return Wormhole right behind!
      yuki.setSpaceMode(true, new THREE.Vector3(0, 0, 24), Math.PI);
      yuki.recordEvent('You just crossed through the Morris-Thorne traversable wormhole into curved relativistic deep space wearing your pressurized seal spacesuit!');
      hud.showSealEchoToast('🌌 Entered Relativistic Spacetime via Morris–Thorne Wormhole — Spacesuit Online!');
    } else {
      const dProper = Math.max(0, physics.properTime - spaceEntryProperTime);
      const dCoord = Math.max(0, physics.coordTime - spaceEntryCoordTime);
      const twinExtra = Math.max(0, dCoord - dProper);
      // Advance Ocean Sanctuary world clock by the extra dilated coordinate time (Twin Paradox!)
      elapsed += twinExtra;
      const exitPose = wormholeCave.getExitSpawnPose();
      yuki.setSpaceMode(false, exitPose.pos, exitPose.yaw);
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
  const viewParam = new URLSearchParams(window.location.search).get('view');
  if (viewParam) {
    const startOverlay = document.getElementById('title-overlay');
    const hudLayer = document.getElementById('hud-layer');
    if (startOverlay) startOverlay.classList.add('hidden');
    if (hudLayer) hudLayer.style.display = 'block';
    gameStarted = true;
    yuki.setControlActive(true);

    if (viewParam === 'wormhole') {
      wormholeCave.grantLatticeKeys(true);
      const p = wormholeCave.localToWorld(0, 5.4);
      const targetYaw = Math.atan2(
        wormholeCave.wormholeWorldPos.x - p.x,
        wormholeCave.wormholeWorldPos.z - p.z
      );
      yuki.setSpaceMode(false, new THREE.Vector3(p.x, -8.2, p.z), targetYaw);
      aimCameraAt(wormholeCave.wormholeWorldPos);
      yuki.camPitch = 0.04;
    } else if (viewParam === 'locked-cave') {
      // Outside the grand submerged Wormhole Cave archway showing the locked Post-Quantum Lattice Seal!
      const p = wormholeCave.localToWorld(-0.4, 24.5);
      const mouth = wormholeCave.localToWorld(-0.45, 17.6);
      const targetYaw = Math.atan2(mouth.x - p.x, mouth.z - p.z);
      yuki.setSpaceMode(false, new THREE.Vector3(p.x, -7.6, p.z), targetYaw);
      aimCameraAt(new THREE.Vector3(mouth.x, -7.6, mouth.z));
      yuki.camPitch = 0.04;
    } else if (viewParam === 'space') {
      wormholeCave.grantLatticeKeys(true);
      applyLevelSwitch(true);
    } else if (viewParam === 'kerr') {
      wormholeCave.grantLatticeKeys(true);
      applyLevelSwitch(true);
      yuki.setSpaceMode(true, new THREE.Vector3(0, 22, -162), Math.PI);
      aimCameraAt(physics.kerr.center);
    } else if (viewParam === 'bbh') {
      wormholeCave.grantLatticeKeys(true);
      applyLevelSwitch(true);
      // Fast-forward slightly into graceful inspiral (full Peters 1964 inspiral takes ~24.1 min!)
      physics.stepCosmos(95.0);
      const b = physics.bbh.center;
      yuki.setSpaceMode(true, new THREE.Vector3(b.x - 74, b.y + 38, b.z + 78), -Math.PI * 0.75);
      aimCameraAt(b);
    } else if (viewParam === 'stars') {
      wormholeCave.grantLatticeKeys(true);
      applyLevelSwitch(true);
      const s = physics.starsBarycenter;
      yuki.setSpaceMode(true, new THREE.Vector3(s.x + 195, s.y + 88, s.z + 230), -Math.PI * 0.75);
      aimCameraAt(s);
    } else if (viewParam === 'relspeed') {
      wormholeCave.grantLatticeKeys(true);
      applyLevelSwitch(true);
      yuki.setSpaceMode(true, new THREE.Vector3(-85, 30, 120), Math.PI * 0.95);
      yuki.geodesicFreeFall = true;
      yuki.fourVelSpatial.set(-0.65, 0.08, -3.55); // beta = 0.963c, gamma = 3.74!
      aimCameraAt(new THREE.Vector3(-125, 30, -200));
    } else if (viewParam === 'seam-check') {
      // Exact high-speed distant angle looking directly across KERR_BOUND toward the 3-Body Star System (900u away)!
      wormholeCave.grantLatticeKeys(true);
      applyLevelSwitch(true);
      yuki.setSpaceMode(true, new THREE.Vector3(240, 28, -510), 0.55);
      yuki.geodesicFreeFall = true;
      yuki.fourVelSpatial.set(-2.9, 0.1, -1.9); // beta = 0.959c!
      aimCameraAt(physics.starsBarycenter);
    } else if (viewParam === 'timedilation') {
      // Hovering steadily inside Kerr's Ergosphere (r ~ 12.1 -> GR 1/alpha ~ 3.5x gravitational time dilation & blueshift!)
      wormholeCave.grantLatticeKeys(true);
      applyLevelSwitch(true);
      const k = physics.kerr.center;
      yuki.setSpaceMode(true, new THREE.Vector3(k.x + 11.8, k.y + 0.6, k.z + 2.4), Math.PI);
      aimCameraAt(physics.starsBarycenter);
    }
  }

  // Depth-responsive underwater fog palette (sunlit turquoise shallows -> deep abyssal twilight indigo!)
  const fogShallow = new THREE.Color('#127e99');
  const fogMid = new THREE.Color('#095276');
  const fogAbyss = new THREE.Color('#041c42');
  const deepShallow = new THREE.Color('#063458');
  const deepAbyss = new THREE.Color('#020d26');

  const clock = new THREE.Clock();

  function animate() {
    requestAnimationFrame(animate);
    if (contextLost) return;
    const dt = Math.min(clock.getDelta(), 0.05);
    if (!modalPaused) {
      elapsed += dt;
      portalCooldown = Math.max(0, portalCooldown - dt);
    }

    wormholeTransition.update(dt, elapsed);

    if (inSpaceLevel) {
      if (!modalPaused && !wormholeTransition.isActive()) {
        const { metrics } = yuki.updateSpace(dt, camera, physics);
        lastSpaceMetrics = metrics;
        spaceLevel.update(dt, camera, yuki.group, yuki.position, yuki.spaceThrustLevel, physics, metrics);
        audio.updateSpaceAudio(dt, camera, yuki.position, yuki.spaceThrustLevel, physics, metrics);

        if (gameStarted) {
          const beacons = spaceLevel.computeAberratedBeacons(camera, physics, metrics);
          hud.updateSpaceTelemetry(metrics, physics.bbh.phase, yuki.geodesicFreeFall, beacons);
          hud.setNearbySealPrompt(null);
        }

        // Check event horizon crossing (safe relativistic Hawking-horizon rescue back to wormhole entry!)
        if (metrics.crossedHorizon) {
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
      }

      if (usePostProcessing) {
        composer.render();
      } else {
        renderer.autoClear = true;
        renderer.render(spaceLevel.bgScene, spaceLevel.bgCamera);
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
      if (wormholeCave.hasLatticeKey) {
        const dirHint = describeShortDirection(yuki.position, yuki.forward, wormholeCave.tunnelMouthWorldPos);
        const distCave = Math.round(yuki.position.distanceTo(wormholeCave.tunnelMouthWorldPos));
        const statusStr = wormholeCave.sealUnlocked ? 'Unlocked' : 'ML-KEM Key';
        hud.updateLatticeCompass(
          true,
          `${statusStr} · Wormhole Cave ${distCave}m (${dirHint})`
        );
      } else {
        hud.updateLatticeCompass(false, '');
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
