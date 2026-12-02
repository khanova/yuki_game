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
import { YukiChatUI } from './ui/chatUI';

async function initGame() {
  const container = document.getElementById('game-container')!;
  const hudRoot = document.getElementById('hud-root')!;

  // 1. High-Performance WebGL2 Renderer tuned for NVIDIA GB10 GPU!
  const renderer = new THREE.WebGLRenderer({
    antialias: true,
    powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2.0));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.94;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  container.appendChild(renderer.domElement);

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

  // 3. Post-Processing Pipeline (Subtle HDR bloom for lanterns, bioluminescent trench corals, runes & glints!)
  const composer = new EffectComposer(renderer);
  const renderPass = new RenderPass(scene, camera);
  const bloomPass = new UnrealBloomPass(
    new THREE.Vector2(window.innerWidth, window.innerHeight),
    0.22,
    0.48,
    1.12
  );
  const outputPass = new OutputPass();
  composer.addPass(renderPass);
  composer.addPass(bloomPass);
  composer.addPass(outputPass);
  let usePostProcessing = true;

  // 4. World (Create environment BEFORE oceanSurface so heightmap texture is immediately ready!),
  //    Natural Swirling Current Borders, Particles, Audio, Yuki & Marine Ecosystem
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

  const particles = new OceanParticles();
  scene.add(particles.group);

  let gameStarted = false;
  let modalPaused = false;
  let chatActive = false;

  let marineLife!: MarineLifeManager;
  let yuki!: YukiController;
  let otto!: NpcSeal;
  let chatUI!: YukiChatUI;

  const chatSession = new YukiChatSession();
  const encounterSession = createOttoRelaySession();
  const sparkSession = createSparkRelaySession();
  const relaySessions: WhisperRelaySession[] = [encounterSession, sparkSession];

  const hud = new GameHUD(hudRoot, {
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
      if (!gameStarted || modalPaused || chatUI.isChatOpen()) return;
      if (sparkCave.isInteractableFrom(yuki.position)) {
        chatUI.openRelay(sparkSession);
      } else if (otto.isInteractableFrom(yuki.position)) {
        chatUI.openRelay(encounterSession);
      }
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
      if (preset === 'ultra') {
        renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2.0));
        usePostProcessing = true;
        bloomPass.enabled = true;
        renderer.shadowMap.enabled = true;
      } else if (preset === 'high') {
        renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
        usePostProcessing = true;
        bloomPass.enabled = true;
        renderer.shadowMap.enabled = true;
      } else {
        renderer.setPixelRatio(1.0);
        usePostProcessing = false;
        renderer.shadowMap.enabled = false;
      }
      composer.setSize(window.innerWidth, window.innerHeight);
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
        yuki.recordEvent('You surfaced inside the secret Spark Grotto cave to chat with the dry champagne-gold DGX Spark!');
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
              audio.playSealBark();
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
        characterMemories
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
      if (gameStarted && !chatActive) audio.playDolphinChirp();
    },
    onDolphinSplash: () => {
      if (gameStarted) audio.playSplashBreach(0.55);
    },
  });
  scene.add(marineLife.group);

  // 5. Load all high-quality sculpted GLB models + preload audio in parallel!
  const loader = new GLTFLoader();
  await Promise.all([
    yuki.load(loader),
    otto.load(loader),
    sparkCave.load(loader),
    environment.loadProps(loader),
    marineLife.loadAll(loader),
    audio.preload(),
  ]);

  hud.setReady();

  window.addEventListener('resize', () => {
    const w = window.innerWidth;
    const h = window.innerHeight;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
    composer.setSize(w, h);
    bloomPass.setSize(w, h);
  });

  (window as unknown as Record<string, unknown>).__yukiGame = {
    scene,
    camera,
    yuki,
    otto,
    sparkCave,
    marineLife,
    environment,
    oceanBorders,
    chatSession,
    encounterSession,
    sparkSession,
    chatUI,
    gpuName,
  };

  // Depth-responsive underwater fog palette (sunlit turquoise shallows -> deep abyssal twilight indigo!)
  const fogShallow = new THREE.Color('#127e99');
  const fogMid = new THREE.Color('#095276');
  const fogAbyss = new THREE.Color('#041c42');
  const deepShallow = new THREE.Color('#063458');
  const deepAbyss = new THREE.Color('#020d26');

  const clock = new THREE.Clock();
  let elapsed = 0;

  function animate() {
    requestAnimationFrame(animate);
    const dt = Math.min(clock.getDelta(), 0.05);
    if (!modalPaused) {
      elapsed += dt;
    }

    SharedOceanUniforms.uTime.value = elapsed;

    if (!modalPaused) {
      // Gently calm marine life speed (0.28x) while chatting so the world stays peacefully alive
      // without nearby creatures zipping completely out of sight mid-sentence!
      const worldDt = chatActive ? dt * 0.28 : dt;
      yuki.update(dt, elapsed, camera, particles, environment.geysers, environment.obstacles, oceanBorders, sparkCave);
      otto.update(otto.inConversation ? dt : worldDt, elapsed, yuki.position, particles, environment.obstacles, sparkCave);
      sparkCave.update(elapsed);
      marineLife.update(worldDt, elapsed, yuki.position, yuki.velocity, yuki.isDashing, particles, environment.obstacles);
      environment.update(worldDt, elapsed, particles);
      oceanBorders.update(dt, elapsed);
      oceanSurface.update(yuki.position);
      particles.update(dt, yuki.position, camera.position);
    }

    // Smooth underwater/surface regime synced to the LIVE Gerstner wave height at the camera!
    // Never switches into underwater fog/sky while the camera is still above a wave trough!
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
  }

  animate();
}

initGame().catch((err) => {
  console.error('[Yuki the Seal] Initialization failed:', err);
});
