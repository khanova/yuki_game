import * as THREE from 'three';
import { AudioManager } from '../audio/audioManager';
import { YukiController } from '../entities/yukiController';
import { NpcSeal } from '../entities/npcSeal';
import { MarineLifeManager } from '../entities/marineLife';
import { SparkCave } from '../world/sparkCave';
import { WormholeCave } from '../world/wormholeCave';
import { GameHUD } from '../ui/hud';
import { YukiChatUI } from '../ui/chatUI';
import { YukiChatSession } from './yukiChat';
import { WhisperRelaySession } from './whisperRelay';
import { RelativisticPhysicsEngine, ObserverRelativityMetrics } from '../space/relativityPhysics';
import { buildSpaceChatContext } from '../space/spaceChatContext';

export interface GameChatCoordinatorDeps {
  hudRoot: HTMLElement;
  camera: THREE.PerspectiveCamera;
  audio: AudioManager;
  hud: GameHUD;
  sparkCave: SparkCave;
  wormholeCave: WormholeCave;
  physics: RelativisticPhysicsEngine;
  chatSession: YukiChatSession;
  encounterSession: WhisperRelaySession;
  sparkSession: WhisperRelaySession;
  relaySessions: WhisperRelaySession[];
  getYuki: () => YukiController;
  getOtto: () => NpcSeal;
  getMarineLife: () => MarineLifeManager;
  getGameStarted: () => boolean;
  getModalPaused: () => boolean;
  getInSpaceLevel: () => boolean;
  getLastSpaceMetrics: () => ObserverRelativityMetrics | null;
  setChatActive: (active: boolean) => void;
}

/**
 * Wires up Yuki's solo chat, Otto Seehund two-seal encounters, and DGX Spark
 * grotto relay sessions (including ML-KEM-1024 lattice key handoff and live
 * Relativistic Space context injection).
 */
export function createGameChatUI(deps: GameChatCoordinatorDeps): YukiChatUI {
  const {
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
    getYuki,
    getOtto,
    getMarineLife,
    getGameStarted,
    getModalPaused,
    getInSpaceLevel,
    getLastSpaceMetrics,
    setChatActive,
  } = deps;

  const chatUI = new YukiChatUI(hudRoot, chatSession, {
    onOpenSolo: () => {
      const yuki = getYuki();
      setChatActive(true);
      hud.setChatActive(true);
      yuki.setControlActive(false);
      yuki.enterChatMode();
      audio.playSealBark();
    },
    onOpenRelay: (relay) => {
      const yuki = getYuki();
      const otto = getOtto();
      setChatActive(true);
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
          yuki.recordEvent(
            'You surfaced inside the secret Spark Grotto cave to chat with the dry champagne-gold DGX Spark!'
          );
        }
      }
      audio.playSealBark();
    },
    onClose: (_mode, relay) => {
      const yuki = getYuki();
      const otto = getOtto();
      setChatActive(false);
      hud.setChatActive(false);
      if (relay === encounterSession) {
        otto.exitConversation();
      } else if (relay === sparkSession) {
        sparkCave.setActivity('idle');
      }
      yuki.exitChatMode();
      if (getGameStarted() && !getModalPaused()) {
        yuki.setControlActive(true);
      }
    },
    onSendSoloMessage: (text: string) => {
      const yuki = getYuki();
      const otto = getOtto();
      const marineLife = getMarineLife();
      const inSpaceLevel = getInSpaceLevel();

      chatUI.beginReply();
      yuki.setChatActivity('thinking', 'curious');

      const wildlifeSummary = marineLife.getNearbyWildlifeSummary(yuki.position);
      const recentEvent = yuki.getRecentEvent();
      const otherCharacters = [
        {
          name: `${otto.profile.name} (${otto.profile.title})`,
          description:
            'friendly German North Sea harbor seal wearing a navy sailor cap, swimming freely around the sanctuary',
          pos: otto.position,
        },
        {
          name: 'DGX Spark',
          description:
            'friendly champagne-gold desktop computer sitting dry on a rock ledge inside the hidden Spark Grotto cave',
          pos: sparkCave.sparkWorldPos,
        },
      ];
      const characterMemories = relaySessions.map((s) => s.getMemoryRecord());
      let startedSpeaking = false;

      const customSpaceContext = inSpaceLevel
        ? buildSpaceChatContext(
            yuki.position,
            yuki.forward,
            yuki.velocity,
            physics,
            getLastSpaceMetrics(),
            recentEvent
          )
        : undefined;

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
      const yuki = getYuki();
      const otto = getOtto();
      const marineLife = getMarineLife();

      const yukiWildlifeSummary = marineLife.getNearbyWildlifeSummary(yuki.position);
      const isOtto = relay === encounterSession;
      const isSpark = relay === sparkSession;

      const npcPos = isSpark ? sparkCave.sparkWorldPos : otto.position;
      const npcForward = isSpark ? sparkCave.sparkForward : otto.forward;
      const npcWildlifeSummary = marineLife.getNearbyWildlifeSummary(
        isSpark ? sparkCave.center : otto.position
      );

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
                description:
                  'friendly German North Sea harbor seal wearing a navy sailor cap swimming outside in the ocean',
                pos: otto.position,
              },
            ]
          : [
              {
                name: 'DGX Spark',
                description:
                  'friendly champagne-gold computer perched dry inside the hidden underwater sea-cave island',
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
      getYuki().setChatActivity('idle', 'happy');
      if (relay === encounterSession) {
        getOtto().setConversationActivity('idle', 'happy');
      } else if (relay === sparkSession) {
        sparkCave.setActivity('idle');
      }
    },
  });

  return chatUI;
}
