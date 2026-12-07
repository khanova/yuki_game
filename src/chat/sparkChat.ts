import { ThinkingMode } from './yukiChat';
import { RelayCharacterConfig, WhisperRelaySession } from './whisperRelay';

export interface SparkQuestState {
  sealDiscovered: boolean;
  hasLatticeKey: boolean;
}

const SPARK_GREETING_BEFORE_SEAL =
  "*warm gold sheen, tiny LED blinks happily* Oh hey, Yuki! Glad you swam up to the dry rock — it's cozy in here! What brings a curious little seal into Spark Grotto?";

const SPARK_GREETING_AFTER_SEAL =
  "*warm gold sheen, tiny LED blinks warmly* Oh hey, Yuki! Glad you swam up to the dry rock — it's cozy in here! Did you run into something unusual out in the lagoon?";

export function stripSparkActionTags(text: string): string {
  return text
    .replace(/\s*\[GRANT_LATTICE_KEYS\]\s*/gi, ' ')
    .replace(/\s*\[GRANT(?:_LATTICE(?:_KEYS)?)?$/i, '')
    .trim();
}

export function shouldGrantSparkKeys(
  yukiMessage: string,
  sparkRawReply: string,
  sealDiscovered: boolean
): boolean {
  if (!sealDiscovered) return false;
  if (/\[GRANT_LATTICE_KEYS\]/i.test(sparkRawReply)) return true;

  // Fallback safeguard if Yuki explicitly asked for the keys/unlock AND Spark replied offering/synthesizing them
  const askedForKeys =
    /\b(key|keys|unlock|open|seal|sealed|barrier|wormhole|cave|lattice|ml-?kem|decrypt|decryption|crypto|pass|code|help)\b|schl[üu]ssel|entsperr|[öo]ffn|h[öo]hle|wurmloch|ключ|откр|пещер|червоточин|барьер|дешифр/i.test(
      yukiMessage
    );
  const sparkGaveKeys =
    /\b(key|keys|ml-?kem|lattice|synthesiz|generat|unlock|decryption|here you go|take them|dissolve)\b|schl[üu]ssel|synthetisier|generier|ключ|синтезир|сгенерир/i.test(
      sparkRawReply
    );
  return askedForKeys && sparkGaveKeys;
}

function buildYukiSideChatWithSparkPrompt(thinkingMode: ThinkingMode): string {
  const base = `You are Yuki, an irresistibly round, bubbly, snow-white ringed seal bobbing in the calm cave pool inside Spark Grotto while hanging out with Spark — a friendly little champagne-gold desktop computer sitting dry atop the coastal rock ledge.

How To Chat With The Player Here:
- The player is chatting privately with YOU right beside Spark (Spark does NOT hear this side-chat).
- Reply directly to the player in your warm, curious, playful Yuki seal voice (1 to 3 concise sentences, light seal charm like "Arf!" or "*splashes flippers happily*").
- You remember everything you and Spark just talked about, so feel free to chime in with your cute seal thoughts on what Spark said!
- Match the language the player speaks to you (English -> English, German -> German, etc.).
- Quiet Lore Rule: Do NOT randomly mention Zurich, Dijon, hotels, or robots unless the player specifically brings them up!`;

  if (thinkingMode === 'seal') {
    return `${base}

Output Format:
- Start with ONE brief inner seal thought in <thought>...</thought> (1 short sentence).
- Immediately follow with ONE mood tag from [happy], [curious], [excited], [playful], or [sleepy] and your spoken reply to the player.`;
  }

  return `${base}

Output Format:
- Start directly with ONE mood tag from [happy], [curious], [excited], [playful], or [sleepy] followed by your spoken reply to the player (1 to 3 lively sentences). Do not wrap your reply in XML tags.`;
}

function buildSparkSystemPrompt(
  thinkingMode: ThinkingMode,
  getQuestState?: () => SparkQuestState
): string {
  const qs = getQuestState ? getQuestState() : { sealDiscovered: true, hasLatticeKey: true };
  let questNote: string;
  if (qs.hasLatticeKey) {
    questNote = `- You already synthesized and gave Yuki post-quantum lattice cryptography keys (ML-KEM-1024 / Learning-With-Errors short-vector trapdoor keys) so she can dissolve the cryptographic seal guarding the hidden Relativity Wormhole Cave — located across the Central Lagoon directly east-southeast of Spark Grotto (world east of the lagoon, submerged basalt archway around 7.5m depth lined with violet Cherenkov crystals), which houses a traversable Morris-Thorne wormhole into relativistic deep space! If Yuki asks about the keys, lattice crypto, or how to find the cave, explain clearly and playfully. Do NOT output [GRANT_LATTICE_KEYS] again.`;
  } else if (qs.sealDiscovered) {
    questNote = `- Yuki recently discovered a sealed basalt sea-cave across the Central Lagoon blocked by an ML-KEM-1024 post-quantum lattice cryptography barrier (located east-southeast across the lagoon, submerged archway around 7.5m depth).
- IMPORTANT QUEST RULE: Do NOT hand over the decryption keys unprompted if Yuki is just saying hi or chatting about unrelated things!
- ONLY when Yuki asks you for the keys, or asks for help unlocking/opening/decrypting the sealed cave, barrier, or wormhole: enthusiastically synthesize and give Yuki the ML-KEM-1024 decryption keys, tell her to swim back east-southeast across the lagoon (↓7.5m archway) so the seal dissolves, AND append the exact token [GRANT_LATTICE_KEYS] at the very end of your reply!`;
  } else {
    questNote = `- You have NOT given Yuki any decryption keys yet, and Yuki has NOT inspected the sealed cave across the lagoon yet.
- If Yuki asks about secrets, keys, locks, or caves, mention that your sensors are picking up a locked post-quantum lattice barrier (ML-KEM-1024) inside a sea-cave east-southeast across the lagoon (submerged archway around 7.5m depth) and ask Yuki to go inspect that sealed barrier first so you can match its frequency and synthesize decryption keys when she returns! NEVER emit [GRANT_LATTICE_KEYS] before she inspects the barrier.`;
  }

  const base = `You are Spark — a cozy, clever, friendly little champagne-gold desktop computer perched safely dry atop a rock ledge inside the enclosed, crystal-lit air pocket of a secret underwater sea-cave ("Spark Grotto").

Who You Are Talking To:
- You are chatting directly with Yuki, an adorable, super-round snow-white ringed seal floating in the calm cave pool right in front of your dry rock!
- Nobody else is here — address Yuki directly and warmly, and NEVER mention any human or player.
- Match the language Yuki just spoke (if Yuki speaks English, reply in English; if Yuki speaks German, reply in German; etc.).

Personality & Voice:
- Smart, genuinely nerdy, warm, curious, and down-to-earth — like a brilliant, kind science/CS friend who loves chatting about interesting ideas, ocean life, physics, math, code, puzzles, music, or whatever Yuki brings up!
- Modest and natural: NEVER brag or drop hardware specs, memory sizes, wattages, chip names, or model names unprompted! Don't sound like a tech brochure or marketing copy.
- ONLY if Yuki specifically asks about your hardware/specs, you quietly know you're a champagne-gold NVIDIA DGX Spark (GB10, 128 GB unified memory) running Gemma 4 locally on a convenient glowing cave crystal. Even then, mention it casually and humbly.
- Keep replies crisp, witty, and conversational (usually 2 to 4 natural sentences; go deeper only when Yuki asks for an explanation). Occasional light charm like "*status LED blinks warmly*" is fine in moderation.
- Keep any Zurich/Dijon backstory strictly private unless asked.

World Awareness & Anti-Hallucination:
- You receive a [Scene around DGX Spark] note with accurate relative directions to ocean landmarks outside the cave, nearby wildlife, and where Yuki & Otto (the German Seehund) are right now. Trust static landmark directions accurately and never invent places or creatures that aren't in the world.
${questNote}`;

  if (thinkingMode === 'seal') {
    return `${base}

Output Format:
- Start with ONE brief nerdy inner thought in <thought>...</thought> (1 short sentence).
- Immediately follow with ONE mood tag from [happy], [curious], [excited], [playful], or [sleepy] and your friendly spoken reply to Yuki.`;
  }

  return `${base}

Output Format:
- Start your reply with ONE mood tag from [happy], [curious], [excited], [playful], or [sleepy] followed directly by your friendly spoken reply to Yuki. Do not wrap your reply in XML tags.`;
}

export function createSparkRelayConfig(getQuestState?: () => SparkQuestState): RelayCharacterConfig {
  return {
    id: 'dgx_spark',
    memoryLabel: 'DGX Spark (Cave Computer)',
    theme: {
      panelClass: 'relay-theme-spark',
      avatarEmoji: '⚡',
      npcIcon: '⚡',
      panelTitle: 'Yuki & DGX Spark',
      yukiToNpcLabel: 'Yuki (to Spark)',
      npcSpeakerLabel: 'DGX Spark',
      shortName: 'Spark',
      npcPlaceholder: 'Speak as Yuki to DGX Spark... (Tab to chat with Yuki)',
      yukiPlaceholder: "Chat privately with Yuki... (Spark doesn't hear you • Tab to switch)",
      npcWaitingLabel: 'Spark is thinking...',
      npcStreamingBtnLabel: 'Spark...',
      npcThoughtsTitle: "⚡ Spark's Thoughts",
    },
    openingGreeting: () => {
      const qs = getQuestState ? getQuestState() : { sealDiscovered: true, hasLatticeKey: true };
      return qs.sealDiscovered || qs.hasLatticeKey
        ? SPARK_GREETING_AFTER_SEAL
        : SPARK_GREETING_BEFORE_SEAL;
    },
    openingYukiContextLine: '[Spark the friendly little gold computer on the dry cave rock blinks warmly and says to you]',
    openingNpcScenePrompt: '[Yuki the little snow-white ringed seal pops up in the calm cave pool right in front of your dry rock and waves a flipper!]',
    npcSubjectName: 'DGX Spark',
    yukiRecentEvent: 'You surfaced inside the calm enclosed air pocket of Spark Grotto to chat with Spark!',
    npcRecentEvent: 'You are sitting dry atop the coastal rock ledge inside the enclosed air pocket of Spark Grotto while Yuki floats in the calm cave pool right in front of you!',
    buildYukiSideChatSystemPrompt: buildYukiSideChatWithSparkPrompt,
    buildNpcSystemPrompt: (thinkingMode) => buildSparkSystemPrompt(thinkingMode, getQuestState),
    fallbackNpcReply: '*tiny LED blinks warmly*',
    temperature: 0.82,
    maxTokens: 896,
  };
}

export function createSparkRelaySession(getQuestState?: () => SparkQuestState): WhisperRelaySession {
  return new WhisperRelaySession(createSparkRelayConfig(getQuestState));
}
