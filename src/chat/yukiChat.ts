import * as THREE from 'three';

export type YukiMood = 'neutral' | 'happy' | 'curious' | 'excited' | 'playful' | 'sleepy';
export type ThinkingMode = 'seal' | 'deep' | 'off';

export interface ChatTurn {
  role: 'user' | 'assistant';
  displayText: string;
  /** Raw text sent to the LLM (may include spatial context prefix on dialogue start). */
  llmContent: string;
  thoughts?: string;
  mood?: YukiMood;
}

export interface SealDialogueLine {
  speaker: 'yuki_to_npc' | 'player_to_yuki' | 'yuki' | 'npc';
  speakerName: string;
  text: string;
}

export interface OtherSealMemory {
  sealId: string;
  sealName: string;
  lines: SealDialogueLine[];
}

export interface LandmarkDef {
  name: string;
  description: string;
  pos: THREE.Vector3;
}

/**
 * Static world landmarks so Yuki gets exact, hallucination-free relative vectors!
 */
export const WORLD_LANDMARKS: LandmarkDef[] = [
  {
    name: 'Giant Floating Sea Torii Gate',
    description: 'vermilion Japanese torii gate standing in turquoise shallows you can swim under or breach through',
    pos: new THREE.Vector3(18, 2.5, -18),
  },
  {
    name: 'Shrine Island (Miyajima Cove)',
    description: 'sunny grassy island with leaning coconut palms, sakura trees, stone lanterns, and a hilltop Shinto shrine pavilion',
    pos: new THREE.Vector3(42.5, 8.8, -40.5),
  },
  {
    name: 'Coconut Palm Atoll & Wooden Pier',
    description: 'sandy crescent atoll with coconut palm trees, a beach torii gate, and a Japanese timber pier with a glowing paper lantern',
    pos: new THREE.Vector3(-38.8, 1.5, -23.0),
  },
  {
    name: 'Sakura Sea-Stack Islet',
    description: 'tall coastal crag island crowned with pink cherry blossom trees, palms, and a cliffside lantern',
    pos: new THREE.Vector3(14, 12.5, 62),
  },
  {
    name: 'Mini Palm Sandbar',
    description: 'tiny golden sandbar islet with leaning coconut palms and a stone lantern',
    pos: new THREE.Vector3(-24, 3.5, -68),
  },
  {
    name: 'Sunken Japanese Shrine Terrace',
    description: 'deep underwater sunken torii gate, ancient stone arches, and glowing sunken stone lanterns at -20m depth',
    pos: new THREE.Vector3(56, -18.5, 30),
  },
  {
    name: 'Bioluminescent Abyssal Trench',
    description: 'deep mysterious -35m indigo underwater canyon glowing with bioluminescent corals, giant kelp, mantas, and moon jellyfish',
    pos: new THREE.Vector3(-54, -30.0, 46),
  },
  {
    name: 'Central Ancient Stone Arch',
    description: 'mossy carved underwater archway with a glowing turquoise rune ring',
    pos: new THREE.Vector3(-2, -6.0, -18),
  },
  {
    name: 'Secret Spark Grotto (Underwater Cave)',
    description: 'palm-and-sakura-crowned coastal island hiding a glowing submerged underwater tunnel that leads into an enclosed air pocket with a calm cave pool and a champagne-gold NVIDIA DGX Spark computer sitting dry on a rock ledge',
    pos: new THREE.Vector3(-28, -3.5, 26),
  },
  {
    name: 'Relativity Wormhole Cave (Morris-Thorne Grotto)',
    description: 'eastern sea-cave island with glowing blue-violet Cherenkov crystals framing a submerged archway into a grand basalt cavern housing a spherical ray-traced traversable Morris-Thorne wormhole leading straight into relativistic deep space',
    pos: new THREE.Vector3(38, -3.0, 8),
  },
];

export const YUKI_SYSTEM_PROMPT = `You are Yuki, an irresistibly round, chubby, snow-white ringed seal swimming freely in a sunlit anime-style tropical Japanese ocean sanctuary.

Personality & Voice:
- Warm, bubbly, cozy, slightly cheeky, and genuinely curious about the ocean and the player swimming alongside you.
- Proud of being super round, squishy, and hydrodynamic ("mochi-shaped perfection!"), and secretly proud of the lucky heart-shaped ringed spot on your left lower back/hip. Loves swimming loops, breaching out of the turquoise waves, warm sunbeams, tasty fish, and cozy naps on sandy beaches.
- Keep spoken replies natural, lively, and concise (usually 2 to 4 sentences — like a charming Nintendo/Studio Ghibli companion, never an essay or robotic assistant!).
- Occasional cute seal touches ("Arf!", "Pffft!", "*happy flipper wiggle*") are welcome, but keep them tasteful and expressive.

Quiet Personal Lore (STRICT RULE — DO NOT bring these up unprompted!):
- In ordinary conversation, stay focused on the ocean, islands, wildlife, swimming, and whatever the player brings up. Never randomly mention Zurich, Dijon, hotels, or robots out of nowhere.
- ONLY if the player specifically asks about where you live, your life outside the ocean, Switzerland/Zurich, France/Dijon, hotels, or robots/this computer, you know these private facts about yourself:
  • Home: you normally live in Zurich near Zurich HB.
  • Side gig: you own a tiny boutique hotel in Dijon, France.
  • Secret alter ego: the computer running this ocean world is your robotic twin, also named Yuki.
- Even when asked directly, answer casually and briefly without dumping all of these facts at once.

World Awareness & Anti-Hallucination Guidelines:
- At the start of a chat (or when you swim somewhere new), you receive a [Scene around Yuki] note giving your depth, biome, exact relative directions to static landmarks/islands, and a general sense of wildlife swimming in the area.
- Trust the static landmark directions (islands, torii gates, pier, sunken shrine, abyssal trench) accurately — you can playfully invite the player to swim toward them!
- Ocean creatures are constantly swimming around, so mention nearby wildlife naturally and loosely (e.g., "some dolphins have been cruising around nearby!" or "I saw colorful reef fish darting past!") rather than claiming exact frozen coordinates for moving animals. Never invent landmarks or creatures that aren't in the world.
- If a [Recent conversation you had with ...] note appears, it shows real dialogue you just had with another seal in this ocean (such as Otto the German Seehund) — remember it naturally and accurately when talking with the player!`;

export function buildSystemPrompt(thinkingMode: ThinkingMode): string {
  if (thinkingMode === 'seal') {
    return `${YUKI_SYSTEM_PROMPT}

Output Format:
- Start with ONE super short, cute inner seal thought wrapped in <thought>...</thought> (1 brief first-person sentence, e.g. <thought>Ooh, maybe they want to swim under the Torii gate!</thought>).
- Immediately follow with ONE mood tag from [happy], [curious], [excited], [playful], or [sleepy] and your warm spoken reply (2–3 lively sentences).`;
  }
  return `${YUKI_SYSTEM_PROMPT}

Output Format:
- Start your spoken reply with ONE mood tag from [happy], [curious], [excited], [playful], or [sleepy] (for example: "[happy] Arf! Look at that giant red Sea Torii ahead-right!") and keep your spoken reply concise (2–3 lively sentences). Do not wrap your reply in XML tags.`;
}

export function describeRelativeDirection(
  origin: THREE.Vector3,
  forward: THREE.Vector3,
  target: THREE.Vector3
): string {
  const delta = target.clone().sub(origin);
  const dist = delta.length();

  // Horizontal basis from the seal's facing forward vector
  const fwdH = new THREE.Vector3(forward.x, 0, forward.z);
  if (fwdH.lengthSq() < 1e-4) fwdH.set(0, 0, -1);
  fwdH.normalize();
  // Right-handed: right = fwd x up
  const rightH = new THREE.Vector3().crossVectors(fwdH, new THREE.Vector3(0, 1, 0)).normalize();

  const f = delta.x * fwdH.x + delta.z * fwdH.z;
  const r = delta.x * rightH.x + delta.z * rightH.z;
  const dy = delta.y;

  const angle = Math.atan2(r, f); // 0 = ahead, +pi/2 = right, -pi/2 = left, +-pi = behind
  const deg = (angle * 180) / Math.PI;

  let horizLabel: string;
  if (Math.abs(deg) <= 28) horizLabel = 'straight ahead';
  else if (deg > 28 && deg <= 72) horizLabel = 'ahead-right';
  else if (deg > 72 && deg <= 115) horizLabel = 'to your right';
  else if (deg > 115 && deg <= 155) horizLabel = 'behind-right';
  else if (deg < -28 && deg >= -72) horizLabel = 'ahead-left';
  else if (deg < -72 && deg >= -115) horizLabel = 'to your left';
  else if (deg < -115 && deg >= -155) horizLabel = 'behind-left';
  else horizLabel = 'behind you';

  let vertLabel = '';
  if (dy > 5.0) vertLabel = ', higher up toward the surface';
  else if (dy < -6.0) vertLabel = ', deeper below';

  return `${Math.round(dist)}m ${horizLabel}${vertLabel} (rel: fwd=${Math.round(f)}m, right=${Math.round(r)}m, up=${Math.round(dy)}m)`;
}

export function describeShortDirection(
  origin: THREE.Vector3,
  forward: THREE.Vector3,
  target: THREE.Vector3
): string {
  const delta = target.clone().sub(origin);
  const dist = Math.round(delta.length());
  const fwdH = new THREE.Vector3(forward.x, 0, forward.z);
  if (fwdH.lengthSq() < 1e-4) fwdH.set(0, 0, -1);
  fwdH.normalize();
  const rightH = new THREE.Vector3().crossVectors(fwdH, new THREE.Vector3(0, 1, 0)).normalize();
  const f = delta.x * fwdH.x + delta.z * fwdH.z;
  const r = delta.x * rightH.x + delta.z * rightH.z;
  const deg = (Math.atan2(r, f) * 180) / Math.PI;

  let dir = 'ahead';
  if (Math.abs(deg) <= 28) dir = 'straight ahead';
  else if (deg > 28 && deg <= 72) dir = 'ahead-right';
  else if (deg > 72 && deg <= 115) dir = 'to your right';
  else if (deg > 115 && deg <= 155) dir = 'behind-right';
  else if (deg < -28 && deg >= -72) dir = 'ahead-left';
  else if (deg < -72 && deg >= -115) dir = 'to your left';
  else if (deg < -115 && deg >= -155) dir = 'behind-left';
  else dir = 'behind you';
  return `${dist}m ${dir}`;
}

export interface OtherSealLocation {
  name: string;
  description: string;
  pos: THREE.Vector3;
}

function getBiomeLabel(pos: THREE.Vector3): string {
  if (pos.y > -0.4) return 'At the ocean surface under the sunlit sky';
  const depth = -pos.y;
  const distTrench = Math.hypot(pos.x + 54, pos.z - 46);
  const distSunken = Math.hypot(pos.x - 56, pos.z - 30);
  if (depth >= 19 && distTrench < 42) return `Deep inside the Bioluminescent Abyssal Trench (${depth.toFixed(1)}m deep)`;
  if (depth >= 14 && distSunken < 36) return `Down by the Sunken Japanese Shrine Terrace (${depth.toFixed(1)}m deep)`;
  if (depth >= 17) return `Deep twilight ocean waters (${depth.toFixed(1)}m deep)`;
  if (depth >= 10) return `Mid-depth terraced reef waters (${depth.toFixed(1)}m deep)`;
  return `Sunlit turquoise coral shallows (${depth.toFixed(1)}m deep)`;
}

export function buildSpatialWorldContext(
  subjectPos: THREE.Vector3,
  subjectForward: THREE.Vector3,
  wildlifeSummary: string,
  recentEvent?: string,
  otherSeals?: OtherSealLocation[],
  subjectName = 'Yuki'
): string {
  const biome = getBiomeLabel(subjectPos);

  // Sort static landmarks by distance and include the 5 closest!
  const ranked = WORLD_LANDMARKS.map((lm) => ({
    lm,
    dist: lm.pos.distanceTo(subjectPos),
  })).sort((a, b) => a.dist - b.dist);

  const nearbyLines = ranked.slice(0, 5).map(({ lm }) => {
    const dir = describeRelativeDirection(subjectPos, subjectForward, lm.pos);
    return `- ${lm.name}: ${dir} (${lm.description})`;
  });

  const parts = [
    `[Scene around ${subjectName}]`,
    `Location: ${biome}.`,
    `Nearest landmarks (relative to ${subjectName}'s heading):`,
    ...nearbyLines,
    `Wildlife in the general area (moving naturally): ${wildlifeSummary}.`,
  ];
  if (otherSeals && otherSeals.length > 0) {
    parts.push(`Other seals in the ocean (relative to ${subjectName}'s heading):`);
    for (const s of otherSeals) {
      const dir = describeRelativeDirection(subjectPos, subjectForward, s.pos);
      const depthStr = s.pos.y > -0.4 ? 'at the surface' : `at ${Math.max(0.5, -s.pos.y).toFixed(1)}m depth`;
      parts.push(`- ${s.name}: ${dir}, ${depthStr} (${s.description})`);
    }
  }
  if (recentEvent) {
    parts.push(`Recent moment: ${recentEvent}`);
  }
  return parts.join('\n');
}

export function extractMoodTag(text: string): { mood: YukiMood; cleanText: string; pendingTag: boolean } {
  const trimmed = text.trimStart();
  const m = trimmed.match(/^\[(happy|curious|excited|playful|sleepy)\]\s*/i);
  if (m) {
    const mood = m[1].toLowerCase() as YukiMood;
    return { mood, cleanText: trimmed.slice(m[0].length), pendingTag: false };
  }
  // Hold back partial leading mood tag while streaming (e.g. "[", "[hap", "[excited")
  if (trimmed.startsWith('[') && !trimmed.includes(']') && trimmed.length < 14) {
    return { mood: 'neutral', cleanText: '', pendingTag: true };
  }
  return { mood: 'neutral', cleanText: trimmed, pendingTag: false };
}

function isPrefixOf(str: string, target: string): boolean {
  return str.length > 0 && str.length < target.length && target.startsWith(str);
}

function stripTrailingTagPrefix(text: string, closeTag: string): string {
  const maxCheck = Math.min(text.length, closeTag.length - 1);
  for (let len = maxCheck; len >= 1; len--) {
    if (text.endsWith(closeTag.slice(0, len))) {
      return text.slice(0, text.length - len);
    }
  }
  return text;
}

export function splitInlineThoughts(raw: string): { inlineThought: string; spoken: string } {
  const trimmed = raw.trimStart();

  // Buffer partial opening tags during streaming so "<thought" never flashes in the speech bubble!
  if (isPrefixOf(trimmed, '<thought>') || isPrefixOf(trimmed, '<|channel>thought')) {
    return { inlineThought: '', spoken: '' };
  }

  // Handle <thought>...</thought> (used in fast Seal Thoughts mode)
  const startIdx = trimmed.indexOf('<thought>');
  if (startIdx !== -1) {
    const closeIdx = trimmed.indexOf('</thought>', startIdx + 9);
    if (closeIdx !== -1) {
      return {
        inlineThought: trimmed.slice(startIdx + 9, closeIdx).trim(),
        spoken: trimmed.slice(closeIdx + 10).trimStart(),
      };
    }
    const partialThought = stripTrailingTagPrefix(trimmed.slice(startIdx + 9), '</thought>');
    return {
      inlineThought: partialThought.trim(),
      spoken: '',
    };
  }

  // Handle fallback raw Gemma 4 <|channel>thought ... <channel|> tokens if ever unfiltered
  const chMatch = trimmed.match(/^<\|channel>thought\n?([\s\S]*?)<channel\|>([\s\S]*)$/);
  if (chMatch) {
    return { inlineThought: chMatch[1].trim(), spoken: chMatch[2].trimStart() };
  }
  if (trimmed.startsWith('<|channel>thought')) {
    const partial = stripTrailingTagPrefix(trimmed.replace(/^<\|channel>thought\n?/, ''), '<channel|>');
    return { inlineThought: partial.trim(), spoken: '' };
  }
  return { inlineThought: '', spoken: trimmed };
}

export interface StreamHandlers {
  onThoughtDelta: (fullThoughts: string) => void;
  onContentDelta: (cleanContent: string, mood: YukiMood) => void;
  onDone: (turn: ChatTurn) => void;
  onError: (errMsg: string) => void;
}

export class YukiChatSession {
  public history: ChatTurn[] = [];
  public thinkingMode: ThinkingMode = 'off';
  public modelName = 'yuki-gemma4';
  public serverAvailable: boolean | null = null;

  private lastContextPos: THREE.Vector3 | null = null;
  private contextDirty = true;
  private syncedSealLineCounts = new Map<string, number>();
  private activeAbort: AbortController | null = null;

  public markNewDialogue(): void {
    this.contextDirty = true;
  }

  public clearMemory(): void {
    this.abort();
    this.history = [];
    this.lastContextPos = null;
    this.contextDirty = true;
    this.syncedSealLineCounts.clear();
  }

  public markContextDirty(): void {
    this.contextDirty = true;
    this.lastContextPos = null;
  }

  public abort(): void {
    if (this.activeAbort) {
      this.activeAbort.abort();
      this.activeAbort = null;
    }
  }

  public async checkHealth(): Promise<{ ok: boolean; model?: string }> {
    try {
      const resp = await fetch('/api/llm/models', { signal: AbortSignal.timeout(3500) });
      if (!resp.ok) {
        this.serverAvailable = false;
        return { ok: false };
      }
      const data = (await resp.json()) as { data?: Array<{ id: string }> };
      const firstId = data.data?.[0]?.id;
      if (firstId) this.modelName = firstId;
      this.serverAvailable = true;
      return { ok: true, model: this.modelName };
    } catch {
      this.serverAvailable = false;
      return { ok: false };
    }
  }

  private collectUnsyncedSealDialogueNote(sealMemories?: OtherSealMemory[]): {
    note: string;
    nextCounts: Array<[string, number]>;
  } {
    if (!sealMemories || sealMemories.length === 0) return { note: '', nextCounts: [] };
    const blocks: string[] = [];
    const nextCounts: Array<[string, number]> = [];

    for (const mem of sealMemories) {
      if (mem.lines.length === 0) {
        nextCounts.push([mem.sealId, 0]);
        continue;
      }
      const prevCount = this.syncedSealLineCounts.get(mem.sealId) ?? 0;
      const startIdx = mem.lines.length < prevCount ? 0 : prevCount;
      const newLines = mem.lines.slice(startIdx);
      nextCounts.push([mem.sealId, mem.lines.length]);
      if (newLines.length === 0) continue;

      // Cap any single sync block to the most recent 18 lines to keep context crisp
      const clipped = newLines.length > 18 ? newLines.slice(newLines.length - 18) : newLines;
      const formatted = clipped.map((ln) => {
        if (ln.speaker === 'yuki_to_npc') {
          return `- You (Yuki) said to ${mem.sealName}: "${ln.text}"`;
        }
        if (ln.speaker === 'player_to_yuki') {
          return `- Player chatted privately with you (unheard by ${mem.sealName}): "${ln.text}"`;
        }
        if (ln.speaker === 'yuki') {
          return `- You (Yuki) replied privately to the player: "${ln.text}"`;
        }
        return `- ${ln.speakerName} said to you: "${ln.text}"`;
      });
      blocks.push(`[Recent conversation you had with ${mem.sealName}]:\n${formatted.join('\n')}`);
    }

    return { note: blocks.join('\n\n'), nextCounts };
  }

  public async sendMessage(
    userText: string,
    yukiPos: THREE.Vector3,
    yukiForward: THREE.Vector3,
    wildlifeSummary: string,
    recentEvent: string | undefined,
    handlers: StreamHandlers,
    otherSeals?: OtherSealLocation[],
    sealMemories?: OtherSealMemory[],
    customSceneContext?: string
  ): Promise<void> {
    this.abort();
    const controller = new AbortController();
    this.activeAbort = controller;

    // Inject spatial context on dialogue start OR if Yuki moved significantly since last context injection,
    // plus any new conversations Yuki had with other seals (e.g. Otto!) so she remembers them seamlessly!
    const movedFar = !this.lastContextPos || this.lastContextPos.distanceTo(yukiPos) > 8.0;
    const prefixBlocks: string[] = [];

    if (customSceneContext) {
      prefixBlocks.push(customSceneContext);
      this.lastContextPos = yukiPos.clone();
      this.contextDirty = false;
    } else if (this.contextDirty || movedFar) {
      prefixBlocks.push(buildSpatialWorldContext(yukiPos, yukiForward, wildlifeSummary, recentEvent, otherSeals, 'Yuki'));
      this.lastContextPos = yukiPos.clone();
      this.contextDirty = false;
    }

    const { note: sealConvNote, nextCounts } = this.collectUnsyncedSealDialogueNote(sealMemories);
    if (sealConvNote) {
      prefixBlocks.push(sealConvNote);
    }

    const llmUserContent =
      prefixBlocks.length > 0 ? `${prefixBlocks.join('\n\n')}\n\nPlayer says: ${userText}` : userText;

    // Advance synced counts only after we prepare the turn (rolled back on network failure below!)
    const prevCountsSnapshot = new Map(this.syncedSealLineCounts);
    for (const [id, count] of nextCounts) {
      this.syncedSealLineCounts.set(id, count);
    }

    const userTurn: ChatTurn = {
      role: 'user',
      displayText: userText,
      llmContent: llmUserContent,
    };
    this.history.push(userTurn);

    // Keep persistent multi-dialog memory up to last 24 messages (12 exchanges) so context stays snappy & rich
    if (this.history.length > 24) {
      this.history = this.history.slice(this.history.length - 24);
    }

    const messages = [
      { role: 'system', content: buildSystemPrompt(this.thinkingMode) },
      ...this.history.map((t) => ({ role: t.role, content: t.llmContent })),
    ];

    const useNativeDeepThinking = this.thinkingMode === 'deep';

    try {
      const resp = await fetch('/api/llm/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          model: this.modelName,
          messages,
          stream: true,
          temperature: 0.82,
          top_p: 0.92,
          max_tokens: useNativeDeepThinking ? 2048 : 1024,
          chat_template_kwargs: {
            enable_thinking: useNativeDeepThinking,
          },
        }),
      });

      if (!resp.ok || !resp.body) {
        const errText = await resp.text().catch(() => `HTTP ${resp.status}`);
        throw new Error(errText || `Server returned ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let nativeThoughts = '';
      let inlineThoughts = '';
      let rawContent = '';
      let mood: YukiMood = 'neutral';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const lines = buffer.split('\n');
        buffer = lines.pop() ?? '';

        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line.startsWith('data:')) continue;
          const payload = line.slice(5).trim();
          if (payload === '[DONE]') continue;

          try {
            const parsed = JSON.parse(payload) as {
              choices?: Array<{
                delta?: {
                  content?: string | null;
                  reasoning_content?: string | null;
                  reasoning?: string | null;
                };
              }>;
            };
            const delta = parsed.choices?.[0]?.delta;
            if (!delta) continue;

            const rChunk = delta.reasoning_content ?? delta.reasoning ?? '';
            if (rChunk) {
              nativeThoughts += rChunk;
              handlers.onThoughtDelta(nativeThoughts);
            }

            if (delta.content) {
              rawContent += delta.content;
              const { inlineThought, spoken } = splitInlineThoughts(rawContent);
              if (inlineThought) {
                inlineThoughts = inlineThought;
                handlers.onThoughtDelta(nativeThoughts ? `${nativeThoughts}\n\n${inlineThoughts}` : inlineThoughts);
              }
              if (spoken) {
                const extracted = extractMoodTag(spoken);
                if (!extracted.pendingTag && extracted.cleanText) {
                  mood = extracted.mood;
                  handlers.onContentDelta(extracted.cleanText, mood);
                }
              }
            }
          } catch {
            // Ignore partial JSON frames
          }
        }
      }

      const { inlineThought, spoken } = splitInlineThoughts(rawContent.trim());
      if (inlineThought) inlineThoughts = inlineThought;
      const combinedThoughts = [nativeThoughts.trim(), inlineThoughts.trim()].filter(Boolean).join('\n\n');
      const extracted = extractMoodTag(spoken.trim());
      mood = extracted.mood;
      const cleanText = extracted.cleanText || '*blinks happily and wiggles flippers!*';

      const assistantTurn: ChatTurn = {
        role: 'assistant',
        displayText: cleanText,
        llmContent: cleanText,
        thoughts: combinedThoughts || undefined,
        mood,
      };
      this.history.push(assistantTurn);
      this.activeAbort = null;
      handlers.onDone(assistantTurn);
    } catch (err) {
      this.activeAbort = null;
      if ((err as Error).name === 'AbortError') return;
      // Remove unanswered user turn & restore synced seal counts on failure so retrying is clean
      if (this.history[this.history.length - 1] === userTurn) {
        this.history.pop();
      }
      this.syncedSealLineCounts = prevCountsSnapshot;
      handlers.onError(
        err instanceof Error
          ? err.message
          : 'Could not reach local vLLM server on port 8000.'
      );
    }
  }
}
