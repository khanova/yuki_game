import * as THREE from 'three';
import {
  OtherSealLocation,
  OtherSealMemory,
  ThinkingMode,
  YukiMood,
  buildSpatialWorldContext,
  extractMoodTag,
  splitInlineThoughts,
} from './yukiChat';

export type RelayTarget = 'npc' | 'yuki';

export interface RelayEntry {
  speaker: 'yuki_to_npc' | 'player_to_yuki' | 'yuki' | 'npc';
  speakerName: string;
  text: string;
  thoughts?: string;
  mood?: YukiMood;
}

export interface RelayStreamHandlers {
  onStart: (target: RelayTarget) => void;
  onThoughtDelta: (target: RelayTarget, thoughts: string) => void;
  onDelta: (target: RelayTarget, cleanText: string, mood: YukiMood) => void;
  onDone: (target: RelayTarget, entry: RelayEntry) => void;
  onError: (errMsg: string) => void;
}

export interface RelayCharacterTheme {
  /** Character-specific CSS theme class added alongside `.relay-mode` (e.g. `relay-theme-otto`, `relay-theme-spark`). */
  panelClass: string;
  /** Header avatar emblem emoji. */
  avatarEmoji: string;
  /** Message bubble & recipient pill icon for this character. */
  npcIcon: string;
  /** Header display title (e.g. `Yuki & Otto (Seehund)`, `Yuki & DGX Spark`). */
  panelTitle: string;
  /** Speaker label when Yuki speaks directly to this character (e.g. `Yuki (to Otto)`). */
  yukiToNpcLabel: string;
  /** Speaker label on this character's bubbles (e.g. `Otto (Seehund)`, `DGX Spark`). */
  npcSpeakerLabel: string;
  /** Short friendly name used on recipient pill & prompts (e.g. `Otto`, `Spark`). */
  shortName: string;
  /** Input placeholder when speaking as Yuki directly to this character. */
  npcPlaceholder: string;
  /** Input placeholder when toggled to chat directly with Yuki inside this dialog. */
  yukiPlaceholder: string;
  /** Waiting indicator text while this character thinks/responds. */
  npcWaitingLabel: string;
  /** Submit button label while this character is streaming (e.g. `Otto...`, `Spark...`). */
  npcStreamingBtnLabel: string;
  /** Header title for the thoughts box when this character thinks. */
  npcThoughtsTitle: string;
}

export interface RelayCharacterConfig {
  id: string;
  memoryLabel: string;
  theme: RelayCharacterTheme;
  openingGreeting: string | (() => string);
  openingYukiContextLine: string;
  openingNpcScenePrompt: string;
  npcSubjectName: string;
  yukiRecentEvent?: string;
  npcRecentEvent?: string;
  buildYukiSideChatSystemPrompt: (thinkingMode: ThinkingMode) => string;
  buildNpcSystemPrompt: (thinkingMode: ThinkingMode) => string;
  fallbackNpcReply: string;
  temperature?: number;
  maxTokens?: number;
}

export interface RelayTurnContext {
  yukiPos: THREE.Vector3;
  yukiForward: THREE.Vector3;
  yukiWildlifeSummary: string;
  yukiOtherCharacters: OtherSealLocation[];
  npcPos: THREE.Vector3;
  npcForward: THREE.Vector3;
  npcWildlifeSummary: string;
  npcOtherCharacters: OtherSealLocation[];
}

interface RawMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

/**
 * Shared character-dialog engine used consistently across ALL world characters
 * (Otto der Seehund, DGX Spark, and any future characters we add!):
 *
 * - Default (`target = 'npc'`): Player types Yuki's line directly to Otto / DGX Spark
 *   (`Yuki (to Otto)` -> `Otto (Seehund)`), skipping any redundant AI repetition step!
 *   Otto / Spark hears Yuki speaking directly and replies directly to Yuki.
 * - Side-chat toggle (`target = 'yuki'`): Player can switch right inside the same dialog
 *   to chat directly with Yuki (`You (to Yuki)` -> `Yuki`, unheard by Otto/Spark!), and
 *   Yuki already remembers everything she just discussed with the character.
 * - Cross-chat memory: `getMemoryRecord()` syncs everything into Yuki's solo chat (`T`) too!
 */
export class WhisperRelaySession {
  public readonly config: RelayCharacterConfig;
  public entries: RelayEntry[] = [];
  public modelName = 'yuki-gemma4';
  public hasMet = false;

  private yukiHistory: Array<{ role: 'user' | 'assistant'; content: string }> = [];
  private npcHistory: Array<{ role: 'user' | 'assistant'; content: string }> = [];
  private activeAbort: AbortController | null = null;
  private yukiContextDirty = true;
  private npcContextDirty = true;

  constructor(config: RelayCharacterConfig) {
    this.config = config;
  }

  public get id(): string {
    return this.config.id;
  }

  public get theme(): RelayCharacterTheme {
    return this.config.theme;
  }

  public getMemoryRecord(): OtherSealMemory {
    return {
      sealId: this.config.id,
      sealName: this.config.memoryLabel,
      lines: this.hasMet
        ? this.entries.map((e) => ({
            speaker: e.speaker,
            speakerName: e.speakerName,
            text: e.text,
          }))
        : [],
    };
  }

  public ensureOpeningGreeting(): void {
    if (this.entries.length > 0) return;
    const greeting =
      typeof this.config.openingGreeting === 'function'
        ? this.config.openingGreeting()
        : this.config.openingGreeting;
    this.entries.push({
      speaker: 'npc',
      speakerName: this.config.theme.npcSpeakerLabel,
      text: greeting,
      mood: 'happy',
    });
    this.npcHistory.push({ role: 'assistant', content: greeting });
    this.yukiHistory.push({
      role: 'user',
      content: `${this.config.openingYukiContextLine}: "${greeting}"`,
    });
  }

  /**
   * Append a live NPC announcement mid-session (e.g. DGX Spark handing over synthesized
   * ML-KEM-1024 lattice keys after Yuki returns from inspecting the sealed wormhole cave!).
   */
  public pushNpcAnnouncement(text: string): void {
    this.ensureOpeningGreeting();
    this.entries.push({
      speaker: 'npc',
      speakerName: this.config.theme.npcSpeakerLabel,
      text,
      mood: 'excited',
    });
    this.npcHistory.push({ role: 'assistant', content: text });
    this.yukiHistory.push({
      role: 'user',
      content: `[${this.config.theme.shortName} excitedly tells you]: "${text}"`,
    });
  }

  public markNewEncounter(): void {
    this.hasMet = true;
    this.yukiContextDirty = true;
    this.npcContextDirty = true;
    this.ensureOpeningGreeting();
  }

  public clearMemory(): void {
    this.abort();
    this.entries = [];
    this.yukiHistory = [];
    this.npcHistory = [];
    this.yukiContextDirty = true;
    this.npcContextDirty = true;
    this.ensureOpeningGreeting();
  }

  public abort(): void {
    if (this.activeAbort) {
      this.activeAbort.abort();
      this.activeAbort = null;
    }
  }

  private appendAlternating(messages: RawMessage[], role: 'user' | 'assistant', content: string): void {
    if (messages.length > 1 && messages[messages.length - 1].role === role) {
      messages[messages.length - 1].content += `\n\n${content}`;
    } else {
      messages.push({ role, content });
    }
  }

  private async streamChatCompletion(
    messages: RawMessage[],
    useNativeDeepThinking: boolean,
    signal: AbortSignal,
    fallbackText: string,
    onThoughtDelta: (fullThoughts: string) => void,
    onContentDelta: (cleanText: string, mood: YukiMood) => void
  ): Promise<{ text: string; thoughts: string; mood: YukiMood }> {
    const resp = await fetch('/api/llm/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal,
      body: JSON.stringify({
        model: this.modelName,
        messages,
        stream: true,
        temperature: this.config.temperature ?? 0.84,
        top_p: 0.92,
        max_tokens: useNativeDeepThinking ? 1600 : (this.config.maxTokens ?? 896),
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
            onThoughtDelta(nativeThoughts);
          }

          if (delta.content) {
            rawContent += delta.content;
            const { inlineThought, spoken } = splitInlineThoughts(rawContent);
            if (inlineThought) {
              inlineThoughts = inlineThought;
              onThoughtDelta(nativeThoughts ? `${nativeThoughts}\n\n${inlineThoughts}` : inlineThoughts);
            }
            if (spoken) {
              const extracted = extractMoodTag(spoken);
              if (!extracted.pendingTag && extracted.cleanText) {
                mood = extracted.mood;
                onContentDelta(extracted.cleanText, mood);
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
    const cleanText = extracted.cleanText || fallbackText;

    return { text: cleanText, thoughts: combinedThoughts, mood };
  }

  /**
   * Send either:
   * - `target = 'npc'`: Yuki speaks `text` directly to Otto / DGX Spark (zero repetition!), and the character replies to Yuki.
   * - `target = 'yuki'`: Player chats directly with Yuki inside the encounter (unheard by Otto / Spark!).
   */
  public async sendMessage(
    target: RelayTarget,
    text: string,
    thinkingMode: ThinkingMode,
    ctx: RelayTurnContext,
    handlers: RelayStreamHandlers
  ): Promise<void> {
    this.abort();
    this.ensureOpeningGreeting();

    const controller = new AbortController();
    this.activeAbort = controller;
    const useNativeDeep = thinkingMode === 'deep';

    if (target === 'npc') {
      // === YUKI SPEAKS DIRECTLY TO OTTO / DGX SPARK (NO REDUNDANT REPETITION STEP!) ===
      const yukiLineEntry: RelayEntry = {
        speaker: 'yuki_to_npc',
        speakerName: this.config.theme.yukiToNpcLabel,
        text,
      };
      this.entries.push(yukiLineEntry);

      let npcScenePrefix = '';
      if (this.npcContextDirty) {
        npcScenePrefix = `${buildSpatialWorldContext(
          ctx.npcPos,
          ctx.npcForward,
          ctx.npcWildlifeSummary,
          this.config.npcRecentEvent,
          ctx.npcOtherCharacters,
          this.config.npcSubjectName
        )}\n\n`;
        this.npcContextDirty = false;
      }

      const npcInput = `${npcScenePrefix}[Yuki speaks to you]: "${text}"`;
      const npcMessages: RawMessage[] = [
        { role: 'system', content: this.config.buildNpcSystemPrompt(thinkingMode) },
      ];
      if (this.npcHistory.length > 0 && this.npcHistory[0].role === 'assistant') {
        npcMessages.push({ role: 'user', content: this.config.openingNpcScenePrompt });
      }
      for (const m of this.npcHistory) {
        this.appendAlternating(npcMessages, m.role, m.content);
      }
      this.appendAlternating(npcMessages, 'user', npcInput);

      try {
        handlers.onStart('npc');
        const npcRes = await this.streamChatCompletion(
          npcMessages,
          useNativeDeep,
          controller.signal,
          this.config.fallbackNpcReply,
          (th) => handlers.onThoughtDelta('npc', th),
          (clean, mood) => handlers.onDelta('npc', clean, mood)
        );

        const npcEntry: RelayEntry = {
          speaker: 'npc',
          speakerName: this.config.theme.npcSpeakerLabel,
          text: npcRes.text,
          thoughts: npcRes.thoughts || undefined,
          mood: npcRes.mood,
        };
        this.entries.push(npcEntry);
        this.npcHistory.push({ role: 'user', content: npcInput });
        this.npcHistory.push({ role: 'assistant', content: npcRes.text });
        if (this.npcHistory.length > 20) {
          this.npcHistory = this.npcHistory.slice(this.npcHistory.length - 20);
        }

        // Keep Yuki's own conversation memory synced with what she said & what Otto/Spark replied!
        this.yukiHistory.push({
          role: 'user',
          content: `[You (Yuki) just said to ${this.config.theme.shortName}]: "${text}"\n[${this.config.theme.shortName} replied to you]: "${npcRes.text}"`,
        });
        if (this.yukiHistory.length > 24) {
          this.yukiHistory = this.yukiHistory.slice(this.yukiHistory.length - 24);
        }

        this.activeAbort = null;
        handlers.onDone('npc', npcEntry);
      } catch (err) {
        this.activeAbort = null;
        if ((err as Error).name === 'AbortError') return;
        handlers.onError(
          `Could not reach local Gemma 4 server on :8042 (${(err as Error).message}). Make sure scripts/start_vllm.sh is running!`
        );
      }
      return;
    }

    // === PLAYER CHATS DIRECTLY WITH YUKI RIGHT INSIDE THE ENCOUNTER (UNHEARD BY OTTO / SPARK!) ===
    const playerToYukiEntry: RelayEntry = {
      speaker: 'player_to_yuki',
      speakerName: 'You (to Yuki)',
      text,
    };
    this.entries.push(playerToYukiEntry);

    let yukiScenePrefix = '';
    if (this.yukiContextDirty) {
      yukiScenePrefix = `${buildSpatialWorldContext(
        ctx.yukiPos,
        ctx.yukiForward,
        ctx.yukiWildlifeSummary,
        this.config.yukiRecentEvent,
        ctx.yukiOtherCharacters,
        'Yuki'
      )}\n\n`;
      this.yukiContextDirty = false;
    }

    const yukiInput = `${yukiScenePrefix}[The player chats privately with you (unheard by ${this.config.theme.shortName})]: "${text}"`;
    const yukiMessages: RawMessage[] = [
      { role: 'system', content: this.config.buildYukiSideChatSystemPrompt(thinkingMode) },
    ];
    for (const m of this.yukiHistory) {
      this.appendAlternating(yukiMessages, m.role, m.content);
    }
    this.appendAlternating(yukiMessages, 'user', yukiInput);

    try {
      handlers.onStart('yuki');
      const yukiRes = await this.streamChatCompletion(
        yukiMessages,
        useNativeDeep,
        controller.signal,
        '*wiggles flippers happily!*',
        (th) => handlers.onThoughtDelta('yuki', th),
        (clean, mood) => handlers.onDelta('yuki', clean, mood)
      );

      const yukiEntry: RelayEntry = {
        speaker: 'yuki',
        speakerName: 'Yuki',
        text: yukiRes.text,
        thoughts: yukiRes.thoughts || undefined,
        mood: yukiRes.mood,
      };
      this.entries.push(yukiEntry);
      this.yukiHistory.push({ role: 'user', content: yukiInput });
      this.yukiHistory.push({ role: 'assistant', content: yukiRes.text });
      if (this.yukiHistory.length > 24) {
        this.yukiHistory = this.yukiHistory.slice(this.yukiHistory.length - 24);
      }

      this.activeAbort = null;
      handlers.onDone('yuki', yukiEntry);
    } catch (err) {
      this.activeAbort = null;
      if ((err as Error).name === 'AbortError') return;
      handlers.onError(
        `Could not reach local Gemma 4 server on :8042 (${(err as Error).message}). Make sure scripts/start_vllm.sh is running!`
      );
    }
  }
}
