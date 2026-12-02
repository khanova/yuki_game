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

export interface RelayEntry {
  speaker: 'player_whisper' | 'yuki' | 'npc';
  speakerName: string;
  text: string;
  thoughts?: string;
  mood?: YukiMood;
}

export interface RelayStreamHandlers {
  onYukiStart: () => void;
  onYukiThoughtDelta: (thoughts: string) => void;
  onYukiDelta: (cleanText: string, mood: YukiMood) => void;
  onYukiDone: (entry: RelayEntry) => void;
  onNpcStart: () => void;
  onNpcDelta: (cleanText: string, mood: YukiMood) => void;
  onNpcDone: (entry: RelayEntry) => void;
  onError: (errMsg: string) => void;
}

export interface RelayCharacterTheme {
  /** Character-specific CSS theme class added alongside `.relay-mode` (e.g. `relay-theme-otto`, `relay-theme-spark`). */
  panelClass: string;
  /** Header avatar emblem emoji. */
  avatarEmoji: string;
  /** Message bubble speaker icon for this character. */
  npcIcon: string;
  /** Header display title (e.g. `Yuki & Otto (Seehund)`, `Yuki & DGX Spark`). */
  panelTitle: string;
  /** Speaker label when Yuki speaks to this character (e.g. `Yuki (to Otto)`). */
  yukiSpeakerLabel: string;
  /** Speaker label on this character's bubbles (e.g. `Otto (Seehund)`, `DGX Spark`). */
  npcSpeakerLabel: string;
  /** Short friendly name used in prompts & streaming button (e.g. `Otto`, `Spark`). */
  shortName: string;
  /** Whisper input placeholder text. */
  placeholder: string;
  /** Waiting indicator text while character prepares a reply. */
  npcWaitingLabel: string;
  /** Submit button label during Stage 2 streaming (e.g. `Otto...`, `Spark...`). */
  npcStreamingBtnLabel: string;
}

export interface RelayCharacterConfig {
  id: string;
  memoryLabel: string;
  theme: RelayCharacterTheme;
  openingGreeting: string;
  openingYukiContextLine: string;
  openingNpcScenePrompt: string;
  npcReplyToYukiPrefix: string;
  npcSubjectName: string;
  yukiRecentEvent?: string;
  npcRecentEvent?: string;
  buildYukiSystemPrompt: (thinkingMode: ThinkingMode) => string;
  npcSystemPrompt: string;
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
 * Shared two-stage whisper-relay conversation engine used consistently across ALL world characters
 * (Otto der Seehund, DGX Spark, and any future characters we add!):
 *   1. Player whispers a cue to Yuki (strictly private — the other character NEVER hears it!).
 *   2. Stage 1: Yuki speaks directly to the character in 1st person matching the cue's language.
 *   3. Stage 2: The character hears ONLY Yuki's spoken line and replies directly to Yuki.
 *   4. Spoken dialogue syncs cleanly into Yuki's cross-character memory (`getMemoryRecord()`).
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
    this.entries.push({
      speaker: 'npc',
      speakerName: this.config.theme.npcSpeakerLabel,
      text: this.config.openingGreeting,
      mood: 'happy',
    });
    this.npcHistory.push({ role: 'assistant', content: this.config.openingGreeting });
    this.yukiHistory.push({
      role: 'user',
      content: `${this.config.openingYukiContextLine}: "${this.config.openingGreeting}"`,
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
        max_tokens: useNativeDeepThinking ? 1600 : (this.config.maxTokens ?? 832),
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

  public async sendWhisperToYuki(
    whisperText: string,
    thinkingMode: ThinkingMode,
    ctx: RelayTurnContext,
    handlers: RelayStreamHandlers
  ): Promise<void> {
    this.abort();
    this.ensureOpeningGreeting();

    const controller = new AbortController();
    this.activeAbort = controller;

    const whisperEntry: RelayEntry = {
      speaker: 'player_whisper',
      speakerName: 'You whispered to Yuki',
      text: whisperText,
    };
    this.entries.push(whisperEntry);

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

    const shortName = this.config.theme.shortName;
    const yukiUserPrompt = `${yukiScenePrefix}[Intent cue for what YOU say directly to ${shortName} — speak in first person as Yuki, NEVER mention a friend/human, and match the language of this cue]: "${whisperText}"`;

    const yukiMessages: RawMessage[] = [
      { role: 'system', content: this.config.buildYukiSystemPrompt(thinkingMode) },
    ];
    for (const m of this.yukiHistory) {
      this.appendAlternating(yukiMessages, m.role, m.content);
    }
    this.appendAlternating(yukiMessages, 'user', yukiUserPrompt);

    const useDeepForYuki = thinkingMode === 'deep';

    try {
      // === STAGE 1: YUKI SPEAKS DIRECTLY TO THE CHARACTER IN HER OWN FIRST-PERSON WORDS ===
      handlers.onYukiStart();
      const yukiRes = await this.streamChatCompletion(
        yukiMessages,
        useDeepForYuki,
        controller.signal,
        '*wiggles flippers happily!*',
        handlers.onYukiThoughtDelta,
        handlers.onYukiDelta
      );

      const yukiEntry: RelayEntry = {
        speaker: 'yuki',
        speakerName: this.config.theme.yukiSpeakerLabel,
        text: yukiRes.text,
        thoughts: yukiRes.thoughts || undefined,
        mood: yukiRes.mood,
      };
      this.entries.push(yukiEntry);
      this.yukiHistory.push({ role: 'user', content: yukiUserPrompt });
      this.yukiHistory.push({ role: 'assistant', content: yukiRes.text });
      if (this.yukiHistory.length > 20) {
        this.yukiHistory = this.yukiHistory.slice(this.yukiHistory.length - 20);
      }
      handlers.onYukiDone(yukiEntry);

      if (controller.signal.aborted) return;

      // === STAGE 2: CHARACTER HEARS ONLY WHAT YUKI ACTUALLY SAID & REPLIES DIRECTLY TO YUKI ===
      handlers.onNpcStart();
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
      const npcInput = `${npcScenePrefix}[Yuki speaks to you]: "${yukiRes.text}"`;

      const npcMessages: RawMessage[] = [{ role: 'system', content: this.config.npcSystemPrompt }];
      if (this.npcHistory.length > 0 && this.npcHistory[0].role === 'assistant') {
        npcMessages.push({ role: 'user', content: this.config.openingNpcScenePrompt });
      }
      for (const m of this.npcHistory) {
        this.appendAlternating(npcMessages, m.role, m.content);
      }
      this.appendAlternating(npcMessages, 'user', npcInput);

      const npcRes = await this.streamChatCompletion(
        npcMessages,
        false, // Keep partner replies snappy right after Yuki finishes speaking
        controller.signal,
        this.config.fallbackNpcReply,
        () => {
          // Partner's internal thinking stays private during relay
        },
        handlers.onNpcDelta
      );

      const npcEntry: RelayEntry = {
        speaker: 'npc',
        speakerName: this.config.theme.npcSpeakerLabel,
        text: npcRes.text,
        mood: npcRes.mood,
      };
      this.entries.push(npcEntry);
      this.npcHistory.push({ role: 'user', content: npcInput });
      this.npcHistory.push({ role: 'assistant', content: npcRes.text });
      if (this.npcHistory.length > 20) {
        this.npcHistory = this.npcHistory.slice(this.npcHistory.length - 20);
      }

      // Feed the character's reply back into Yuki's ears so she remembers it on the next turn!
      this.yukiHistory.push({
        role: 'user',
        content: `${this.config.npcReplyToYukiPrefix}: "${npcRes.text}"`,
      });

      this.activeAbort = null;
      handlers.onNpcDone(npcEntry);
    } catch (err) {
      this.activeAbort = null;
      if ((err as Error).name === 'AbortError') return;
      handlers.onError(
        `Could not reach local Gemma 4 server on :8042 (${(err as Error).message}). Make sure scripts/start_vllm.sh is running!`
      );
    }
  }
}
