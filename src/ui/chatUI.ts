import { ChatTurn, YukiChatSession, YukiMood } from '../chat/yukiChat';
import { RelayEntry, RelayTarget, WhisperRelaySession } from '../chat/whisperRelay';

export type ChatUIMode = 'solo' | 'relay';

export interface ChatUICallbacks {
  onOpenSolo: () => void;
  onOpenRelay: (session: WhisperRelaySession) => void;
  onClose: (mode: ChatUIMode, relaySession: WhisperRelaySession | null) => void;
  onSendSoloMessage: (text: string) => void;
  onSendRelayMessage: (session: WhisperRelaySession, target: RelayTarget, text: string) => void;
  onResetMemory: (mode: ChatUIMode, relaySession: WhisperRelaySession | null) => void;
}

export class YukiChatUI {
  private container: HTMLElement;
  private panel!: HTMLElement;
  private avatarEl!: HTMLElement;
  private nameEl!: HTMLElement;
  private statusDot!: HTMLElement;
  private statusLabel!: HTMLElement;
  private thinkToggleBtn!: HTMLButtonElement;
  private historyToggleBtn!: HTMLButtonElement;
  private historyDrawer!: HTMLElement;
  private thoughtsBox!: HTMLElement;
  private thoughtsTitleEl!: HTMLElement;
  private thoughtsBody!: HTMLElement;
  private speechBox!: HTMLElement;
  private speakerText!: HTMLElement;
  private relayFeed!: HTMLElement;
  private inputForm!: HTMLFormElement;
  private targetToggleEl!: HTMLElement;
  private targetNpcBtn!: HTMLButtonElement;
  private targetYukiBtn!: HTMLButtonElement;
  private inputEl!: HTMLInputElement;
  private sendBtn!: HTMLButtonElement;

  private isOpen = false;
  private mode: ChatUIMode = 'solo';
  private isStreaming = false;
  private showHistory = false;
  private thoughtsCollapsed = false;

  // Active multi-character conversation session & current addressee ('npc' by default, or 'yuki' for side-chat!)
  private activeRelay: WhisperRelaySession | null = null;
  private activeRelayThemeClass: string | null = null;
  private activeTarget: RelayTarget = 'npc';
  private liveDraft: { speaker: 'yuki' | 'npc'; speakerName: string; text: string } | null = null;

  private session: YukiChatSession;
  private callbacks: ChatUICallbacks;

  constructor(hudRoot: HTMLElement, session: YukiChatSession, callbacks: ChatUICallbacks) {
    this.session = session;
    this.callbacks = callbacks;
    this.container = document.createElement('div');
    this.container.className = 'yuki-chat-wrapper';
    hudRoot.appendChild(this.container);
    this.buildDOM();
  }

  private buildDOM(): void {
    this.container.innerHTML = `
      <div class="yuki-chat-panel" id="yuki-chat-panel" aria-hidden="true">
        <div class="chat-header">
          <div class="chat-identity">
            <span class="chat-avatar" id="chat-avatar">🦭</span>
            <div>
              <div class="chat-name" id="chat-name">Yuki the Seal</div>
              <div class="chat-status">
                <span class="status-dot" id="chat-status-dot"></span>
                <span id="chat-status-label">Connecting to local Gemma 4...</span>
              </div>
            </div>
          </div>

          <div class="chat-header-actions">
            <button class="chat-mini-btn" id="chat-think-toggle" title="Cycle thoughts: Off (fastest) -> Quick (short character thoughts) -> Deep (native Gemma 4 reasoning)">
              💭 Thoughts: Off
            </button>
            <button class="chat-mini-btn" id="chat-history-toggle" title="Show previous messages">
              📜 History
            </button>
            <button class="chat-mini-btn" id="chat-reset-btn" title="Start a fresh conversation">
              ↺ Reset
            </button>
            <button class="chat-close-btn" id="chat-close-btn" title="Return to swimming (Esc)">
              ✕ Back to Ocean
            </button>
          </div>
        </div>

        <div class="chat-history-drawer" id="chat-history-drawer"></div>

        <div class="chat-thoughts-box hidden" id="chat-thoughts-box">
          <button class="thoughts-header" id="thoughts-collapse-btn" type="button">
            <span id="thoughts-title">💭 Yuki's Seal Thoughts</span>
            <span class="thoughts-chevron" id="thoughts-chevron">▾</span>
          </button>
          <div class="thoughts-body" id="chat-thoughts-body"></div>
        </div>

        <div class="chat-speech-box" id="chat-speech-box">
          <div class="chat-speech-text" id="chat-speech-text">
            Arf! Swim closer — what's on your mind?
          </div>
        </div>

        <div class="encounter-feed hidden" id="encounter-feed"></div>

        <form class="chat-input-form" id="chat-input-form">
          <div class="relay-target-toggle hidden" id="relay-target-toggle" role="group" aria-label="Choose who to talk to">
            <button type="button" class="target-pill active" id="target-npc-btn" title="Talk directly to this character (Tab to switch)">⚓ Otto</button>
            <button type="button" class="target-pill" id="target-yuki-btn" title="Chat privately with Yuki (Tab to switch)">🦭 Yuki</button>
          </div>
          <input
            type="text"
            class="chat-input"
            id="chat-input"
            placeholder="Say something to Yuki... (Enter to send, Esc to swim away)"
            autocomplete="off"
            maxlength="400"
          />
          <button type="submit" class="chat-send-btn" id="chat-send-btn">Send</button>
        </form>
      </div>
    `;

    this.panel = this.container.querySelector('#yuki-chat-panel')!;
    this.avatarEl = this.container.querySelector('#chat-avatar')!;
    this.nameEl = this.container.querySelector('#chat-name')!;
    this.statusDot = this.container.querySelector('#chat-status-dot')!;
    this.statusLabel = this.container.querySelector('#chat-status-label')!;
    this.thinkToggleBtn = this.container.querySelector('#chat-think-toggle')!;
    this.historyToggleBtn = this.container.querySelector('#chat-history-toggle')!;
    this.historyDrawer = this.container.querySelector('#chat-history-drawer')!;
    this.thoughtsBox = this.container.querySelector('#chat-thoughts-box')!;
    this.thoughtsTitleEl = this.container.querySelector('#thoughts-title')!;
    this.thoughtsBody = this.container.querySelector('#chat-thoughts-body')!;
    this.speechBox = this.container.querySelector('#chat-speech-box')!;
    this.speakerText = this.container.querySelector('#chat-speech-text')!;
    this.relayFeed = this.container.querySelector('#encounter-feed')!;
    this.inputForm = this.container.querySelector('#chat-input-form') as HTMLFormElement;
    this.targetToggleEl = this.container.querySelector('#relay-target-toggle')!;
    this.targetNpcBtn = this.container.querySelector('#target-npc-btn')!;
    this.targetYukiBtn = this.container.querySelector('#target-yuki-btn')!;
    this.inputEl = this.container.querySelector('#chat-input')!;
    this.sendBtn = this.container.querySelector('#chat-send-btn')!;

    this.container.querySelector('#chat-close-btn')!.addEventListener('click', () => this.close());

    this.targetNpcBtn.addEventListener('click', () => {
      this.setRelayTarget('npc');
      this.inputEl.focus();
    });
    this.targetYukiBtn.addEventListener('click', () => {
      this.setRelayTarget('yuki');
      this.inputEl.focus();
    });

    this.thinkToggleBtn.addEventListener('click', () => {
      const order = ['off', 'seal', 'deep'] as const;
      const next = order[(order.indexOf(this.session.thinkingMode) + 1) % order.length];
      this.session.thinkingMode = next;
      this.thinkToggleBtn.classList.toggle('active', next !== 'off');
      this.thinkToggleBtn.textContent =
        next === 'seal' ? '💭 Thoughts: Quick' : next === 'deep' ? '🧠 Thoughts: Deep' : '💭 Thoughts: Off';
    });

    this.historyToggleBtn.addEventListener('click', () => {
      if (this.mode !== 'solo') return;
      this.showHistory = !this.showHistory;
      this.historyToggleBtn.classList.toggle('active', this.showHistory);
      this.historyDrawer.classList.toggle('open', this.showHistory);
      if (this.showHistory) {
        this.renderHistory();
        this.historyDrawer.scrollTop = this.historyDrawer.scrollHeight;
      }
    });

    this.container.querySelector('#chat-reset-btn')!.addEventListener('click', () => {
      this.thoughtsBox.classList.add('hidden');
      this.thoughtsBody.textContent = '';
      if (this.mode === 'relay' && this.activeRelay) {
        this.activeRelay.clearMemory();
        this.liveDraft = null;
        this.setStreaming(false);
        this.setRelayTarget('npc');
        this.renderRelayFeed(true);
        this.callbacks.onResetMemory('relay', this.activeRelay);
      } else {
        this.session.clearMemory();
        this.setStreaming(false);
        this.speakerText.textContent = 'Arf! Fresh splash — what shall we talk about?';
        this.renderHistory();
        this.callbacks.onResetMemory('solo', null);
      }
      this.inputEl.focus();
    });

    this.container.querySelector('#thoughts-collapse-btn')!.addEventListener('click', () => {
      this.thoughtsCollapsed = !this.thoughtsCollapsed;
      this.thoughtsBody.style.display = this.thoughtsCollapsed ? 'none' : 'block';
      const chev = this.container.querySelector('#thoughts-chevron')!;
      chev.textContent = this.thoughtsCollapsed ? '▸' : '▾';
    });

    this.inputForm.addEventListener('submit', (e) => {
      e.preventDefault();
      if (this.isStreaming) return;
      const txt = this.inputEl.value.trim();
      if (!txt) return;
      this.inputEl.value = '';
      if (this.mode === 'relay' && this.activeRelay) {
        this.callbacks.onSendRelayMessage(this.activeRelay, this.activeTarget, txt);
      } else {
        this.callbacks.onSendSoloMessage(txt);
      }
    });

    // Escape closes chat; Tab quickly switches addressee between Otto/Spark and Yuki inside character dialogs!
    this.inputEl.addEventListener('keydown', (e) => {
      if (e.code === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        this.close();
      } else if (e.code === 'Tab' && this.mode === 'relay' && !this.isStreaming) {
        e.preventDefault();
        this.setRelayTarget(this.activeTarget === 'npc' ? 'yuki' : 'npc');
      }
    });
  }

  public isChatOpen(): boolean {
    return this.isOpen;
  }

  public refreshRelayFeed(): void {
    if (this.mode === 'relay' && this.activeRelay) {
      this.renderRelayFeed(true);
    }
  }

  public getMode(): ChatUIMode {
    return this.mode;
  }

  public getRelayTarget(): RelayTarget {
    return this.activeTarget;
  }

  public setRelayTarget(target: RelayTarget): void {
    this.activeTarget = target;
    if (this.mode !== 'relay' || !this.activeRelay) return;
    const theme = this.activeRelay.theme;
    const isYuki = target === 'yuki';
    this.targetNpcBtn.classList.toggle('active', !isYuki);
    this.targetYukiBtn.classList.toggle('active', isYuki);
    this.inputForm.classList.toggle('talking-to-yuki', isYuki);
    this.inputEl.placeholder = isYuki ? theme.yukiPlaceholder : theme.npcPlaceholder;
  }

  public setServerStatus(online: boolean, detail?: string): void {
    this.statusDot.classList.toggle('online', online);
    this.statusDot.classList.toggle('offline', !online);
    this.statusLabel.textContent = online
      ? `Gemma 4 NVFP4 • ${detail || 'Ready'}`
      : detail || 'Local vLLM offline (start scripts/start_vllm.sh)';
  }

  private clearRelayThemeClass(): void {
    this.panel.classList.remove('relay-mode');
    this.inputForm.classList.remove('talking-to-yuki');
    if (this.activeRelayThemeClass) {
      this.panel.classList.remove(this.activeRelayThemeClass);
      this.activeRelayThemeClass = null;
    }
  }

  public open(): void {
    if (this.isOpen) return;
    this.mode = 'solo';
    this.activeRelay = null;
    this.isOpen = true;
    this.liveDraft = null;
    this.session.markNewDialogue();

    this.clearRelayThemeClass();
    this.panel.classList.add('open');
    this.panel.setAttribute('aria-hidden', 'false');

    this.avatarEl.textContent = '🦭';
    this.nameEl.textContent = 'Yuki the Seal';
    this.thoughtsTitleEl.textContent = "💭 Yuki's Seal Thoughts";
    this.historyToggleBtn.style.display = '';
    this.speechBox.classList.remove('hidden');
    this.relayFeed.classList.add('hidden');
    this.targetToggleEl.classList.add('hidden');
    this.inputEl.placeholder = 'Say something to Yuki... (Enter to send, Esc to swim away)';
    this.sendBtn.textContent = 'Send';

    const lastAssist = [...this.session.history].reverse().find((t) => t.role === 'assistant');
    if (lastAssist) {
      this.speakerText.textContent = lastAssist.displayText;
      if (lastAssist.thoughts) {
        this.thoughtsBox.classList.remove('hidden');
        this.thoughtsBody.textContent = lastAssist.thoughts;
      } else {
        this.thoughtsBox.classList.add('hidden');
      }
    } else {
      this.speakerText.textContent = 'Arf! *happy flipper wiggle* Hey there! What would you like to chat about?';
      this.thoughtsBox.classList.add('hidden');
    }

    this.renderHistory();
    this.callbacks.onOpenSolo();

    this.session.checkHealth().then((res) => {
      this.setServerStatus(res.ok, res.ok ? 'Local DGX Spark' : 'Starting or offline on :8042');
    });

    window.setTimeout(() => this.inputEl.focus(), 140);
  }

  /**
   * Open the unified character dialog for ANY world character (Otto, DGX Spark, or future characters!):
   * - Defaults directly to talking to the character (no redundant Yuki repeat step!)
   * - Includes a sleek `[Character | Yuki]` recipient toggle pill right next to the input (or press Tab)
   *   so the player can also chat directly with Yuki anytime inside the same dialog!
   */
  public openRelay(relay: WhisperRelaySession): void {
    if (this.isOpen) return;
    this.mode = 'relay';
    this.activeRelay = relay;
    this.isOpen = true;
    this.liveDraft = null;
    relay.markNewEncounter();

    const theme = relay.theme;
    this.clearRelayThemeClass();
    this.panel.classList.add('relay-mode', theme.panelClass, 'open');
    this.activeRelayThemeClass = theme.panelClass;
    this.panel.setAttribute('aria-hidden', 'false');

    this.avatarEl.textContent = theme.avatarEmoji;
    this.nameEl.textContent = theme.panelTitle;
    this.thoughtsTitleEl.textContent = theme.npcThoughtsTitle;
    this.historyToggleBtn.style.display = 'none';
    this.historyDrawer.classList.remove('open');
    this.showHistory = false;
    this.historyToggleBtn.classList.remove('active');
    this.thoughtsBox.classList.add('hidden');
    this.thoughtsBody.textContent = '';

    this.speechBox.classList.add('hidden');
    this.relayFeed.classList.remove('hidden');
    this.targetToggleEl.classList.remove('hidden');
    this.targetNpcBtn.textContent = `${theme.npcIcon} → ${theme.shortName}`;
    this.targetNpcBtn.title = `Speak as Yuki directly to ${theme.shortName} (Tab to switch)`;
    this.targetYukiBtn.textContent = '🦭 Yuki';
    this.targetYukiBtn.title = `Chat privately with Yuki (${theme.shortName} doesn't hear you • Tab to switch)`;
    this.sendBtn.textContent = 'Send';
    this.setRelayTarget('npc');

    this.renderRelayFeed(true);
    this.callbacks.onOpenRelay(relay);

    this.session.checkHealth().then((res) => {
      if (res.ok && res.model) {
        relay.modelName = res.model;
      }
      this.setServerStatus(res.ok, res.ok ? 'Local DGX Spark' : 'Starting or offline on :8042');
    });

    window.setTimeout(() => this.inputEl.focus(), 140);
  }

  public close(): void {
    if (!this.isOpen) return;
    const prevMode = this.mode;
    const prevRelay = this.activeRelay;
    this.isOpen = false;
    this.session.abort();
    prevRelay?.abort();
    this.activeRelay = null;
    this.liveDraft = null;
    this.setStreaming(false);
    this.clearRelayThemeClass();
    this.targetToggleEl.classList.add('hidden');
    this.panel.classList.remove('open');
    this.panel.setAttribute('aria-hidden', 'true');
    this.inputEl.blur();
    this.callbacks.onClose(prevMode, prevRelay);
  }

  public setStreaming(streaming: boolean, btnLabel?: string): void {
    this.isStreaming = streaming;
    this.sendBtn.disabled = streaming;
    this.targetNpcBtn.disabled = streaming;
    this.targetYukiBtn.disabled = streaming;
    if (streaming) {
      this.sendBtn.textContent = btnLabel || '...';
    } else {
      this.sendBtn.textContent = 'Send';
    }
  }

  // === SOLO CHAT UPDATES ===

  public beginReply(waitingLabel?: string): void {
    this.setStreaming(true, '...');
    this.thoughtsBody.textContent = '';
    this.thoughtsBox.classList.add('hidden');
    const msg = waitingLabel || 'Yuki is listening...';
    this.speakerText.innerHTML = `<span class="chat-typing">${this.escapeHtml(msg)}</span>`;
    this.renderHistory();
  }

  public updateThoughts(thoughts: string): void {
    if (!thoughts) return;
    this.thoughtsBox.classList.remove('hidden');
    this.thoughtsBody.textContent = thoughts;
    this.thoughtsBody.scrollTop = this.thoughtsBody.scrollHeight;
  }

  public updateContent(content: string, _mood: YukiMood): void {
    const nearBottom =
      this.speechBox.scrollHeight - this.speechBox.scrollTop - this.speechBox.clientHeight < 36;
    this.speakerText.textContent = content || '...';
    if (nearBottom) {
      this.speechBox.scrollTop = this.speechBox.scrollHeight;
    }
  }

  public finishReply(turn: ChatTurn): void {
    this.setStreaming(false);
    this.speakerText.textContent = turn.displayText;
    this.speechBox.scrollTop = this.speechBox.scrollHeight;
    if (turn.thoughts) {
      this.thoughtsBox.classList.remove('hidden');
      this.thoughtsBody.textContent = turn.thoughts;
    }
    this.renderHistory();
    if (this.isOpen) {
      this.inputEl.focus();
    }
  }

  // === UNIFIED CHARACTER DIALOG UPDATES (DIRECT TO OTTO/SPARK OR SIDE-CHAT WITH YUKI!) ===

  public beginRelayTurn(target: RelayTarget): void {
    if (!this.activeRelay) return;
    const theme = this.activeRelay.theme;
    this.thoughtsBody.textContent = '';
    this.thoughtsBox.classList.add('hidden');
    if (target === 'yuki') {
      this.thoughtsTitleEl.textContent = "💭 Yuki's Seal Thoughts";
      this.setStreaming(true, 'Yuki...');
      this.liveDraft = { speaker: 'yuki', speakerName: 'Yuki', text: '' };
    } else {
      this.thoughtsTitleEl.textContent = theme.npcThoughtsTitle;
      this.setStreaming(true, theme.npcStreamingBtnLabel);
      this.liveDraft = { speaker: 'npc', speakerName: theme.npcSpeakerLabel, text: '' };
    }
    this.renderRelayFeed(true);
  }

  public updateRelayDelta(target: RelayTarget, cleanText: string): void {
    if (!this.activeRelay) return;
    this.liveDraft = {
      speaker: target,
      speakerName: target === 'yuki' ? 'Yuki' : this.activeRelay.theme.npcSpeakerLabel,
      text: cleanText,
    };
    this.renderRelayFeed(false);
  }

  public finishRelayTurn(entry: RelayEntry): void {
    this.liveDraft = null;
    this.setStreaming(false);
    if (entry.thoughts) {
      this.thoughtsBox.classList.remove('hidden');
      this.thoughtsBody.textContent = entry.thoughts;
    }
    this.renderRelayFeed(true);
    if (this.isOpen) {
      this.inputEl.focus();
    }
  }

  public showError(msg: string): void {
    this.liveDraft = null;
    this.setStreaming(false);
    if (this.mode === 'relay') {
      this.renderRelayFeed(true);
      const errDiv = document.createElement('div');
      errDiv.className = 'enc-msg enc-error';
      errDiv.innerHTML = `🫧 ${this.escapeHtml(msg)}`;
      this.relayFeed.appendChild(errDiv);
      this.relayFeed.scrollTop = this.relayFeed.scrollHeight;
    } else {
      this.speakerText.innerHTML = `<span class="chat-error">🫧 ${this.escapeHtml(msg)}</span>`;
    }
    if (this.isOpen) {
      this.inputEl.focus();
    }
  }

  private renderRelayFeed(forceScroll: boolean): void {
    if (!this.activeRelay) return;
    const theme = this.activeRelay.theme;
    const nearBottom =
      forceScroll ||
      this.relayFeed.scrollHeight - this.relayFeed.scrollTop - this.relayFeed.clientHeight < 42;

    const parts: string[] = [];
    for (const entry of this.activeRelay.entries) {
      if (entry.speaker === 'yuki_to_npc') {
        parts.push(
          `<div class="enc-msg enc-yuki"><div class="enc-speaker">🦭 ${this.escapeHtml(entry.speakerName)}</div><div class="enc-body">${this.escapeHtml(entry.text)}</div></div>`
        );
      } else if (entry.speaker === 'player_to_yuki') {
        parts.push(
          `<div class="enc-msg enc-player-yuki"><span class="enc-speaker">💬 ${this.escapeHtml(entry.speakerName)}:</span> <span class="enc-body">${this.escapeHtml(entry.text)}</span></div>`
        );
      } else if (entry.speaker === 'yuki') {
        parts.push(
          `<div class="enc-msg enc-yuki"><div class="enc-speaker">🦭 ${this.escapeHtml(entry.speakerName)}</div><div class="enc-body">${this.escapeHtml(entry.text)}</div></div>`
        );
      } else {
        parts.push(
          `<div class="enc-msg enc-npc"><div class="enc-speaker">${theme.npcIcon} ${this.escapeHtml(entry.speakerName)}</div><div class="enc-body">${this.escapeHtml(entry.text)}</div></div>`
        );
      }
    }

    if (this.liveDraft) {
      const cls = this.liveDraft.speaker === 'yuki' ? 'enc-yuki' : 'enc-npc';
      const icon = this.liveDraft.speaker === 'yuki' ? '🦭' : theme.npcIcon;
      const waitingMsg =
        this.liveDraft.speaker === 'yuki' ? 'Yuki is listening...' : theme.npcWaitingLabel;
      const bodyHtml = this.liveDraft.text
        ? this.escapeHtml(this.liveDraft.text)
        : `<span class="chat-typing">${this.escapeHtml(waitingMsg)}</span>`;
      parts.push(
        `<div class="enc-msg ${cls} enc-live"><div class="enc-speaker">${icon} ${this.escapeHtml(this.liveDraft.speakerName)}</div><div class="enc-body">${bodyHtml}</div></div>`
      );
    }

    this.relayFeed.innerHTML = parts.join('');
    if (nearBottom) {
      this.relayFeed.scrollTop = this.relayFeed.scrollHeight;
    }
  }

  private renderHistory(): void {
    const activeHistory = this.session.history;
    if (activeHistory.length === 0) {
      this.historyDrawer.innerHTML =
        '<div class="history-empty">No earlier messages yet. Yuki will remember everything you chat about across dives!</div>';
      return;
    }
    this.historyDrawer.innerHTML = activeHistory
      .map((t) => {
        if (t.role === 'user') {
          return `<div class="hist-item hist-user"><strong>You:</strong> ${this.escapeHtml(t.displayText)}</div>`;
        }
        const th = t.thoughts
          ? `<div class="hist-thought">💭 ${this.escapeHtml(t.thoughts)}</div>`
          : '';
        return `<div class="hist-item hist-yuki">${th}<div><strong>Yuki:</strong> ${this.escapeHtml(t.displayText)}</div></div>`;
      })
      .join('');
    this.historyDrawer.scrollTop = this.historyDrawer.scrollHeight;
  }

  private escapeHtml(str: string): string {
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
  }
}
