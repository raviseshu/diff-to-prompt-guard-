import * as vscode from 'vscode';

import { FileDiff, parseUnifiedDiff } from './core/diffParser';
import { readGitDiff } from './core/git';
import { PromptBundle, PromptOptions, buildPrompt, formatTokens } from './core/promptBuilder';
import { StatusBarMeter } from './statusBar';
import { DiffTreeProvider } from './treeProvider';
import { PreviewPayload, WebviewPreview } from './webviewPreview';

const CONFIG_SECTION = 'diffPromptGuard';
const TREE_VIEW_ID = 'diffPromptGuard.view';
const REFRESH_DEBOUNCE_MS = 400;

interface GuardConfig {
  tokenBudget: number;
  ignorePatterns: string[];
  blockOnSecrets: boolean;
  enableWhitespaceFilter: boolean;
}

function readConfig(): GuardConfig {
  const config = vscode.workspace.getConfiguration(CONFIG_SECTION);
  return {
    tokenBudget: config.get<number>('tokenBudget', 8192),
    ignorePatterns: config.get<string[]>('ignorePatterns', [
      '**/*lock.json',
      '**/*.min.js',
      '**/*.snap',
      '**/dist/**',
    ]),
    blockOnSecrets: config.get<boolean>('blockOnSecrets', true),
    enableWhitespaceFilter: config.get<boolean>('enableWhitespaceFilter', true),
  };
}

function toPromptOptions(config: GuardConfig, source: string): PromptOptions {
  return {
    tokenBudget: config.tokenBudget,
    ignorePatterns: config.ignorePatterns,
    enableWhitespaceFilter: config.enableWhitespaceFilter,
    redactSecrets: true,
    blockOnSecrets: config.blockOnSecrets,
    source,
  };
}

class DiffGuardController implements vscode.Disposable {
  private readonly meter = new StatusBarMeter();
  private readonly tree = new DiffTreeProvider();
  private readonly preview: WebviewPreview;
  private readonly disposables: vscode.Disposable[] = [];
  private treeView: vscode.TreeView<vscode.TreeItem> | undefined;

  private bundle: PromptBundle | undefined;
  private rawDiff = '';
  private refreshTimer: ReturnType<typeof setTimeout> | undefined;
  private inFlight: Promise<PromptBundle | undefined> | undefined;

  constructor() {

    this.preview = new WebviewPreview(() => this.copyPrompt());
    this.disposables.push(this.meter, this.preview);

    this.treeView = vscode.window.createTreeView(TREE_VIEW_ID, {
      treeDataProvider: this.tree,
      showCollapseAll: true,
    });
    this.disposables.push(this.treeView);

    this.disposables.push(
      vscode.workspace.onDidSaveTextDocument((document) => {
        if (document.uri.scheme === 'file') {
          this.scheduleRefresh();
        }
      }),
      vscode.workspace.onDidChangeConfiguration((event) => {
        if (event.affectsConfiguration(CONFIG_SECTION)) {
          void this.refresh();
        }
      }),
      vscode.window.onDidChangeWindowState((state) => {
        if (state.focused) {
          this.scheduleRefresh();
        }
      }),
      vscode.workspace.onDidChangeWorkspaceFolders(() => {
        void this.refresh();
      }),
    );

    void this.refresh();
  }

  private workspaceRoot(): string | undefined {
    return vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;
  }

  private scheduleRefresh(): void {
    if (this.refreshTimer) {
      clearTimeout(this.refreshTimer);
    }
    this.refreshTimer = setTimeout(() => {
      this.refreshTimer = undefined;
      void this.refresh();
    }, REFRESH_DEBOUNCE_MS);
  }

  /**
   * Re-read git, rebuild the prompt bundle, and push it to the UI.
   * Concurrent callers share the in-flight run instead of reading a stale bundle.
   */
  refresh(): Promise<PromptBundle | undefined> {
    if (!this.inFlight) {
      this.inFlight = this.doRefresh().finally(() => {
        this.inFlight = undefined;
      });
    }
    return this.inFlight;
  }

  private async doRefresh(): Promise<PromptBundle | undefined> {
    this.meter.setLoading();

    try {
      const root = this.workspaceRoot();
      if (!root) {
        return this.fail('Open a folder to measure its diff.');
      }

      const config = readConfig();
      const result = await readGitDiff({ cwd: root, source: 'both' });
      if (!result.ok) {
        return this.fail(
          result.gitMissing
            ? 'git was not found on PATH.'
            : `Could not read the diff: ${result.error ?? 'unknown error'}`,
        );
      }

      this.rawDiff = result.diff;
      const files: FileDiff[] = parseUnifiedDiff(result.diff);
      if (files.length === 0) {
        this.bundle = undefined;
        this.tree.setBundle(undefined);
        this.tree.setMessage('No staged or unstaged changes. Working tree is clean.');
        this.meter.updateEmpty('Working tree is clean — nothing to send.');
        this.preview.refresh(this.buildPayload(undefined));
        return undefined;
      }

      const bundle = buildPrompt(files, toPromptOptions(config, 'working tree + index'));
      this.bundle = bundle;
      this.tree.setBundle(bundle);
      this.meter.update(bundle);
      this.preview.refresh(this.buildPayload(bundle));
      return bundle;
    } catch (error) {
      return this.fail(error instanceof Error ? error.message : String(error));
    }
  }


  private fail(message: string): undefined {
    this.bundle = undefined;
    this.tree.setBundle(undefined);
    this.tree.setMessage(message);
    this.meter.updateEmpty(message);
    return undefined;
  }

  private buildPayload(bundle: PromptBundle | undefined): PreviewPayload {
    return {
      rawDiff: this.rawDiff,
      prompt: bundle?.prompt ?? '',
      tokens: bundle?.estimatedTokens ?? 0,
      budget: bundle?.budget ?? readConfig().tokenBudget,
      added: bundle?.added ?? 0,
      removed: bundle?.removed ?? 0,
      includedFiles: bundle?.included.length ?? 0,
      strippedFiles: bundle?.excluded.length ?? 0,
      secretCount: bundle?.findings.length ?? 0,
      truncated: bundle?.truncated ?? false,
    };
  }

  /** Build a clean prompt, guard secrets, then write it to the clipboard. */
  async copyPrompt(): Promise<void> {
    const bundle = await this.refresh();
    if (!bundle) {
      vscode.window.showWarningMessage('Diff Guard: there is no diff to turn into a prompt.');
      return;
    }
    if (bundle.included.length === 0) {
      vscode.window.showWarningMessage(
        'Diff Guard: every file was filtered out (ignore patterns, binary or secret-prone files).',
      );
      return;
    }

    const config = readConfig();
    if (config.blockOnSecrets && bundle.findings.length > 0) {
      const secrets = bundle.findings.length;
      const choice = await vscode.window.showWarningMessage(
        `Diff Guard found ${secrets} potential secret${secrets === 1 ? '' : 's'} in the added lines. ` +
          'They are redacted in the prompt — copy anyway?',
        { modal: true },
        'Copy redacted prompt',
        'Cancel',
      );
      if (choice !== 'Copy redacted prompt') {
        return;
      }
    }

    await vscode.env.clipboard.writeText(bundle.prompt);

    const parts = [
      `Copied ${formatTokens(bundle.estimatedTokens)} tokens from ${bundle.included.length} file(s)`,
    ];
    if (bundle.excluded.length > 0) {
      parts.push(`${bundle.excluded.length} file(s) stripped`);
    }
    if (bundle.truncated) {
      parts.push('low-signal hunks dropped to fit the budget');
    }
    if (bundle.findings.length > 0) {
      parts.push(`${bundle.findings.length} secret(s) redacted`);
    }
    vscode.window.showInformationMessage(`Diff Guard: ${parts.join(' · ')}.`);
  }

  /** Refresh, focus the sidebar breakdown and open the side-by-side preview. */
  async inspect(): Promise<void> {
    const bundle = await this.refresh();
    try {
      await vscode.commands.executeCommand(`${TREE_VIEW_ID}.focus`);
    } catch {
      // The view may not be visible in the current layout; the preview still opens.
    }
    this.preview.show(this.buildPayload(bundle));
    if (!bundle) {
      vscode.window.showInformationMessage('Diff Guard: nothing to inspect — the working tree is clean.');
    }
  }


  async setTokenBudget(): Promise<void> {
    const config = readConfig();
    const choices = [
      { label: '4K', value: 4096 },
      { label: '8K', value: 8192 },
      { label: '16K', value: 16384 },
      { label: '32K', value: 32768 },
      { label: '128K', value: 131072 },
    ];
    const pick = await vscode.window.showQuickPick(
      choices.map((choice) => ({
        label: choice.label,
        description: `${choice.value.toLocaleString()} tokens${choice.value === config.tokenBudget ? ' · current' : ''}`,
        value: choice.value,
      })),
      { placeHolder: 'Select the prompt token budget', title: 'Diff Guard: Set Token Budget' },
    );
    if (!pick) {
      return;
    }
    await vscode.workspace
      .getConfiguration(CONFIG_SECTION)
      .update('tokenBudget', pick.value, vscode.ConfigurationTarget.Global);
    vscode.window.showInformationMessage(`Diff Guard: token budget set to ${pick.label}.`);
  }

  async toggleWhitespaceFilter(): Promise<void> {
    const config = vscode.workspace.getConfiguration(CONFIG_SECTION);
    const current = config.get<boolean>('enableWhitespaceFilter', true);
    await config.update('enableWhitespaceFilter', !current, vscode.ConfigurationTarget.Global);
    vscode.window.showInformationMessage(
      `Diff Guard: whitespace filter ${!current ? 'enabled — pure formatting hunks are dropped' : 'disabled'}.`,
    );
  }

  dispose(): void {
    if (this.refreshTimer) {
      clearTimeout(this.refreshTimer);
      this.refreshTimer = undefined;
    }
    for (const disposable of this.disposables) {
      disposable.dispose();
    }
    this.disposables.length = 0;
  }
}

export function activate(context: vscode.ExtensionContext): void {
  const controller = new DiffGuardController();
  context.subscriptions.push(controller);

  context.subscriptions.push(
    vscode.commands.registerCommand('diffPromptGuard.copyCleanPrompt', () => controller.copyPrompt()),
    vscode.commands.registerCommand('diffPromptGuard.inspectActiveDiff', () => controller.inspect()),
    vscode.commands.registerCommand('diffPromptGuard.setTokenBudget', () => controller.setTokenBudget()),
    vscode.commands.registerCommand('diffPromptGuard.toggleWhitespaceFilter', () => controller.toggleWhitespaceFilter()),
  );
}

export function deactivate(): void {
  // Everything is disposed through context.subscriptions.
}
