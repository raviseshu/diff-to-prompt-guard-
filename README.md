# Diff-to-Prompt Guard 🛡️⚡

> **Catch bloated diffs, redundant context, and risky LLM edits *before* you hit Send — directly inside VS Code.**

![VS Code Marketplace](https://img.shields.io/badge/VS%20Code-1.85%2B-007ACC?logo=visualstudiocode&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![TypeScript](https://img.shields.io/badge/TypeScript-5.x-blue)
![Offline First](https://img.shields.io/badge/Privacy-100%25%20Local-brightgreen)

**Diff-to-Prompt Guard** is a lightweight, local-first VS Code extension that sits between your `git diff` and your AI coding assistant. It measures token budgets, computes **LCS / Normalized Levenshtein churn**, flags noisy files (like lockfiles or generated code), and generates a clean, minimal prompt ready to paste or pipe into any LLM.

---

## 💡 Why Build This Repo?

When developers ask an LLM to review a PR or generate a patch, they often dump way too much raw diff or entire unrelated files into the prompt. That leads to:
- **Wasted tokens & higher latency** on local or API models.
- **Lost-in-the-middle hallucinations** caused by formatting churn and boilerplate.
- **Accidental secret leaks** from `.env` or credential files slipping into the context.

**Diff-to-Prompt Guard** solves this right in your editor using fast, deterministic algorithms (rolling-row LCS and Levenshtein DP)—zero cloud calls required.

---

## ✨ Key Features

- **Live Context Budget Meter:** Shows the exact token count and fill percentage of your staged/unstaged diff in the VS Code status bar.
- **Surgical Patch Scorer (DP-Powered):** Uses space-optimized **LCS** and **Normalized Levenshtein distance** to separate meaningful logic edits from whitespace/formatting churn.
- **One-Click Noise Stripping:** Automatically excludes `package-lock.json`, minified bundles, snapshots, and generated assets when building a prompt bundle.
- **Secret & `.env` Guard:** Scans outgoing diff hunks for high-entropy strings or common API key patterns before copying to the clipboard.
- **Prompt Bundle Export:** Generates a clean, Markdown-formatted prompt containing only the high-signal hunks and optional surrounding AST/function context.

---

## 🏗️ Recommended GitHub Repository Structure (Built for VS Code)

Keep the core algorithms completely decoupled from the VS Code API so they can be unit-tested in under a second and reused as a CLI tool in CI:

```text
diff-to-prompt-guard/
├── src/
│   ├── core/                    # Pure TypeScript engine (no VS Code dependency)
│   │   ├── diffParser.ts        # Parses unified git diff into structured hunks
│   │   ├── dpMetrics.ts         # Rolling-row LCS & Normalized Levenshtein DP
│   │   ├── secretScanner.ts     # Regex + entropy checks for leaked keys/tokens
│   │   ├── promptBuilder.ts     # Budgets, ranks, and formats high-signal hunks
│   │   ├── git.ts               # `git diff HEAD` plumbing (staged + unstaged)
│   │   └── glob.ts              # minimatch-lite matcher for `ignorePatterns`
│   ├── extension.ts             # Activation & command registration
│   ├── statusBar.ts             # Live token & churn meter in the status bar
│   ├── treeProvider.ts          # Sidebar TreeView of included vs. stripped files
│   └── webviewPreview.ts        # Side-by-side preview of raw diff vs. clean prompt
├── test/                        # Vitest unit + integration tests
├── examples/
│   ├── sample.diff              # Noisy fixture diff (logic, churn, lockfile, secret)
│   └── sample-repo/             # Tiny repo to try the extension on
├── .github/workflows/ci.yml     # Build, lint and test on every push/PR
└── package.json
```

---

## 🚀 Quick Start (Local Development)

```bash
# 1. Clone the repository
git clone https://github.com/your-username/diff-to-prompt-guard.git
cd diff-to-prompt-guard

# 2. Install dependencies
npm install

# 3. Run unit tests for the core DP & diff engine
npm test

# 4. Build the VS Code extension
npm run build
```

Press **`F5`** in VS Code to launch an Extension Development Host window with `examples/sample-repo/` ready to inspect.

To see a full noisy diff (logic change, formatting churn, lockfile bump and a leaked-looking key) inside the sample repo:

```bash
cd examples/sample-repo
git init && git add -A && git commit -m "baseline"
git apply ../sample.diff
git add -A   # untracked files never show up in `git diff`
```


---

## ⌨️ VS Code Commands

| Command | Description |
| :--- | :--- |
| `Diff Guard: Copy Clean Prompt` | Strips noise, scans for secrets, and copies a budgeted prompt to the clipboard. |
| `Diff Guard: Inspect Active Diff` | Opens the sidebar breakdown of token usage and DP churn scores per file. |
| `Diff Guard: Set Token Budget` | QuickPick to switch target context limits (`4K`, `8K`, `16K`, `32K`, `128K`). |
| `Diff Guard: Toggle Whitespace Filter` | Ignores pure indentation/formatting hunks when calculating edit distance. |

---

## ⚙️ Configuration

Add these options to `.vscode/settings.json`:

```json
{
  "diffPromptGuard.tokenBudget": 8192,
  "diffPromptGuard.ignorePatterns": [
    "**/*lock.json",
    "**/*.min.js",
    "**/*.snap",
    "**/dist/**"
  ],
  "diffPromptGuard.blockOnSecrets": true,
  "diffPromptGuard.enableWhitespaceFilter": true
}
```

---

## 🗺️ Roadmap

- [x] Decoupled core engine (`src/core`, zero VS Code imports) + thin extension layer
- [x] Rolling-row LCS & Normalized Levenshtein churn scorer
- [x] Unified diff parser with hunk-level token budgeting
- [x] Built-in secret/API key scanner before clipboard copy
- [ ] Standalone CLI mode (`npx diff-to-prompt-guard --staged`)
- [ ] GitHub Actions PR summary bot


---

## 🤝 Contributing

Contributions are welcome! Feel free to open an issue or submit a PR for:
- Language-specific comment/noise strippers
- Improved secret-detection patterns
- Additional prompt templates (code review, bug hunt, test generation)

---

## 📄 License

Distributed under the [MIT License](LICENSE).