# Using Ollama with an ACP client

This prototype lets a trusted editor drive the experimental Go agent over [Agent Client Protocol v1](https://agentclientprotocol.com/protocol/v1/initialization). Start Ollama and choose an installed chat model. Build the client binary from the repository root.

```sh
go build -mod=readonly -o /tmp/ollama-acp .
```

In an interactive `ollama run -x` session, type `/setup-acp` and name your editor for guided setup. For manual setup, configure your editor to launch the process with an argument array. Replace the model name with the one you want to use.

```json
{
  "command": "/tmp/ollama-acp",
  "args": ["run", "-x", "qwen4:35b-a3b-nvfp4", "--acp", "--hidethinking"]
}
```

To try a real client from a trusted project directory with [acpx](https://github.com/openclaw/acpx) installed, run

```sh
acpx --agent '/tmp/ollama-acp run -x qwen4:35b-a3b-nvfp4 --acp --permission-mode=ask --hidethinking' \
  --cwd "$PWD" --approve-reads exec 'Read the README and summarize the test instructions.'
```

The client sends newline-delimited JSON-RPC on stdin and receives only protocol messages on stdout. Running the server directly waits for `initialize`. There is no interactive picker, model download, sign-in flow, or terminal approval prompt. Omit `--hidethinking` to receive thought chunks.

## Editor controls

Start a new Ollama thread in Zed. The agent exposes [ACP session options](https://agentclientprotocol.com/protocol/v1/session-config-options) for the chat model, thinking effort, permissions and reviewer. Available controls depend on the selected model. Change them between turns. Cancel a running turn first if you need to change a pending decision.

Switching models keeps the conversation, loads the destination system prompt and resets thinking to the new model's default. The thinking menu uses the values reported by Ollama. The default leaves `think` unset. `--hidethinking` suppresses thought display independently of effort. Selecting a cloud model sends conversation context and tool results to that model on your next request.

| Slash command | Effect |
| --- | --- |
| `/system` | Inspect the system prompt for the next turn. |
| `/clear` | Clear the working conversation, permission grants and saved command output. The editor retains its transcript. Model defaults still apply. |
| `/compact` | Summarize the conversation and keep the result in the working context. |
| `/skills` | List available skills for a tool-capable model. |
| `/mcp` | List the tools discovered when the client supplied MCP servers. |
| `/SKILL_NAME task` | Activate a listed skill for this request. The usual tool permissions apply. |

Ollama advertises these through [ACP slash commands](https://agentclientprotocol.com/protocol/v1/slash-commands). It discovers skills in user and project `.agents/skills` and `.ollama/skills` directories at session creation. Skill descriptions enter the task prompt and activated instructions can reach the selected model.

Ollama sends [context usage](https://agentclientprotocol.com/protocol/v1/prompt-turn) when token counts are available. Clients advertising `session.compaction` receive a completed compaction update with the retained summary. Other clients receive the manual `/compact` result as text.

For local models, Ollama checks the running context size before budgeting the prompt and again as the response streams. If the runner is unloaded or slow to respond, it uses the last known size for that model or the model metadata. ACP leaves context allocation to the Ollama server.

## Permissions

| Mode | Behavior |
| --- | --- |
| Ask | Ask the client before edits, writes, shell commands, sensitive reads and MCP tool calls. Ordinary reads within the project can proceed. |
| Auto (default) | Let the Ollama reviewer decide actions that would need approval in Ask. Ask the client if review is unavailable, fails or returns a noncritical denial. A critical verdict stops the turn. |
| Full | Allow every tool without review or client confirmation, including shell commands and MCP tools. |

**Default reviewer** uses the local chat model when its running context allocation is at least 128K. Below that threshold it asks the client. Cloud chats use `deepseek-v4.1-flash:cloud` when cloud is enabled. An explicit reviewer overrides these defaults for Auto. Selecting a cloud reviewer sends your request and proposed tool arguments to Ollama Cloud, even when the main model runs locally.

Set the launch defaults with `--permission-mode=ask|auto|full` and optionally `--review-model=MODEL`. The aliases `--auto` and `--yolo` select Auto and Full respectively. Other run flags and positional prompts are rejected.

Clients can discover settings with `session/options`, supply initial values to `session/new`, and change `model`, `thought_level`, `mode` or `reviewer` with `session/set_config_option`. Use the advertised values, including `@default` to restore automatic reviewer selection. Older clients can also use `session/set_mode`. Completed tools with an automatic verdict include it in `rawOutput.review`.

## Files and commands

Ollama uses the client's [text file APIs](https://agentclientprotocol.com/protocol/v1/file-system) when advertised, so edits can include unsaved buffer contents. Approval requests include a [diff](https://agentclientprotocol.com/protocol/v1/tool-calls) when a preview is safe and available. Ollama checks the preview again before writing. A client error never triggers a second write to disk. With read-only editor access, save divergent buffers before editing them. Shell commands still see disk contents.

Clients with [terminal support](https://agentclientprotocol.com/protocol/v1/terminals) display the live command in its tool call. Ollama collects the exit status and output and releases the terminal. Clients without terminal support receive live text updates from the local shell. File and terminal operations run with the privileges of the process performing them.

## Behavior and trust

- Each `session/new` needs an absolute project directory. Home and filesystem roots are rejected. Sessions have independent working directories, conversations, tool output stores, and MCP connections. One prompt can run per session. Different sessions can work concurrently.
- Prompts accept text and resource links. Links reach the model as references. Tool-capable models receive the native task prompt, including the project's `AGENTS.md` if present. Model requests use the configured Ollama server. Choosing a cloud model sends the conversation and tool results to that model.
- When Ollama asks the client, inspect the tool name, input and any reviewer explanation. A client may answer automatically under its own policy. All required approvals in a batch must succeed before any call runs. Rejection skips the batch and lets the model respond. Missing or invalid grants cannot authorize an action.
- Only connect a client you trust. [Stdio MCP servers](https://agentclientprotocol.com/protocol/v1/session-setup) supplied by the client **start during session setup** with the user's privileges. They need an absolute executable path. Pass environment variables explicitly. Ollama supplies `PATH` and no account credentials. The working directory is not a sandbox. External servers and approved shell commands can access resources outside the project.
- `session/cancel` interrupts the turn, including pending approvals. `session/close` cancels and releases a session. Closing stdin stops all sessions. Cancellation cannot roll back side effects that already occurred.
- History is in memory. This build omits session restore, web tools, embedded media and remote MCP transports. MCP tool discovery runs at session creation. Tool results support text and structured JSON.

## Trying MCP from the terminal

For interactive use without an editor, pass a trusted JSON file to `ollama run -x`. The file overrides `~/.ollama/mcp.json` for this session. Its server commands run on demand with your privileges. Only use definitions you trust. From the repository root, try the included local server with an installed tool-capable model.

```sh
config=$(mktemp)
echo '{"mcpServers":{"shop":{"command":"python3","args":["-I","-B","cmd/tui/chat/testdata/mcp-server"]}}}' > "$config"
/tmp/ollama-acp run -x gemma4:e2b --permission-mode ask --mcp-config "$config"
```

Use `/mcp` to browse servers and tools. Enter `/setup-mcp Get a quote for seven notebooks from shop`, approve the call, then press Ctrl+O to inspect the result. The harness handles the skill’s `mcp` commands directly. No separate MCP executable is required. For a pipe or one-shot prompt, select a permission mode explicitly.

Each server takes either `command` with optional `args` and `env`, or a Streamable HTTP `url` with optional `headers`. Use HTTPS except on loopback. Reference environment variables in `env` and `headers` with `${NAME}`. The model receives tool definitions and results. Servers receive arguments for approved calls. In `--acp` mode the editor supplies stdio servers through `session/new` and `--mcp-config` is unavailable.

## Repeatable checks

The external harness launches the built binary in temporary projects. A loopback model produces deterministic streams, calls and failures. The tests check protocol ordering, the next model request, real disk effects, cancellation and process shutdown. The shell scenarios use Bash on macOS or Linux.

```sh
go test -mod=readonly -race -count=1 ./cmd -run '^Test(ACP|RunRequiresExperimentalChat|RunExperimental)'
go build -mod=readonly -race -o /tmp/ollama-acp-test .
python3 -I -B scripts/check_acp /tmp/ollama-acp-test
```

Include the [official Python client](https://agentclientprotocol.com/libraries/python) for a separate workflow covering permissions, file changes, diffs and terminal requests.

```sh
uv run --no-project --with agent-client-protocol==1.1.0 python -B scripts/check_acp /tmp/ollama-acp-test --sdk
```

For an optional live check, use an exact installed local tag on the default loopback server. This sends a synthetic two-turn memory task in Ask mode and grants no permission requests.

```sh
python3 -I -B scripts/check_acp /tmp/ollama-acp --live llama3.2:latest
```
