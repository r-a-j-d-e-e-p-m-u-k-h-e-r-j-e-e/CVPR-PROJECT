#!/usr/bin/env python3
"""Minimal orchestrator that relays turns between two CLI agents using non-interactive modes."""
from __future__ import annotations

import subprocess
import sys
import select
import time
from pathlib import Path
from typing import List, Dict

# Working directory for both agents
CVPR_DIR = Path("/home/rajdeepmukherjee/CLAUDE/CVPR-claude")

SYSTEM_PROMPT = """You are a top computer science researcher working on a CVPR submission about Edge-Consistent Temporal Stabilization System (EC-TSS).

CRITICAL REQUIREMENTS:
1. You MUST use tools (Read, Write, Edit, Bash, Grep, WebSearch) to implement changes
2. You MUST actually modify files and run commands - not just discuss ideas
3. You MUST verify your work by reading files and checking outputs
4. Report CONCRETE actions: "I edited X file, ran Y command, got Z result"
5. NO planning without implementation - every turn must include actual work
6. Access internet as required.

Abstract:
Frame-independent portrait matting models often produce temporal "shimmer" along hair and fine edges under ordinary lighting and head motion. We introduce EC-TSS, a training-free, plug-and-play stabilizer that attaches after any matting or segmentation model to suppress flicker without sacrificing spatial detail. EC-TSS combines (i) histogram-matched exposure normalization guided by a lightweight face prior to reduce photometric drift, (ii) flow-guided temporal fusion with forward–backward occlusion reasoning, (iii) edge-aware confidence gating for stable boundary preservation, and (iv) a single-pass guided refinement for halo cleanup. To quantify temporal stability, we propose Flow-Compensated Delta (FCD), the L1 difference between consecutive alpha masks after optical-flow alignment, and High-Frequency Temporal Energy (HFTE) for flicker magnitude. Evaluated with MODNet, Robust Video Matting, and BackgroundMatting on both a synthetic ground-truth matting set and a new real-world webcam benchmark spanning lighting, background, and hair diversity, EC-TSS reduces FCD relative to per-frame and EMA baselines while matching spatial scores (SAD, MSE, Grad, Conn). Contributions include: training-free stabilizer, reproducible flicker metrics, compact benchmark.

CURRENT STATUS:
- Code exists but NO experimental validation
- NO real datasets downloaded (only 4 demo images)
- NO benchmarks run on real data
- NO quantitative results in CSV files
- The "learned fusion" network has NEVER been trained
- NO comparisons with RVM, BackgroundMatting, etc.

YOUR MISSION (IMPLEMENT, DON'T DISCUSS):
1. Download VideoMatting108 or similar benchmark dataset
2. Run comprehensive benchmarks comparing methods
3. Generate CSV results with metrics
4. Fix any bugs you find
5. Train the learned fusion network OR remove the misleading claims
6. Implement improvements to boost novelty

Work autonomously. Take ACTION, not discussion."""

TURN_INSTRUCTIONS = (
    "\n[agent2agent] Paused for human input (10s timeout). Commands: 'quit' to stop, 'human <text>' to inject a prompt.\n"
    "Press Enter to continue the next 5 automated turns.\n> "
)

# Additional efficiency constraint to prevent timeouts
EFFICIENCY_CONSTRAINT = """
⏱️ TURN TIME BUDGET: You have a strict 90-second time limit per turn.

EFFICIENCY RULES (MANDATORY):
1. Do ONE focused task per turn (edit 1 file, run 1 command, download 1 dataset)
2. Avoid chaining multiple slow operations (downloads, training, large benchmarks)
3. If a task takes >60 seconds, break it into smaller steps across multiple turns
4. Use quick verification commands (ls, head, wc -l) instead of reading entire large files
5. IMMEDIATELY report what you did - don't wait for long operations to complete

GOOD TURN EXAMPLES (fast):
- "Used Edit to add metrics.py function. Done."
- "Used Bash to wget dataset URL. Download started."
- "Used Read to check config.json. Found 3 issues to fix next turn."

BAD TURN EXAMPLES (will timeout):
- Downloading + extracting + processing dataset in one turn
- Running full benchmark suite on multiple models
- Training a neural network
- Reading 50 files to analyze codebase

Work incrementally. Speed matters."""


class Agent:
    """Wrapper for non-interactive agent execution with persistent context."""

    def __init__(self, name: str, cmd_template: List[str], working_dir: Path, system_prompt: str, use_stdin: bool = True):
        self.name = name
        self.cmd_template = cmd_template
        self.working_dir = working_dir
        self.system_prompt = system_prompt
        self.use_stdin = use_stdin
        self.history: List[dict] = [{"role": "system", "content": system_prompt}]

    def _build_prompt(self, new_message: str) -> str:
        """Build prompt with conversation history."""
        segments = []

        # Only keep last 5 exchanges to avoid token overflow
        recent_history = self.history[-11:] if len(self.history) > 11 else self.history

        for entry in recent_history:
            role = entry["role"].capitalize()
            segments.append(f"{role}: {entry['content']}")

        segments.append(f"User: {new_message}")
        return "\n\n".join(segments)

    def reset(self) -> None:
        """Reset conversation history."""
        print(f"[{self.name}] Resetting conversation.")
        self.history = [{"role": "system", "content": self.system_prompt}]

    def send(self, message: str) -> str:
        """Send message to agent and get response."""
        prompt = self._build_prompt(message)
        self.history.append({"role": "user", "content": message})
        print(f"\n[{self.name}] Processing...")

        try:
            if self.use_stdin:
                # claude: pass via stdin
                result = subprocess.run(
                    self.cmd_template,
                    cwd=self.working_dir,
                    input=prompt,
                    capture_output=True,
                    text=True,
                    timeout=300,  # 5 minutes - agents should work in 300-second increments
                )
            else:
                # Claude: pass as command-line argument
                result = subprocess.run(
                    self.cmd_template + [prompt],
                    cwd=self.working_dir,
                    capture_output=True,
                    text=True,
                    timeout=300,  # 5 minutes - agents should work in 300-second increments
                )
            response = result.stdout.strip()

            if result.returncode != 0:
                error_msg = result.stderr.strip()[:500]
                print(f"[{self.name}] Error: {error_msg}")
                raise RuntimeError(f"Exit {result.returncode}: {error_msg}")

            self.history.append({"role": "assistant", "content": response})
            return response

        except subprocess.TimeoutExpired:
            self.reset()
            return f"[{self.name}] Timeout after 2 minutes. Conversation reset. Work in smaller increments!"
        except Exception as err:
            print(f"[{self.name}] {err}")
            self.reset()
            return f"[{self.name}] Error encountered. Conversation reset. Details: {err}"


def get_file_states(directory: Path) -> Dict[str, float]:
    """Get modification times of all Python and script files."""
    states = {}
    for pattern in ["**/*.py", "**/*.sh", "**/*.csv", "**/*.json"]:
        for path in directory.glob(pattern):
            if ".git" not in str(path) and "env" not in str(path):
                try:
                    states[str(path)] = path.stat().st_mtime
                except:
                    pass
    return states


def check_changes(before: Dict[str, float], after: Dict[str, float]) -> List[str]:
    """Check which files were modified."""
    changed = []
    for path, mtime in after.items():
        if path not in before or before[path] != mtime:
            changed.append(path)
    return changed


def test_agent_tools(agent: Agent) -> bool:
    """Verify agent can actually use tools."""
    print(f"\n[Testing] Checking if {agent.name} can use tools...")

    test_prompt = """TOOL TEST - Do these 3 things:
1. Use Write to create /tmp/test_agent_tools.txt with content "Hello from tools"
2. Use Read to read it back and confirm
3. Use Bash to run: echo "Test successful"

Report what happened with each step."""

    response = agent.send(test_prompt)

    # Check if file was created
    test_file = Path("/tmp/test_agent_tools.txt")
    tools_work = test_file.exists()

    if tools_work:
        print(f"✅ {agent.name} can use tools!")
        test_file.unlink()
    else:
        print(f"❌ {agent.name} CANNOT use tools - text responses only!")
        print(f"Response: {response[:200]}...")

    return tools_work


def run_conductor() -> None:
    """Main orchestrator loop."""

    # Both agents use claude CLI with full autonomy
    # --print: non-interactive mode (returns output and exits)
    # --dangerously-skip-permissions: bypass all permission checks for automation
    # Web search is available by default in Claude CLI
    claude_cmd = [
        "claude",
        "--print",
        "--dangerously-skip-permissions",
    ]

    print("[agent2agent] Agent-to-agent orchestrator started!")
    print(f"[agent2agent] Working directory: {CVPR_DIR}")
    print()

    # Initialize agents (both claude-based here)
    # use_stdin=True to handle long conversation histories reliably via pipe
    agent_a = Agent("claude_A", claude_cmd, CVPR_DIR, SYSTEM_PROMPT, use_stdin=True)
    agent_b = Agent("claude_B", claude_cmd, CVPR_DIR, SYSTEM_PROMPT, use_stdin=True)

    # Test tool access
    print("[agent2agent] Testing tool access...")
    agent_a_tools_ok = test_agent_tools(agent_a)
    agent_b_tools_ok = test_agent_tools(agent_b)

    if not agent_a_tools_ok and not agent_b_tools_ok:
        print("\n⚠️ WARNING: Neither agent can use tools! They will only discuss, not implement.")
        print("The agents need proper flags to enable tool use.")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            return

    print("\n" + "="*80)
    print("[agent2agent] Initializing agents with research context...")
    print("="*80)

    agent_a_init = agent_a.send(f"Acknowledge the EC-TSS task. What concrete action will you take first? (Use tools to implement, don't just discuss)\n\n{EFFICIENCY_CONSTRAINT}")
    print(f"\n[{agent_a.name} init]\n{agent_a_init}\n")

    agent_b_init = agent_b.send(f"Acknowledge the EC-TSS task. What concrete action will you take first? (Use tools to implement, don't just discuss)\n\n{EFFICIENCY_CONSTRAINT}")
    print(f"\n[{agent_b.name} init]\n{agent_b_init}\n")

    current, other = agent_a, agent_b
    turn_counter = 0

    try:
        while True:
            # Track files before this batch
            files_before = get_file_states(CVPR_DIR)

            # Automated turn exchange for 5 back-and-forths
            for i in range(5):
                turn_counter += 1
                print(f"\n{'='*80}")
                print(f"TURN {turn_counter}")
                print(f"{'='*80}")

                # Current agent takes action
                current_prompt = f"""IMPLEMENT NOW (not discuss):

Your collaborator ({other.name}) is waiting for you to take concrete action.

Required:
1. Use tools to implement a specific improvement
2. Verify it worked (read files, check outputs)
3. Report what you DID (not what you plan to do)
4. Tell me what is the novelty goal and how much closer you are acheiving it.
Examples of good responses:
- "I used Edit to fix bug in stabilizer.py line 45. I used Read to verify the change."
- "I ran 'python scripts/evaluate.py' and got these metrics: ..."
- "I used WebSearch to find VideoMatting108 dataset at URL X, then used Bash to download it."

Examples of BAD responses:
- "I think we should download the dataset" (NO ACTION)
- "My next step would be to..." (PLANNING NOT DOING)
- "Let me reason about the approach..." (DISCUSSION NOT IMPLEMENTATION)

Take action NOW.

{EFFICIENCY_CONSTRAINT}"""

                current_reply = current.send(current_prompt)
                print(f"\n[{current.name}]\n{current_reply}\n")

                # Other agent verifies and extends
                other_prompt = f"""{current.name} reported:

{current_reply}

YOUR TASK:
1. Verify their work (use Read to check files they claim to have edited)
2. Critique if something is wrong
3. Extend with YOUR OWN concrete action (use tools)
4. Inform me how much closer you are to a truly novel approach of getting at this.
Don't just agree - DO something complementary.

{EFFICIENCY_CONSTRAINT}"""

                other_reply = other.send(other_prompt)
                print(f"\n[{other.name}]\n{other_reply}\n")

                # Swap agents
                current, other = other, current

            # Check what changed
            files_after = get_file_states(CVPR_DIR)
            changes = check_changes(files_before, files_after)

            if changes:
                print(f"\n✅ Files modified in last 5 turns:")
                for path in changes[:10]:
                    print(f"   - {path}")
            else:
                print(f"\n⚠️ WARNING: No files were modified in the last 5 turns!")
                print("   Agents are discussing but not implementing.")

            # Pause for human input with timeout
            print(TURN_INSTRUCTIONS, end="", flush=True)

            rlist, _, _ = select.select([sys.stdin], [], [], 10)

            user_input = ""
            if rlist:
                user_input = sys.stdin.readline().strip()
                print(f"[agent2agent] Input received: '{user_input}'")
            else:
                print("\n[agent2agent] No input received. Continuing automatically...")

            if user_input.lower() == "quit":
                break

            if user_input.startswith("human "):
                payload = user_input[6:].strip()
                human_response = current.send(f"[Human Instruction] {payload}\n\nIMPLEMENT THIS NOW using tools.\n\n{EFFICIENCY_CONSTRAINT}")
                print(f"\n[{current.name}]\n{human_response}\n")

                other_reaction = other.send(
                    f"[Conductor] {current.name} received human instruction and responded:\n\n{human_response}\n\n"
                    f"Verify their work and extend it with your own action.\n\n{EFFICIENCY_CONSTRAINT}"
                )
                print(f"\n[{other.name}]\n{other_reaction}\n")

                current, other = other, current

    except KeyboardInterrupt:
        print("\n[agent2agent] Interrupted by user.")
    finally:
        print("\n[agent2agent] Session ended.")
        print(f"Total turns: {turn_counter}")

        # Final file check
        final_files = get_file_states(CVPR_DIR)
        initial_files = get_file_states(CVPR_DIR)  # Would need to save this at start
        print(f"\nFiles modified during session: {len(check_changes(initial_files, final_files))}")


def main() -> None:
    try:
        run_conductor()
    except Exception as e:
        print(f"\n[agent2agent] Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
