#!/usr/bin/env python3
"""Minimal orchestrator that relays turns between two CLI agents using non-interactive modes."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import List

# Directories for each agent's working space
CLAUDE_DIR = Path("/home/rajdeepmukherjee/CLAUDE/CVPR-claude")
CODEX_DIR = Path("/home/rajdeepmukherjee/CLAUDE/CVPR-claude")

SYSTEM_PROMPT = """You are a top computer science researcher working on a CVPR submission about Edge-Consistent Temporal Stabilization System (EC-TSS). Collaborate with your partner agent to ensure novelty, verify ideas via internet search when needed, critique each other's steps, and write accurate code aligned with the research goal.
Abstract:
Frame-independent portrait matting models often produce temporal "shimmer" along hair and fine edges under ordinary lighting and head motion. We introduce EC-TSS, a training-free, plug-and-play stabilizer that attaches after any matting or segmentation model to suppress flicker without sacrificing spatial detail. EC-TSS combines (i) histogram-matched exposure normalization guided by a lightweight face prior to reduce photometric drift, (ii) flow-guided temporal fusion with forward–backward occlusion reasoning, (iii) edge-aware confidence gating for stable boundary preservation, and (iv) a single-pass guided refinement for halo cleanup. To quantify temporal stability, we propose Flow-Compensated Delta (FCD), the L1 difference between consecutive alpha masks after optical-flow alignment, and High-Frequency Temporal Energy (HFTE) for flicker magnitude. Evaluated with MODNet, Robust Video Matting, and BackgroundMatting on both a synthetic ground-truth matting set and a new real-world webcam benchmark spanning lighting, background, and hair diversity, EC-TSS reduces FCD relative to per-frame and EMA baselines while matching spatial scores (SAD, MSE, Grad, Conn). Contributions include: training-free stabilizer, reproducible flicker metrics, compact benchmark.
You must collaborate, critique, verify novelty, and help each other.
Before you do anything else, please go through the directory and understand what it tried to do, then work on getting the novel contribution."""

TURN_INSTRUCTIONS = (
    "\n[agent2agent] Commands: 'quit' to stop, 'human <text>' to inject a prompt.\n"
    "Press Enter to continue the automated turn exchange.\n> "
)


class Agent:
    """Wrapper for non-interactive agent execution."""

    def __init__(self, name: str, cmd_template: List[str], working_dir: Path):
        self.name = name
        self.cmd_template = cmd_template
        self.working_dir = working_dir
        self.conversation_history: List[dict] = []

    def send(self, message: str, context: str = "") -> str:
        """Send a message to the agent and get response."""
        # Build the full prompt with context
        if context:
            full_prompt = f"{context}\n\n{message}"
        else:
            full_prompt = message

        # Add to conversation history
        self.conversation_history.append({"role": "user", "content": message})

        # Prepare the command
        cmd = self.cmd_template + [full_prompt]

        print(f"\n[{self.name}] Processing...")

        try:
            result = subprocess.run(
                cmd,
                cwd=self.working_dir,
                capture_output=True,
                text=True,
                timeout=300
            )

            response = result.stdout.strip()

            if result.returncode != 0:
                error_msg = f"Error (exit {result.returncode}): {result.stderr[:500]}"
                print(f"[{self.name}] {error_msg}")
                return error_msg

            # Add response to history
            self.conversation_history.append({"role": "assistant", "content": response})

            return response

        except subprocess.TimeoutExpired:
            return f"[{self.name}] Timeout - agent took too long to respond"
        except Exception as e:
            return f"[{self.name}] Error: {str(e)}"


def run_conductor() -> None:
    # Initialize agents with non-interactive modes
    claude = Agent(
        "Claude",
        ["claude", "--print", "--system-prompt", SYSTEM_PROMPT],
        CLAUDE_DIR
    )

    codex = Agent(
        "Codex",
        ["codex", "exec", "--skip-git-repo-check"],
        CODEX_DIR
    )

    print("[agent2agent] Agent-to-agent orchestrator started!")
    print(f"[agent2agent] Claude working directory: {CLAUDE_DIR}")
    print(f"[agent2agent] Codex working directory: {CODEX_DIR}")
    print()

    # Initialize both agents with the system prompt
    print("[agent2agent] Initializing agents with research context...")

    claude_init = claude.send("Acknowledge you understand the EC-TSS research task and are ready to collaborate. What's your first step?")
    print(f"\n[Claude init]\n{claude_init}\n")

    codex_init = codex.send(f"{SYSTEM_PROMPT}\n\nAcknowledge you understand the EC-TSS research task and are ready to collaborate. What's your first step?")
    print(f"\n[Codex init]\n{codex_init}\n")

    current, other = claude, codex
    turn = 0

    try:
        while True:
            user_input = input(TURN_INSTRUCTIONS).strip()

            if user_input.lower() == "quit":
                break

            if user_input.startswith("human "):
                payload = user_input[6:].strip()
                response = current.send(payload)
                print(f"\n[{current.name}]\n{response}\n")
                continue

            # Automated turn exchange
            turn += 1
            print(f"\n{'='*80}")
            print(f"TURN {turn}")
            print(f"{'='*80}")

            # Current agent provides reasoning
            current_prompt = f"Your collaborator ({other.name}) is listening. Provide your next reasoning step, idea, or code contribution for the EC-TSS research."
            current_reply = current.send(current_prompt)
            print(f"\n[{current.name}]\n{current_reply}\n")

            # Other agent responds, critiques, extends
            other_prompt = f"{current.name} said:\n\n{current_reply}\n\nRespond, critique, verify, or extend their reasoning. Provide your next contribution."
            other_reply = other.send(other_prompt)
            print(f"\n[{other.name}]\n{other_reply}\n")

            # Swap agents
            current, other = other, current

    except KeyboardInterrupt:
        print("\n[agent2agent] Interrupted by user.")
    finally:
        print("\n[agent2agent] Session ended.")
        print(f"Total turns: {turn}")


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
