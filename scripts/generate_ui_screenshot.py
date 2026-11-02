# ==============================================================================
# Script to generate high-fidelity UI visual asset for slides & docs
# ==============================================================================

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches

output_dir = Path("tex/assets/images")
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / "ui_m1.png"

fig, ax = plt.subplots(figsize=(14, 8), dpi=150)
fig.patch.set_facecolor("#0e1117")
ax.set_facecolor("#0e1117")
ax.set_xlim(0, 14)
ax.set_ylim(0, 8)
ax.axis("off")

# Header bar
ax.add_patch(patches.Rectangle((0, 7.3), 14, 0.7, facecolor="#1f242d", edgecolor="#30363d", lw=1))
ax.text(0.4, 7.65, "[AI] Personal Assistant MARL -- Autonomous Twin", color="#ffffff", fontsize=13, weight="bold", va="center")
ax.text(13.6, 7.65, "Local RTX 4070 | VRAM: 4.7/8 GB", color="#58a6ff", fontsize=10, ha="right", va="center")

# Left Column: Brain & Execution Trace
ax.add_patch(patches.Rectangle((0.4, 0.4), 6.3, 6.6, facecolor="#161b22", edgecolor="#30363d", lw=1.5))
ax.text(0.7, 6.6, "AGENT BRAIN & EXECUTION TRACE", color="#58a6ff", fontsize=11, weight="bold")
ax.text(0.7, 6.3, "Live internal state & multi-agent telemetry", color="#8b949e", fontsize=9)

# Telemetry cards
metrics = [("Route Action", "RAG", "#238636"), ("Retrieved Chunks", "4", "#1f6feb"), ("Tool Executions", "1", "#d29922")]
for i, (label, val, col) in enumerate(metrics):
    bx = 0.7 + i * 1.95
    ax.add_patch(patches.Rectangle((bx, 5.3), 1.8, 0.8, facecolor="#21262d", edgecolor="#30363d", lw=1))
    ax.text(bx + 0.1, 5.85, label, color="#8b949e", fontsize=8)
    ax.text(bx + 0.1, 5.5, val, color=col, fontsize=12, weight="bold")

# Timeline event cards
events = [
    ("[ROUTER] Contextual Route Selected: RAG", "Features: {query_len: 42, has_file: True} -> Action: RAG (LinUCB)", "#1f6feb"),
    ("[INGESTION] Document Chunked & Embedded", "Parsed lecture_notes.pdf (14 pages, 28 chunks embedded into ChromaDB)", "#238636"),
    ("[PLANNER] Reasoning over retrieved context", "Evaluating semantic match for: 'Reinforcement learning loss formulation'", "#8957e5"),
    ("[ASSISTANT] Generated grounded response", "Response generated with 3 citations. Latency: 420ms (Ollama Qwen2.5-7B)", "#3fb950"),
]
for j, (title, desc, bar_col) in enumerate(events):
    ey = 4.3 - j * 0.95
    ax.add_patch(patches.Rectangle((0.7, ey), 5.7, 0.8, facecolor="#21262d", edgecolor="#30363d", lw=1))
    ax.add_patch(patches.Rectangle((0.7, ey), 0.12, 0.8, facecolor=bar_col, edgecolor="none"))
    ax.text(0.95, ey + 0.52, title, color="#ffffff", fontsize=9, weight="bold")
    ax.text(0.95, ey + 0.22, desc, color="#8b949e", fontsize=8)

# Right Column: Chat Interface
ax.add_patch(patches.Rectangle((7.3, 0.4), 6.3, 6.6, facecolor="#161b22", edgecolor="#30363d", lw=1.5))
ax.text(7.6, 6.6, "CHAT WITH PERSONAL DIGITAL TWIN", color="#58a6ff", fontsize=11, weight="bold")
ax.text(7.6, 6.3, "Private local assistant grounded in your notes", color="#8b949e", fontsize=9)

# Chat messages
# User bubble
ax.add_patch(patches.Rectangle((8.6, 5.2), 4.7, 0.8, facecolor="#1f6feb", edgecolor="none"))
ax.text(8.8, 5.65, "User (Karim)", color="#ffffff", fontsize=9, weight="bold")
ax.text(8.8, 5.35, "What did my notes say about the DPO loss function?", color="#ffffff", fontsize=8.5)

# Assistant bubble
ax.add_patch(patches.Rectangle((7.6, 2.5), 5.7, 2.4, facecolor="#21262d", edgecolor="#30363d", lw=1))
ax.text(7.8, 4.6, "Assistant MARL", color="#3fb950", fontsize=9, weight="bold")
resp_lines = [
    "According to your ingested notes (lecture_notes.pdf, p. 12):",
    "- DPO bypasses training an explicit reward model.",
    "- Directly optimizes the policy with reference model:",
    "  L_DPO = -E[log sigma(beta * log(pi(y_w|x)/pi_ref) - beta * log(pi(y_l|x)/pi_ref))]",
    "- Groundedness score: 0.94 | Local citations: 2 references",
]
for k, line in enumerate(resp_lines):
    ax.text(7.8, 4.25 - k * 0.32, line, color="#e6edf3", fontsize=8)

# Feedback buttons
ax.add_patch(patches.Rectangle((7.8, 1.8), 0.8, 0.4, facecolor="#238636", edgecolor="none"))
ax.text(8.2, 2.0, "[+] Up", color="#ffffff", fontsize=8, weight="bold", ha="center", va="center")
ax.add_patch(patches.Rectangle((8.8, 1.8), 0.8, 0.4, facecolor="#da3633", edgecolor="none"))
ax.text(9.2, 2.0, "[-] Down", color="#ffffff", fontsize=8, weight="bold", ha="center", va="center")

# Chat input bar at bottom
ax.add_patch(patches.Rectangle((7.6, 0.7), 5.7, 0.6, facecolor="#0d1117", edgecolor="#30363d", lw=1))
ax.text(7.8, 1.0, "Ask a question or request a task...", color="#8b949e", fontsize=8.5, va="center")
ax.text(13.0, 1.0, "->", color="#58a6ff", fontsize=11, weight="bold", va="center")

plt.tight_layout()
plt.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor(), edgecolor="none")
plt.close()
print(f"Clean UI screenshot saved to {output_path}")
