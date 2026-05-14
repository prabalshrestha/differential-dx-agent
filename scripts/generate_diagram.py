"""Generate architecture diagram for the Patient Triage & Medical Literature Diagnostic Panel."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(18, 20))
ax.set_xlim(0, 18)
ax.set_ylim(5.2, 24)
ax.axis("off")
fig.patch.set_facecolor("#FAFAFA")

# ── colour palette ──────────────────────────────────────────────────
C_INPUT   = "#D6EAF8"   # light blue
C_INTAKE  = "#D5F5E3"   # light green
C_RAG     = "#FEF9E7"   # light yellow
C_DIAG_A  = "#EBF5FB"   # pale blue
C_DIAG_B  = "#FDEDEC"   # pale pink
C_ATTEND  = "#EAF4FB"   # sky blue
C_HITL    = "#FCF3CF"   # gold
C_TOOLS   = "#F9EBEA"   # salmon
C_REPORT  = "#D5F5E3"   # green
C_RAG_BOX = "#FDFEFE"   # near-white for RAG sidebar
BORDER    = "#555555"
ARROW     = "#444444"
TOOL_CLR  = "#922B21"

def box(x, y, w, h, color, label, sublabel=None, fontsize=13, border=BORDER, radius=0.4):
    rect = FancyBboxPatch((x, y), w, h,
                          boxstyle=f"round,pad=0.05,rounding_size={radius}",
                          linewidth=1.4, edgecolor=border, facecolor=color, zorder=3)
    ax.add_patch(rect)
    cy = y + h / 2 + (0.18 if sublabel else 0)
    ax.text(x + w / 2, cy, label, ha="center", va="center",
            fontsize=fontsize, fontweight="bold", zorder=4, color="#1A1A1A")
    if sublabel:
        ax.text(x + w / 2, y + h / 2 - 0.28, sublabel, ha="center", va="center",
                fontsize=8.2, color="#555555", zorder=4, style="italic")

def diamond(x, y, w, h, color, label, sublabel=None):
    cx, cy = x + w / 2, y + h / 2
    dx, dy = w / 2, h / 2
    poly = plt.Polygon([[cx, cy + dy], [cx + dx, cy], [cx, cy - dy], [cx - dx, cy]],
                        closed=True, facecolor=color, edgecolor=BORDER, linewidth=1.4, zorder=3)
    ax.add_patch(poly)
    ax.text(cx, cy + (0.2 if sublabel else 0), label, ha="center", va="center",
            fontsize=13, fontweight="bold", zorder=4)
    if sublabel:
        ax.text(cx, cy - 0.28, sublabel, ha="center", va="center",
                fontsize=8, color="#555555", zorder=4, style="italic")

def arrow(x1, y1, x2, y2, label="", color=ARROW, lw=1.6):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color,
                                lw=lw, mutation_scale=16),
                zorder=5)
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx + 0.12, my, label, fontsize=7.8, color="#666666", va="center")

def curved_arrow(x1, y1, x2, y2, label="", color="#C0392B"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle="-|>", color=color, lw=1.8, mutation_scale=16,
                    connectionstyle="arc3,rad=-0.45"),
                zorder=5)
    if label:
        ax.text((x1 + x2) / 2 - 1.9, (y1 + y2) / 2, label,
                fontsize=8, color=color, va="center", ha="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=1))

# ── Title ────────────────────────────────────────────────────────────
ax.text(9, 23.4, "Patient Triage & Medical Literature Diagnostic Panel",
        ha="center", va="center", fontsize=15, fontweight="bold", color="#1A1A1A")
ax.text(9, 22.9, "Multi-Agent Architecture  ·  LangGraph  ·  RAG  ·  HITL",
        ha="center", va="center", fontsize=9.5, color="#666666")

# ── Layout: centre column x=6.5..11.5, RAG sidebar x=0.3..4.4, State panel x=13.3..17.5
CX = 9.0   # centre of main column

# Patient input
box(6.5, 21.6, 5.0, 0.8, C_INPUT, "Patient Free-Text Narrative",
    sublabel="Free-text symptom description")

# Intake
box(6.5, 20.0, 5.0, 1.2, C_INTAKE, "Intake Agent",
    sublabel="gemini-3.1-flash-lite-preview  |  temp 0.0  →  structured JSON")
arrow(CX, 21.6, CX, 21.2)
ax.text(CX + 0.15, 21.42, "raw narrative", fontsize=7.5, color="#666")

# RAG sidebar — kept narrow on the far left (ends at x=3.8), moved up
rag_panel = FancyBboxPatch((0.2, 17.6), 3.6, 3.2,
    boxstyle="round,pad=0.05,rounding_size=0.3",
    linewidth=1.2, edgecolor="#AAB7B8", facecolor=C_RAG_BOX,
    linestyle="dashed", zorder=2)
ax.add_patch(rag_panel)
ax.text(2.0, 20.6, "RAG Pipeline", ha="center", fontsize=9.5,
        fontweight="bold", color="#7D6608")
ax.text(2.0, 20.2, "Corpus: ~20 PubMed abstracts", ha="center", fontsize=8.0, color="#555")
ax.text(2.0, 19.85, "(NCBI Entrez E-utilities)", ha="center", fontsize=7.5, color="#888", style="italic")
ax.text(2.0, 19.5, "Embedding: gemini-embedding-001", ha="center", fontsize=8.0, color="#555")
ax.text(2.0, 19.15, "Vector Store: ChromaDB (local)", ha="center", fontsize=8.0, color="#555")
ax.text(2.0, 18.8, "Chunking: size=400  overlap=50", ha="center", fontsize=7.5, color="#888", style="italic")
ax.text(2.0, 18.45, "Retrieval: top-5 cosine sim", ha="center", fontsize=8.0, color="#555")
ax.text(2.0, 17.95, "→ injected into Diag A & B", ha="center", fontsize=7.8,
        color="#7D6608", style="italic")

# RAG retrieval node
box(6.5, 18.5, 5.0, 1.1, C_RAG,
    "RAG Retrieval Node",
    sublabel="Similarity search  →  top-5 literature chunks")
arrow(CX, 20.0, CX, 19.6)
ax.text(CX + 0.15, 19.82, "structured symptoms", fontsize=7.5, color="#666")

# Arrow from RAG panel into retrieval node
arrow(3.8, 19.0, 6.5, 19.05, color="#7D6608")
ax.text(4.4, 19.2, "literature\nchunks", fontsize=7.5, color="#7D6608", ha="center")

# parallel label
ax.text(CX, 18.28, "— parallel fan-out —", ha="center", fontsize=8, color="#7F8C8D", style="italic")

# Diagnosticians — A starts at x=4.3 (clear of RAG sidebar which ends at 3.8)
box(4.3, 16.7, 4.5, 1.4, C_DIAG_A, "Diagnostician A",
    sublabel="gemini-3.1-flash-lite-preview  |  temp 0.1\nProposes primary diagnosis + supporting criteria")
box(9.2, 16.7, 4.5, 1.4, C_DIAG_B, "Diagnostician B  —  Skeptic",
    sublabel="gemini-3.1-flash-lite-preview  |  temp 0.2\nChallenges Dx A, proposes alternative diagnosis")

# Diag A centre = 6.55, Diag B centre = 11.45
arrow(7.8, 18.5, 6.55, 18.1)
arrow(10.2, 18.5, 11.45, 18.1)
ax.text(6.7, 18.1, "symptoms + RAG", fontsize=7.5, color="#666")
ax.text(10.3, 18.1, "symptoms + RAG", fontsize=7.5, color="#666")

# fan-in label
ax.text(CX, 16.5, "— fan-in —", ha="center", fontsize=8, color="#7F8C8D", style="italic")

# Attending
box(6.5, 14.8, 5.0, 1.35, C_ATTEND, "Attending Agent",
    sublabel="gemini-3.1-flash-lite-preview  |  temp 0.1\nSynthesizes debate  →  SOAP clinical note")
arrow(6.55, 16.7, 7.5, 16.15)
arrow(11.45, 16.7, 10.5, 16.15)
ax.text(6.2, 16.35, "diagnosis_a", fontsize=7.5, color="#666")
ax.text(10.5, 16.35, "diagnosis_b", fontsize=7.5, color="#666")

# HITL
diamond(6.5, 12.7, 5.0, 1.75, C_HITL, "Human-in-the-Loop",
        sublabel="Physician reviews clinical note")
arrow(CX, 14.8, CX, 14.45)
ax.text(CX + 0.15, 14.64, "SOAP note + diagnosis", fontsize=7.5, color="#666")

# rejected loop
curved_arrow(6.5, 13.6, 7.0, 15.5,
             label="Rejected (with feedback)\nmax 3 iterations", color="#C0392B")

# Tools node
box(6.5, 10.7, 5.0, 1.4, C_TOOLS, "Tools Node",
    sublabel="Called after physician approval")
arrow(CX, 12.7, CX, 12.1)
ax.text(CX + 0.15, 12.42, "Approved", fontsize=7.8, color="#27AE60", fontweight="bold")

# Tool sub-boxes
box(2.8, 9.0, 4.6, 1.2, "#FADBD8", "ClinicalTrials.gov API",
    sublabel="Recruiting trials for final Dx  |  no key required")
box(10.6, 9.0, 4.6, 1.2, "#FADBD8", "OpenFDA Drug Safety API",
    sublabel="Adverse events per medication  |  no key required")
arrow(7.5, 10.7, 5.1, 10.2)
arrow(10.5, 10.7, 12.9, 10.2)
ax.text(5.6, 10.55, "final_diagnosis", fontsize=7.5, color="#666")
ax.text(10.3, 10.55, "medications", fontsize=7.5, color="#666")

# Final report
box(6.5, 7.2, 5.0, 1.35, C_REPORT, "Final Report",
    sublabel="SOAP note  ·  Trials  ·  Drug safety  ·  PDF export")
arrow(5.1, 9.0, 7.3, 8.55)
arrow(12.9, 9.0, 10.7, 8.55)

# ── Colour legend (tight below Final Report) ─────────────────────────
leg_x, leg_y = 0.4, 6.3
items = [
    (C_INTAKE, "Agent node"),
    (C_RAG,    "RAG node"),
    (C_HITL,   "HITL checkpoint"),
    (C_TOOLS,  "Tool invocation"),
    (C_REPORT, "Output"),
]
ax.text(leg_x, leg_y + 0.65, "Legend", fontsize=8.5, fontweight="bold", color="#444")
for i, (color, label) in enumerate(items):
    rect = FancyBboxPatch((leg_x + i * 3.1, leg_y), 0.48, 0.42,
                          boxstyle="round,pad=0.02", linewidth=1,
                          edgecolor=BORDER, facecolor=color, zorder=3)
    ax.add_patch(rect)
    ax.text(leg_x + i * 3.1 + 0.6, leg_y + 0.21, label,
            fontsize=8.2, va="center", color="#333")

plt.tight_layout(pad=0)
out = "/Users/prabalshrestha/Documents/BSU/ai-agent-cs-597/final-project/diagram.png"
plt.savefig(out, dpi=180, bbox_inches="tight", facecolor="#FAFAFA")
print(f"Saved: {out}")
