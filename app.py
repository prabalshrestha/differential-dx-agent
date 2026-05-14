"""
Patient Triage & Medical Literature Diagnostic Panel
Streamlit web UI — wraps the same LangGraph graph as main.py.

Run: streamlit run app.py
"""
import uuid
import io
from dotenv import load_dotenv

load_dotenv()

import streamlit as st
from fpdf import FPDF
from langgraph.types import Command
from src.graph.workflow import get_graph
from src.config import MAX_HITL_ITERATIONS

SAMPLE_NARRATIVE = (
    "Patient is a 32-year-old woman presenting with a 6-month history of joint pain and "
    "morning stiffness lasting more than 1 hour, primarily in her hands, wrists, and knees. "
    "She reports persistent fatigue and has noticed a butterfly-shaped rash across her cheeks "
    "and nose that worsens with sun exposure. She also mentions occasional chest pain and "
    "episodes of hair loss over the past 3 months. Lab results show a positive ANA (1:320), "
    "low complement levels (C3, C4), and mild thrombocytopenia. She has no significant prior "
    "diagnoses. She is currently taking ibuprofen for pain management. Family history is "
    "notable for her mother having an autoimmune condition (unspecified)."
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_interrupt_value(graph, config):
    """Return the interrupt payload if the graph is paused, else None."""
    state = graph.get_state(config)
    if not state.next:
        return None
    for task in state.tasks:
        if hasattr(task, "interrupts") and task.interrupts:
            return task.interrupts[0].value
    return None


def _scroll_to_top():
    if st.session_state.pop("_scroll_top", False):
        st.components.v1.html(
            """
            <script>
                function doScroll() {
                    var p = window.parent;
                    p.scrollTo(0, 0);
                    p.document.documentElement.scrollTop = 0;
                    p.document.body.scrollTop = 0;
                    var selectors = [
                        '[data-testid="stMain"]',
                        '[data-testid="stAppViewContainer"]',
                        '[data-testid="stMainBlockContainer"]',
                        '.stApp',
                        '.main'
                    ];
                    selectors.forEach(function(s) {
                        var el = p.document.querySelector(s);
                        if (el) el.scrollTop = 0;
                    });
                }
                doScroll();
                setTimeout(doScroll, 150);
                setTimeout(doScroll, 500);
            </script>
            """,
            height=0,
        )


def init_session():
    if "stage" not in st.session_state:
        st.session_state.stage = "input"
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = None
    if "config" not in st.session_state:
        st.session_state.config = None
    if "graph_values" not in st.session_state:
        st.session_state.graph_values = {}


def reset_session():
    for key in ["stage", "thread_id", "config", "graph_values"]:
        st.session_state.pop(key, None)
    st.rerun()


# ---------------------------------------------------------------------------
# Stage renderers
# ---------------------------------------------------------------------------

def render_input():
    st.subheader("Patient Narrative")
    narrative = st.text_area(
        "Enter the free-text patient narrative:",
        value=SAMPLE_NARRATIVE,
        height=220,
        key="narrative_input",
    )

    if st.button("Run Diagnosis", type="primary"):
        thread_id = f"patient-{uuid.uuid4().hex[:8]}"
        config = {"configurable": {"thread_id": thread_id}}
        st.session_state.thread_id = thread_id
        st.session_state.config = config

        graph = get_graph()
        with st.spinner("Running diagnostic pipeline… (this may take 30–60 seconds)"):
            graph.invoke({"patient_narrative": narrative}, config=config)

        # Snapshot state and decide next stage
        state = graph.get_state(config)
        st.session_state.graph_values = dict(state.values)

        interrupt = get_interrupt_value(graph, config)
        if interrupt:
            st.session_state.stage = "hitl"
        else:
            st.session_state.stage = "done"
        st.rerun()


def render_diagnostician_panel(values: dict):
    dx_a = values.get("diagnosis_a") or {}
    dx_b = values.get("diagnosis_b") or {}

    with st.expander("Structured Symptoms (Intake Agent)", expanded=False):
        symptoms = values.get("structured_symptoms") or {}
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"**Age:** {symptoms.get('age', '—')}")
            st.markdown(f"**Gender:** {symptoms.get('gender', '—')}")
            st.markdown(f"**Chief Complaint:** {symptoms.get('chief_complaint', '—')}")
            st.markdown(f"**Duration:** {symptoms.get('symptom_duration', '—')}")
        with col2:
            meds = symptoms.get("current_medications") or []
            st.markdown(f"**Medications:** {', '.join(meds) if meds else '—'}")
            hx = symptoms.get("prior_diagnoses") or []
            st.markdown(f"**Prior Diagnoses:** {', '.join(hx) if hx else '—'}")
        symptom_list = symptoms.get("symptoms") or []
        if symptom_list:
            st.markdown("**Symptoms:**")
            for s in symptom_list:
                name = s.get("name", "")
                dur = s.get("duration", "")
                sev = s.get("severity", "")
                st.markdown(f"- {name} ({sev}, {dur})" if dur or sev else f"- {name}")

    st.subheader("Diagnostic Debate")
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("**Diagnostician A — Primary**")
        if dx_a:
            conf = dx_a.get("confidence_level", "")
            label = f"🔵 {dx_a.get('primary_diagnosis', 'N/A')}"
            if conf:
                label += f"  `{conf}`"
            st.info(label)
            with st.expander("Reasoning & Evidence", expanded=True):
                st.markdown(dx_a.get("reasoning", ""))
                criteria = dx_a.get("supporting_criteria") or []
                if criteria:
                    st.markdown("**Supporting Criteria:**")
                    for c in criteria:
                        st.markdown(f"- {c}")
                labs = dx_a.get("recommended_labs") or []
                if labs:
                    st.markdown("**Recommended Labs:**")
                    for lab in labs:
                        st.markdown(f"- {lab}")
        else:
            st.info("Awaiting output…")

    with col_b:
        st.markdown("**Diagnostician B — Skeptic**")
        if dx_b:
            conf = dx_b.get("confidence_level", "")
            label = f"🔴 {dx_b.get('alternative_diagnosis', 'N/A')}"
            if conf:
                label += f"  `{conf}`"
            st.warning(label)
            with st.expander("Counter-Argument & Evidence", expanded=True):
                st.markdown(dx_b.get("reasoning", ""))
                weaknesses = dx_b.get("weaknesses_in_primary") or []
                if weaknesses:
                    st.markdown("**Weaknesses in Primary Dx:**")
                    for w in weaknesses:
                        st.markdown(f"- {w}")
                criteria = dx_b.get("supporting_criteria_for_alternative") or []
                if criteria:
                    st.markdown("**Supporting Criteria for Alternative:**")
                    for c in criteria:
                        st.markdown(f"- {c}")
        else:
            st.warning("Awaiting output…")


def render_hitl(values: dict):
    _scroll_to_top()
    render_diagnostician_panel(values)

    st.divider()

    attending = values.get("attending_output") or {}
    iteration = values.get("iteration_count", 0)
    prev_feedback = values.get("human_feedback", "")

    st.subheader("Attending Physician's Clinical Note")

    badge_col, _ = st.columns([2, 5])
    with badge_col:
        if iteration > 0:
            st.markdown(f"**Revision {iteration} of {MAX_HITL_ITERATIONS}**")
            if prev_feedback:
                st.caption(f"Previous feedback: _{prev_feedback}_")
        else:
            st.markdown("**Initial Draft**")

    final_dx = attending.get("final_diagnosis", "N/A")
    st.markdown(f"### Diagnosis: {final_dx}")

    differentials = attending.get("differential_diagnoses") or []
    if differentials:
        st.markdown("**Differential Diagnoses:**")
        for d in differentials:
            st.markdown(f"- {d}")

    clinical_note = attending.get("clinical_note", "")
    st.markdown("**SOAP Clinical Note:**")
    with st.container(border=True):
        st.markdown(clinical_note)

    next_steps = attending.get("recommended_next_steps") or []
    if next_steps:
        with st.expander("Recommended Next Steps", expanded=False):
            for step in next_steps:
                st.markdown(f"- {step}")

    if iteration >= MAX_HITL_ITERATIONS - 1 and iteration > 0:
        st.warning(
            f"Maximum revision limit ({MAX_HITL_ITERATIONS}) reached on next rejection — "
            "the note will be auto-approved."
        )

    st.divider()
    st.subheader("Physician Review")

    with st.form("hitl_form"):
        choice = st.radio(
            "Your decision:",
            options=["Approve this clinical note", "Request Revision"],
            index=0,
        )
        feedback = st.text_area(
            "Feedback for revision (required if requesting revision):",
            placeholder="e.g. Please elaborate on the reasoning for ruling out RA...",
            height=100,
            disabled=(choice == "Approve this clinical note"),
        )
        submitted = st.form_submit_button("Submit Decision", type="primary")

    if submitted:
        approved = choice == "Approve this clinical note"
        if not approved and not feedback.strip():
            st.error("Please provide feedback when requesting a revision.")
            return

        resume_value = {"approved": approved, "feedback": feedback.strip() if not approved else ""}

        graph = get_graph()
        with st.spinner("Processing physician decision…"):
            graph.invoke(Command(resume=resume_value), config=st.session_state.config)

        state = graph.get_state(st.session_state.config)
        st.session_state.graph_values = dict(state.values)

        interrupt = get_interrupt_value(graph, st.session_state.config)
        if interrupt:
            st.session_state.stage = "hitl"
        else:
            st.session_state.stage = "done"
        st.session_state["_scroll_top"] = True
        st.rerun()


def render_done(values: dict):
    _scroll_to_top()
    attending = values.get("attending_output") or {}
    trials = values.get("clinical_trials") or []
    drug_safety = values.get("drug_safety") or []

    # Generate PDF once and cache in session state
    if "_cached_pdf" not in st.session_state:
        st.session_state["_cached_pdf"] = _build_export_pdf(attending, trials, drug_safety)
    pdf_bytes = st.session_state["_cached_pdf"]

    # ── Header ──────────────────────────────────────────────────────────────
    st.success("Diagnosis approved — final report ready.")
    header_col, export_col = st.columns([5, 1], vertical_alignment="bottom")
    with header_col:
        st.title(attending.get("final_diagnosis", "Final Diagnosis"))
    with export_col:
        st.download_button(
            label="📄 Export Report",
            data=pdf_bytes,
            file_name="diagnostic_report.pdf",
            mime="application/pdf",
            key="export_top",
        )

    st.markdown(
        """
        <style>
        .st-key-export_top {
            display: flex !important;
            justify-content: flex-end !important;
            width: 100% !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # ── SOAP Clinical Note ───────────────────────────────────────────────────
    st.subheader("SOAP Clinical Note")
    with st.container(border=True):
        st.markdown(attending.get("clinical_note", ""))

    # ── Reasoning ───────────────────────────────────────────────────────────
    reasoning = attending.get("reasoning", "")
    if reasoning:
        with st.expander("Attending's Reasoning", expanded=False):
            st.markdown(reasoning)

    # ── Next Steps + Medications ─────────────────────────────────────────────
    next_steps = attending.get("recommended_next_steps") or []
    medications = attending.get("recommended_medications") or []

    col_steps, col_meds = st.columns(2)
    with col_steps:
        st.subheader("Recommended Next Steps")
        if next_steps:
            for step in next_steps:
                st.markdown(f"- {step}")
        else:
            st.caption("None specified.")

    with col_meds:
        st.subheader("Recommended Medications")
        if medications:
            for med in medications:
                st.markdown(f"- {med}")
        else:
            st.caption("None specified.")

    # ── Differential Diagnoses ───────────────────────────────────────────────
    differentials = attending.get("differential_diagnoses") or []
    if differentials:
        st.subheader("Differential Diagnoses")
        with st.container(border=True):
            for d in differentials:
                st.markdown(f"- {d}")

    st.divider()

    # ── Clinical Trials ──────────────────────────────────────────────────────
    st.subheader(f"Relevant Clinical Trials ({len([t for t in trials if 'error' not in t])} found)")
    if trials:
        valid = [t for t in trials if "error" not in t]
        if valid:
            for t in valid:
                nct_id = t.get("nct_id", "")
                url = f"https://clinicaltrials.gov/study/{nct_id}" if nct_id else None
                with st.container(border=True):
                    title_col, link_col = st.columns([5, 1], vertical_alignment="center")
                    with title_col:
                        st.markdown(f"**[{nct_id}]** {t.get('title')}")
                    with link_col:
                        if url:
                            st.markdown(
                                f"<div style='text-align:right'><a href='{url}' target='_blank'>🔗 View Trial</a></div>",
                                unsafe_allow_html=True,
                            )
                    col_status, col_phase = st.columns(2)
                    with col_status:
                        st.markdown(f"**Status:** `{t.get('status', '—')}`")
                    with col_phase:
                        st.markdown(f"**Phase:** `{t.get('phase', '—')}`")
                    summary = t.get("summary", "")
                    if summary:
                        st.caption(summary[:250] + ("…" if len(summary) > 250 else ""))
        else:
            st.caption("No trial data returned.")
    else:
        st.caption("No trials queried.")

    # ── Drug Safety ──────────────────────────────────────────────────────────
    st.subheader(f"Drug Safety — OpenFDA ({len(drug_safety)} drug(s) checked)")
    if drug_safety:
        for ds in drug_safety:
            label = ds.get("drug_label") or ds.get("drug", "Unknown")
            with st.container(border=True):
                st.markdown(f"**{label}**")
                if "error" in ds:
                    st.caption(ds["error"])
                else:
                    st.caption("Adverse event data available via OpenFDA.")
    else:
        st.caption("No drug safety data available.")

    st.divider()

    # ── Export (bottom) ───────────────────────────────────────────────────────
    pdf_bytes = st.session_state.get("_cached_pdf")
    st.download_button(
        label="📄 Export Report",
        data=pdf_bytes,
        file_name="diagnostic_report.pdf",
        mime="application/pdf",
        key="export_bottom",
    )

    st.divider()
    if st.button("Start New Patient", type="secondary"):
        reset_session()


def _sanitize(text: str) -> str:
    subs = [
        (u"—", "--"), (u"–", "-"),
        (u"'", "'"), (u"'", "'"),
        (u""", '"'), (u""", '"'),
        (u"•", "-"), (u"·", "-"),
        (u"…", "..."),
    ]
    for ch, sub in subs:
        text = text.replace(ch, sub)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _build_export_pdf(attending: dict, trials: list, drug_safety: list) -> bytes:
    LEFT = 20
    RIGHT = 20
    W = 210 - LEFT - RIGHT  # usable width on A4

    pdf = FPDF()
    pdf.set_margins(LEFT, 20, RIGHT)
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    def h1(text):
        pdf.set_x(LEFT)
        pdf.set_font("Helvetica", "B", 16)
        pdf.set_text_color(30, 30, 30)
        pdf.multi_cell(W, 8, _sanitize(text))
        pdf.ln(2)

    def h2(text):
        pdf.set_x(LEFT)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(50, 50, 50)
        pdf.multi_cell(W, 7, _sanitize(text))
        pdf.ln(1)

    def body(text):
        pdf.set_x(LEFT)
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(60, 60, 60)
        pdf.multi_cell(W, 6, _sanitize(text or ""))
        pdf.ln(1)

    def bullet(text):
        pdf.set_x(LEFT)
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(60, 60, 60)
        pdf.multi_cell(W, 6, "  - " + _sanitize(text or ""))

    def divider():
        y = pdf.get_y() + 2
        pdf.set_draw_color(200, 200, 200)
        pdf.line(LEFT, y, LEFT + W, y)
        pdf.ln(5)

    # ── Title ────────────────────────────────────────────────────────────────
    pdf.set_x(LEFT)
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(20, 20, 20)
    pdf.multi_cell(W, 10, "Diagnostic Report")
    pdf.set_x(LEFT)
    pdf.set_font("Helvetica", "I", 11)
    pdf.set_text_color(100, 100, 100)
    pdf.multi_cell(W, 6, "Patient Triage & Medical Literature Diagnostic Panel")
    pdf.ln(4)
    divider()

    # ── Final diagnosis ───────────────────────────────────────────────────────
    h1(attending.get("final_diagnosis", "N/A"))
    pdf.ln(2)
    divider()

    # ── SOAP note ─────────────────────────────────────────────────────────────
    h2("SOAP Clinical Note")
    body(attending.get("clinical_note", ""))
    divider()

    # ── Reasoning ─────────────────────────────────────────────────────────────
    reasoning = attending.get("reasoning", "")
    if reasoning:
        h2("Attending's Reasoning")
        body(reasoning)
        divider()

    # ── Next steps ────────────────────────────────────────────────────────────
    next_steps = attending.get("recommended_next_steps") or []
    if next_steps:
        h2("Recommended Next Steps")
        for step in next_steps:
            bullet(step)
        pdf.ln(2)

    # ── Medications ───────────────────────────────────────────────────────────
    medications = attending.get("recommended_medications") or []
    if medications:
        h2("Recommended Medications")
        for med in medications:
            bullet(med)
        pdf.ln(2)

    if next_steps or medications:
        divider()

    # ── Differentials ─────────────────────────────────────────────────────────
    differentials = attending.get("differential_diagnoses") or []
    if differentials:
        h2("Differential Diagnoses")
        for d in differentials:
            bullet(d)
        divider()

    # ── Clinical trials ───────────────────────────────────────────────────────
    valid_trials = [t for t in trials if "error" not in t]
    if valid_trials:
        h2("Relevant Clinical Trials")
        for t in valid_trials:
            nct_id = t.get("nct_id", "")
            pdf.set_x(LEFT)
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(40, 40, 40)
            pdf.multi_cell(W, 6, _sanitize(f"[{nct_id}] {t.get('title', '')}"))
            body(f"Status: {t.get('status', '--')}  |  Phase: {t.get('phase', '--')}")
            if nct_id:
                url = f"https://clinicaltrials.gov/study/{nct_id}"
                pdf.set_x(LEFT)
                pdf.set_font("Helvetica", "U", 10)
                pdf.set_text_color(0, 102, 204)
                pdf.cell(0, 6, url, link=url, ln=True)
                pdf.set_text_color(60, 60, 60)
            summary = t.get("summary", "")
            if summary:
                body(summary[:400])
            pdf.ln(2)
        divider()

    # ── Drug safety ───────────────────────────────────────────────────────────
    if drug_safety:
        h2("Drug Safety (OpenFDA)")
        for ds in drug_safety:
            label = ds.get("drug_label") or ds.get("drug", "Unknown")
            if "error" in ds:
                bullet(f"{label}: {ds['error']}")
            else:
                bullet(f"{label}: Adverse event data found.")

    buf = io.BytesIO()
    pdf.output(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(
        page_title="Medical Diagnostic Panel",
        page_icon="🏥",
        layout="wide",
    )

    st.title("Patient Triage & Medical Literature Diagnostic Panel")
    st.caption("CS 497/597 Final Project · Prabal Shrestha · Boise State University, Spring 2026")

    init_session()

    stage = st.session_state.stage
    values = st.session_state.graph_values

    if stage == "input":
        render_input()
    elif stage == "hitl":
        render_hitl(values)
    elif stage == "done":
        render_done(values)


if __name__ == "__main__":
    main()
