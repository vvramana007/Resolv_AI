"""ResolvAI - Proactive IT Support Agent (Hugging Face Space)."""
import os, time
import gradio as gr
import chromadb
from google import genai
from google.genai import types

client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY", ""))
EMBED_MODEL = "gemini-embedding-001"
GEN_MODEL = "gemini-2.5-flash-lite"   # generous free-tier limits

collection = chromadb.PersistentClient(path="resolvai_chroma").get_collection("tickets")
KB_TEXT = open("resolvai_knowledge_base.md").read() if os.path.exists("resolvai_knowledge_base.md") else "_Knowledge base not found._"


FALLBACK_MODEL = "gemini-2.5-flash"   # used if the primary model is overloaded

def gen(prompt, tries=5):
    """Generate text; retry on transient 429/503, then fall back to a second model."""
    last = None
    for model in (GEN_MODEL, FALLBACK_MODEL):
        for i in range(tries):
            try:
                return client.models.generate_content(model=model, contents=prompt).text
            except Exception as e:
                last = e
                if "429" in str(e) or "503" in str(e):
                    time.sleep(min(2 ** i, 8))
                else:
                    raise
    raise last


def retrieve(problem):
    qv = client.models.embed_content(
        model=EMBED_MODEL, contents=[problem],
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    ).embeddings[0].values
    res = collection.query(query_embeddings=[qv], n_results=3)
    return "\n\n".join("Problem: " + d.replace("\n", " ")[:250] + "\nTeam: " + m["queue"]
                       for d, m in zip(res["documents"][0], res["metadatas"][0]))


def triage(problem):
    return gen("Classify this IT ticket on ONE line exactly as: "
               "Category: <Auto-resolvable | Needs routing | Novel> | Team: <team>.\n\nTicket: " + problem[:600]).strip()


def solve(problem):
    ctx = retrieve(problem)
    return gen("You are ResolvAI, a calm enterprise IT support assistant. Using these similar past tickets as "
               "context, write ONE clear, step-by-step solution. If the request is clearly outside IT (HR, "
               "furniture), say it should be escalated and name the likely team. Do not invent unsupported steps."
               "\n\nSimilar past tickets:\n" + ctx + "\n\nUser problem: " + problem)


def assist(problem):
    if not problem or not problem.strip():
        return "Please describe your IT problem.", "", ""
    try:
        t = triage(problem)
        s = solve(problem)
        return t, s, s
    except Exception as e:
        msg = "Something went wrong calling Gemini:\n\n`" + str(e)[:400] + "`"
        return "Error - see solution panel", msg, ""


def translate(text, language):
    if not text or not text.strip():
        return "Get a solution first, then translate it."
    try:
        return gen(f"Translate the following IT support message into {language}. Keep it clear and "
                   f"professional. Return only the translation.\n\n{text}")
    except Exception as e:
        return "Translation error: `" + str(e)[:300] + "`"


HEADER = """
<div style='text-align:center; padding:18px; background:linear-gradient(90deg,#0b3d91,#008abc);
            border-radius:12px; color:white; margin-bottom:8px;'>
  <h1 style='margin:0; font-size:28px;'>ResolvAI</h1>
  <p style='margin:6px 0 0; font-size:15px; opacity:.95;'>
     A proactive, multi-agent IT support assistant - triage, solve, translate, and auto-knowledge.</p>
</div>
"""

with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue"), title="ResolvAI") as demo:
    gr.HTML(HEADER)
    with gr.Tab("Support Assistant"):
        with gr.Row():
            with gr.Column(scale=3):
                inp = gr.Textbox(label="Describe your IT problem", lines=4,
                                 placeholder="e.g., Our EMR system is down and clinicians cannot access records.")
                btn = gr.Button("Get Solution", variant="primary", size="lg")
                gr.Examples(examples=[
                    ["Our EMR system is down and clinicians cannot access patient records."],
                    ["My Logitech keyboard keeps disconnecting when I use our SaaS apps."],
                    ["We've detected a possible security breach affecting our hospital systems."],
                    ["My office chair is broken and I need a new one."]], inputs=inp)
            with gr.Column(scale=4):
                triage_out = gr.Textbox(label="Triage", interactive=False)
                sol_out = gr.Markdown(label="Suggested solution")
        sol_state = gr.State("")
        btn.click(assist, inputs=inp, outputs=[triage_out, sol_out, sol_state])
        gr.Markdown("### Translate the solution")
        with gr.Row():
            lang = gr.Dropdown(["German", "Spanish", "French", "Hindi", "Telugu", "Japanese", "Arabic"],
                               value="German", label="Language", scale=2)
            tbtn = gr.Button("Translate", scale=1)
        trans_out = gr.Markdown()
        tbtn.click(translate, inputs=[sol_state, lang], outputs=trans_out)
    with gr.Tab("Knowledge Base (auto-generated)"):
        gr.Markdown(KB_TEXT)
    with gr.Tab("About"):
        gr.Markdown(
            "### How ResolvAI works\n"
            "1. **Triage agent** classifies the ticket and routes it to the right team.\n"
            "2. **Memory + retrieval** finds the most similar past resolved tickets.\n"
            "3. **Solver** writes a grounded, step-by-step fix - or escalates honestly when unsure.\n"
            "4. **Problem discovery** clusters the whole backlog and auto-writes the knowledge base.\n\n"
            "### Results\n"
            "- Answer quality (AI-judged): groundedness 5.0/5, helpfulness 4.8/5\n"
            "- Routing: 67% to the correct team function\n"
            "- Top 5 recurring problems cover ~65% of all tickets\n"
            "- Estimated impact: ~3,900 engineer-hours / ~$156k saved per year\n\n"
            "_Built for the 5-Day AI Agents Intensive (Google x Kaggle) using Gemini, ADK, and ChromaDB._"
        )

if __name__ == "__main__":
    demo.launch()
