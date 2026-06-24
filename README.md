# 🛠️ ResolvAI — A Proactive, Multi-Agent IT Support Agent

> Triage → solve → self-review → and proactively discover the recurring problems behind your ticket volume — then auto-write the knowledge base to fix them.

**Live demo:** 👉 https://huggingface.co/spaces/vvramana/resolvai
**Built for:** the 5-Day AI Agents Intensive (Google × Kaggle) capstone.

---

## The problem

Enterprise IT teams drown in repetitive tickets. In a real incident log, **one subcategory was 38.8% of all tickets** and there were **2,000+ team reassignments** — the same problems, over and over, each one read, triaged, routed, and resolved by hand.

A plain "bot that answers tickets" already exists. **ResolvAI does more:** it finds the recurring problems behind the volume and writes the knowledge to solve them.

## What it does

- **🧭 Triage agent** — classifies each ticket (auto-resolvable / needs routing / novel) and names the owning team.
- **🧠 Memory + retrieval** — finds the most similar past resolved tickets via vector search.
- **🔧 Solver agent** — writes a clear, grounded, step-by-step fix — and **escalates honestly** when unsure instead of bluffing.
- **✅ QA critic agent** — reviews the draft before it reaches the user.
- **📚 Proactive problem discovery** — clusters the whole backlog, ranks recurring problems by impact, and **auto-writes a Knowledge Base article** for each.
- **🌍 Translate** — handles tickets in any language and returns the solution in the user's language.

## Architecture

| Component | Role |
|---|---|
| Triage agent | Classifies & routes the ticket |
| Memory / retriever | Vector search over past tickets |
| Solver agent | Grounded step-by-step solution (calls a retrieval tool) |
| QA critic agent | Reviews, finalizes, or escalates |
| Problem discovery + auto-KB | Clusters backlog, writes knowledge |
| Web app | User-facing UI + translation |

**Tech stack:** Google Gemini (generation + embeddings) · Google Agent Development Kit (ADK) · ChromaDB vector store · Gradio on Hugging Face Spaces · Google Colab.

## Results

| Metric | Result |
|---|---|
| Answer quality (LLM-as-judge) | groundedness **5.0/5**, helpfulness **4.8/5** |
| Routing accuracy (team function) | **67%** + reliable IT-vs-escalate decisions |
| Recurring-problem coverage | top 5 clusters ≈ **65%** of all tickets |
| Estimated impact | ~**3,900 engineer-hours** / ~**$156k** saved per year* |

\*On stated, adjustable assumptions (see the notebook's ROI cell).

## How to run

**Try it instantly:** open the [live demo](https://huggingface.co/spaces/vvramana/resolvai).

**Run the full project:**
1. Open `ResolvAI_Final_Submission.ipynb` in [Google Colab](https://colab.research.google.com).
2. Get a free Gemini API key at [aistudio.google.com](https://aistudio.google.com/app/apikey) and a Kaggle API token.
3. Run the notebook top to bottom — it loads the data, builds the vector memory, runs the multi-agent pipeline, discovers recurring problems, evaluates, and launches an in-notebook UI.

**Deploy your own web app:** run `ResolvAI_Deploy_HuggingFace.ipynb` to push the Gradio app (`resolvai_space/`) to a free Hugging Face Space.

## Repo structure

```
ResolvAI_Final_Submission.ipynb      # the complete project notebook (start here)
ResolvAI_Deploy_HuggingFace.ipynb    # deploys the web app to Hugging Face
resolvai_space/app.py                # the Gradio web app
ResolvAI_Kaggle_Writeup.md           # project writeup
ResolvAI_Video_Script.md             # 2-minute demo script
```

## Limitations & future work

- The dataset's historical answers are often brief first-replies, so solutions are grounded by ticket *context* (recurrence + routing) plus the model's IT knowledge, rather than copying past fixes.
- Routing is reported transparently (67% functional / 50% exact) because the source sub-queues overlap heavily.
- **Next:** a self-improving feedback loop (learn from accepted/rejected suggestions), human validation of the auto-KB, and secret-managed production deployment.

## Credits

Built by **Venkata Ramana** for the 5-Day AI Agents: Intensive Vibe Coding course by **Google & Kaggle**, using Google Gemini, the Agent Development Kit, and ChromaDB.

![alt text](<Screenshot 2026-06-24 092747-1.jpg>)