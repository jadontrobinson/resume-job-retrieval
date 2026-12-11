"""Streamlit web app:  streamlit run app.py"""
import tempfile
from pathlib import Path

import streamlit as st

from resumematch import Engine, load_jobs, read_resume
from resumematch.data import CORPORA, ROOT
from resumematch.search import METHODS

st.set_page_config(page_title="Resume-to-Job Retrieval", page_icon="🔎", layout="wide")
st.title("Resume-to-Job Retrieval")
st.caption("Paste or upload a resume, get ranked job postings, and see why each one matches.")


@st.cache_resource(show_spinner="Indexing postings (first time only) ...")
def get_engine(corpus: str, dense: str) -> Engine:
    return Engine(load_jobs(corpus), dense_backend=dense)


with st.sidebar:
    st.header("Settings")
    corpus_options = ["sample"] + (["open_jobs"] if CORPORA["open_jobs"].exists() else [])
    corpus = st.selectbox("Job corpus", corpus_options, help="'sample' is a small synthetic set. "
                          "Run scripts/download_open_jobs.py to add 'open_jobs' (real titles, no descriptions).")
    method = st.selectbox("Ranking method", METHODS, index=2,
                          help="bm25 = keyword match, dense = latent/semantic match, hybrid = both fused (RRF)")
    dense = st.selectbox("Dense backend", ["lsa", "minilm"],
                         help="lsa works offline. minilm needs: pip install sentence-transformers")
    k = st.slider("Results", 3, 25, 10)
    explain = st.selectbox("Explanation", ["extractive", "ollama", "none"],
                           help="ollama = RAG with a local LLM (requires Ollama running); falls back to extractive")
    model = st.text_input("Ollama model", "llama3.2:3b", disabled=explain != "ollama")

sample_dir = ROOT / "data" / "sample_resumes"
samples = {p.stem: p for p in sorted(sample_dir.glob("*.txt"))}

tab_paste, tab_upload, tab_sample = st.tabs(["Paste resume", "Upload file", "Try a sample resume"])
resume_text = ""
with tab_paste:
    pasted = st.text_area("Resume text", height=260, placeholder="Paste your resume here ...")
    resume_text = pasted or resume_text
with tab_upload:
    up = st.file_uploader("Upload .txt, .md or .pdf", type=["txt", "md", "pdf"])
    if up is not None:
        with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix, delete=False) as tmp:
            tmp.write(up.getvalue())
        resume_text = read_resume(tmp.name)
        st.success(f"Read {len(resume_text.split())} words from {up.name}")
with tab_sample:
    if samples:
        choice = st.selectbox("Sample resume", list(samples))
        sample_text = samples[choice].read_text(encoding="utf-8")
        st.code(sample_text, language="text")
        if st.checkbox("Use this sample resume", key="use_sample"):
            resume_text = sample_text

if st.button("Find matching jobs", type="primary", disabled=not resume_text.strip()):
    try:
        engine = get_engine(corpus, dense)
    except (FileNotFoundError, RuntimeError, ValueError) as err:
        st.error(str(err))
        st.stop()
    with st.spinner("Ranking ..."):
        hits = engine.search(resume_text, method, k, None if explain == "none" else explain, model)
    st.subheader(f"Top {len(hits)} matches ({method}, {corpus})")
    for h in hits:
        j = h.job
        with st.expander(f"{h.rank}. {j['title']} - {j['company']}   (score {h.score:.4f})", expanded=h.rank <= 3):
            st.write(f"**Location:** {j['location'] or 'n/a'}")
            if j["url"]:
                st.write(f"[Open posting]({j['url']})")
            e = h.explanation
            if e:
                st.write(e.summary)
                c1, c2 = st.columns(2)
                c1.markdown("**Matched skills**  \n" + (", ".join(e.matched) or "_none found_"))
                c2.markdown("**Missing requirements**  \n" + (", ".join(e.missing) or "_none found_"))
                for s in e.evidence:
                    st.markdown(f"> {s}")
                if e.source == "llm":
                    st.caption(f"LLM explanation; {e.claims_dropped} of {e.claims_total} claims removed "
                               "because the text did not support them.")
            if j["description"]:
                with st.popover("Full description"):
                    st.write(j["description"])
