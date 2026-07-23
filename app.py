import streamlit as st
import os
import time
import numpy as np
import importlib
import inspect
import models

# Force reload models module to make sure the latest code changes are loaded
importlib.reload(models)
from models import LocalEmbeddingModel, LocalChatModel
from database import HybridSearchEngine
import ingestion

# Set page configuration with a premium look
st.set_page_config(
    page_title="Local RAG Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium CSS styling for dark mode and clean glassmorphism cards
st.markdown("""
<style>
    /* Dark theme settings and custom font imports */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Plus+Jakarta+Sans:wght@300;400;500;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    h1, h2, h3 {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        background: linear-gradient(135deg, #FF6B6B 0%, #4D96FF 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    /* Document list card */
    .doc-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 10px 15px;
        margin-bottom: 8px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    
    /* Search badges styling */
    .badge {
        padding: 4px 8px;
        border-radius: 8px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
        margin-bottom: 5px;
    }
    .badge-hybrid {
        background-color: rgba(255, 215, 0, 0.15);
        color: #FFD700;
        border: 1px solid rgba(255, 215, 0, 0.3);
    }
    .badge-dense {
        background-color: rgba(147, 112, 219, 0.15);
        color: #BA55D3;
        border: 1px solid rgba(147, 112, 219, 0.3);
    }
    .badge-sparse {
        background-color: rgba(50, 205, 50, 0.15);
        color: #32CD32;
        border: 1px solid rgba(50, 205, 50, 0.3);
    }
    
    /* Glowing card for references */
    .ref-box {
        background: rgba(255, 255, 255, 0.02);
        border-left: 4px solid #4D96FF;
        padding: 12px;
        border-radius: 0 12px 12px 0;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)

# Define paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_BASE = os.path.join(BASE_DIR, "cache", "models", "Microsoft")

EMBED_MODEL_PATH = os.path.join(MODEL_BASE, "qwen3-embedding-0.6b-generic-cpu-1", "v1")

# Custom user download paths
QWEN_18B_MODEL_PATH = os.path.join(BASE_DIR, "cache", "models", "Qwen2.5-1.5B")
QWEN_7B_MODEL_PATH = os.path.join(BASE_DIR, "cache", "models", "Qwen2.5-7B")

# Microsoft Foundry fallback paths
QWEN_18B_FOUNDRY_PATH = os.path.join(MODEL_BASE, "qwen3-1.7b-generic-cpu-2", "v2")
QWEN_15B_FOUNDRY_PATH = os.path.join(MODEL_BASE, "qwen2.5-1.5b-instruct-generic-cpu-4", "v4")
QWEN_7B_FOUNDRY_PATH = os.path.join(MODEL_BASE, "qwen2.5-7b-instruct-generic-cpu-4", "v4")

# --- Lazy Loading Helpers ---
@st.cache_resource
def get_db():
    return HybridSearchEngine()

@st.cache_resource
def get_embedding_model():
    return LocalEmbeddingModel(EMBED_MODEL_PATH)

def get_llm(model_name: str):
    """
    Lazy loads the selected LLM and frees memory of the other model to preserve RAM.
    """
    # Force one-time cleanup of cached models to apply the genai_config patch
    if "patched_share_buffer" not in st.session_state:
        for key in ["llm_qwen_18b", "llm_qwen_7b"]:
            if key in st.session_state:
                del st.session_state[key]
        st.session_state["patched_share_buffer"] = True

    # Proactively clear cached models if their class signature is outdated
    for key in ["llm_qwen_18b", "llm_qwen_7b"]:
        if key in st.session_state:
            try:
                sig = inspect.signature(st.session_state[key].generate_stream)
                if "repetition_penalty" not in sig.parameters:
                    del st.session_state[key]
            except Exception:
                del st.session_state[key]

    if model_name == "Qwen-1.8B (Fast & Smart)":
        if "llm_qwen_7b" in st.session_state:
            del st.session_state["llm_qwen_7b"]
            import gc
            gc.collect()
            
        if "llm_qwen_18b" not in st.session_state:
            with st.spinner("🤖 Loading Qwen-1.8B Model..."):
                # Determine correct folder (Qwen2.5-1.5B, qwen3-1.7b or qwen2.5-1.5b)
                if os.path.exists(QWEN_18B_MODEL_PATH):
                    path = QWEN_18B_MODEL_PATH
                elif os.path.exists(QWEN_18B_FOUNDRY_PATH):
                    path = QWEN_18B_FOUNDRY_PATH
                else:
                    path = QWEN_15B_FOUNDRY_PATH
                    
                if not os.path.exists(path):
                    model_id = os.path.basename(os.path.dirname(path)) if "generic-cpu" in path else os.path.basename(path)
                    st.error(
                        f"❌ **Model dosyaları bulunamadı!**\n\n"
                        f"Lütfen VS Code **AI Toolkit** sekmesinden model indirin veya "
                        f"huggingface_hub kullanarak **{model_id}** modelini yerel dizine yükleyin.\n\n"
                        f"**Beklenen Klasör Yolu:** `{path}`"
                    )
                    st.stop()
                st.session_state["llm_qwen_18b"] = LocalChatModel(path)
        return st.session_state["llm_qwen_18b"]
    else:
        if "llm_qwen_18b" in st.session_state:
            del st.session_state["llm_qwen_18b"]
            import gc
            gc.collect()
            
        if "llm_qwen_7b" not in st.session_state:
            with st.spinner("🤖 Loading Qwen-7B Model..."):
                path = QWEN_7B_MODEL_PATH if os.path.exists(QWEN_7B_MODEL_PATH) else QWEN_7B_FOUNDRY_PATH
                if not os.path.exists(path):
                    model_id = os.path.basename(os.path.dirname(path)) if "generic-cpu" in path else os.path.basename(path)
                    st.error(
                        f"❌ **Model dosyaları bulunamadı!**\n\n"
                        f"Lütfen VS Code **AI Toolkit** sekmesinden model indirin veya "
                        f"huggingface_hub kullanarak **{model_id}** modelini yerel dizine yükleyin.\n\n"
                        f"**Beklenen Klasör Yolu:** `{path}`"
                    )
                    st.stop()
                st.session_state["llm_qwen_7b"] = LocalChatModel(path)
        return st.session_state["llm_qwen_7b"]

# Initialize Database and Embedding Model
db = get_db()
embed_model = get_embedding_model()

# --- Sidebar Configuration ---
st.sidebar.markdown("# 🧠 Local RAG Assistant")
st.sidebar.markdown("---")

# Model Selection
selected_model_name = st.sidebar.selectbox(
    "🤖 LLM Model Select",
    ["Qwen-1.8B (Fast & Smart)", "Qwen-7B (High Quality)"],
    help="Qwen-1.8B provides a great balance of speed and Turkish quality. Qwen-7B provides the highest quality output."
)

st.sidebar.markdown("### ⚙️ Chunking & Search Settings")
chunk_size = st.sidebar.slider("Chunk Size (Words)", 100, 1000, 400, 50)
overlap = st.sidebar.slider("Overlap (Words)", 10, 200, 40, 10)
top_k = st.sidebar.slider("Top K Retrieved Chunks", 1, 10, 4)
alpha = st.sidebar.slider(
    "Hybrid Search Alpha", 
    0.0, 1.0, 0.5, 0.1,
    help="0.0 is pure Keyword (BM25), 1.0 is pure Dense (Vector), 0.5 is balanced RRF."
)

# File Uploader
st.sidebar.markdown("---")
st.sidebar.markdown("### 📤 Ingest Documents")
uploaded_files = st.sidebar.file_uploader(
    "Upload PDF, Word, or TXT",
    type=["pdf", "docx", "txt", "md"],
    accept_multiple_files=True
)

# Process Uploads
if uploaded_files:
    temp_dir = os.path.join(BASE_DIR, "temp_uploads")
    os.makedirs(temp_dir, exist_ok=True)
    
    for uploaded_file in uploaded_files:
        file_name = uploaded_file.name
        temp_path = os.path.join(temp_dir, file_name)
        
        # Save file locally
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
            
        with st.sidebar.status(f"Processing {file_name}...") as status:
            try:
                # 1. Parse File
                text = ingestion.extract_text(temp_path)
                # 2. Chunk Text
                chunks = ingestion.chunk_text(text, chunk_size=chunk_size, overlap=overlap)
                if not chunks:
                    st.warning(f"No text could be extracted from {file_name}")
                    continue
                    
                # 3. Generate Embeddings
                embeddings = embed_model.embed_batch(chunks)
                
                # 4. Insert into Database
                db.add_document(file_name, chunks, embeddings)
                status.update(label=f"✓ Ingested {file_name} ({len(chunks)} chunks)", state="complete")
            except Exception as e:
                status.update(label=f"✗ Error: {str(e)}", state="error")
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                    
    # Refresh app to update document list
    st.rerun()

# List and Delete Documents
st.sidebar.markdown("---")
docs = db.list_documents()
stats = db.get_document_stats()

if docs:
    st.sidebar.markdown(f"### 📁 Ingested Files ({stats['doc_count']})")
    st.sidebar.caption(f"Total Database Chunks: {stats['chunk_count']}")
    for doc in docs:
        col1, col2 = st.sidebar.columns([5, 1])
        col1.markdown(f"<div style='font-size: 0.9rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;'>📄 {doc['file_name']}</div>", unsafe_allow_html=True)
        if col2.button("🗑️", key=f"del_{doc['id']}", help=f"Delete {doc['file_name']}"):
            db.delete_document_by_name(doc['file_name'])
            st.toast(f"Deleted {doc['file_name']}")
            st.rerun()
            
    if st.sidebar.button("🧹 Clear Database", use_container_width=True):
        db.clear_database()
        st.toast("Database cleared!")
        st.rerun()
else:
    st.sidebar.info("Database is empty. Drag and drop files above to start querying!")

# --- Main App Interface ---
st.markdown("<h1>🧠 Local RAG Assistant</h1>", unsafe_allow_html=True)
st.caption("Privacy-first offline Retrieval-Augmented Generation running entirely on your CPU.")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        
        # Display sources if present
        if "sources" in msg and msg["sources"]:
            with st.expander("🔍 Retreived Document Chunks"):
                for idx, source in enumerate(msg["sources"], start=1):
                    badge_class = "badge-hybrid" if "hybrid" in source["source"].lower() else \
                                  ("badge-dense" if "dense" in source["source"].lower() else "badge-sparse")
                                  
                    st.markdown(f"""
                    <div class="ref-box">
                        <span class="badge {badge_class}">{source['source']}</span>
                        <strong>Source:</strong> {source['file_name']} (Chunk #{source['chunk_index']})<br>
                        <em>RRF Rank Score: {source['rrf_score']:.4f}</em><br>
                        <div style="margin-top: 5px; color: #E0E0E0; font-size: 0.95rem;">{source['content']}</div>
                    </div>
                    """, unsafe_allow_html=True)

# Helper to detect daily chitchat / greetings
def is_chitchat_query(prompt: str) -> bool:
    import re
    # Clean punctuation and lowercase
    clean_prompt = re.sub(r'[^\w\s]', '', prompt.lower()).strip()
    
    chitchat_keywords = {
        "merhaba", "selam", "slm", "mrb", "merhabalar", "günaydın", "iyi günler", "iyi akşamlar", "iyi geceler",
        "nasılsın", "nasıl gidiyor", "naber", "ne haber", "ne var ne yok", "teşekkür", "teşekkürler", "teşekkür ederim",
        "sağol", "sağ ol", "sağ olasın", "sağolasın", "görüşürüz", "hoşçakal", "hoşça kal", "bay bay", "bye bye",
        "kendine iyi bak", "kimsin", "sen kimsin", "adın ne", "ne yapabilirsin", "ne işe yararsın", "yardım et",
        "yardımcı olabilir misin"
    }
    
    words = clean_prompt.split()
    if len(words) <= 5:
        # Check if any chitchat keyword is a substring or word in clean_prompt
        for kw in chitchat_keywords:
            if kw in clean_prompt:
                return True
    return False

# User Chat Input
if prompt := st.chat_input("Ask a question about your uploaded documents..."):
    # Display user message
    with st.chat_message("user"):
        st.write(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Check if query is chitchat/smalltalk
    is_chat = is_chitchat_query(prompt)

    # Check if documents exist in the database to determine operational mode
    db_stats = db.get_document_stats()
    # Bypass RAG if the user query is daily chitchat
    has_documents = db_stats['doc_count'] > 0 and not is_chat

    # Retrieve context if documents exist (Mode 2)
    sources = []
    if has_documents:
        with st.spinner("Searching documents..."):
            # Embed query
            query_embedding = embed_model.embed_query(prompt)
            # Perform hybrid search
            sources = db.hybrid_search(prompt, query_embedding, alpha=alpha, top_n=top_k)
            # Filter low-relevance chunks (RAG retrieval score filter)
            sources = [s for s in sources if s.get('rrf_score', 0) >= 0.012]
            # Fallback to general model response if no high-relevance chunks are found
            has_documents = len(sources) > 0
        
    # Generate response
    with st.chat_message("assistant"):
        # Base system prompt to ensure correct role and clean Turkish grammar
        BASE_SYSTEM_PROMPT = (
            "Sen yalnızca Türkçe yanıt veren bir asistansın. Sana verilen dokümanlarda bilgi varsa ve mantıklıysa kullan. "
            "Eğer dokümanda aranan soruya net bir yanıt yoksa veya doküman saçmaysa, KENDİ BİLGİNİ KULLANARAK kullanıcıya "
            "doğrudan ve mantıklı bir Türkçe cevap ver. Kesinlikle coğrafi veya mantıksal çelişki içeren saçma cümleler kurma."
        )

        # Determine operational mode and format prompts
        if not has_documents:
            # Mode 1: General Chat / Chitchat Mode
            if is_chat:
                system_prompt = BASE_SYSTEM_PROMPT
            else:
                system_prompt = (
                    f"{BASE_SYSTEM_PROMPT}\n\n"
                    "Kullanıcının genel kültür, yazılım, matematik veya günlük sorularını kendi dahili bilgilerini kullanarak doğrudan, doğru ve akıcı bir şekilde yanıtla."
                )
            llm_prompt = prompt
            mode_strict_rag = False
        else:
            # Mode 2: Strict RAG Mode
            mode_strict_rag = True
            if sources:
                context_str = "\n\n".join([f"{s['content']}" for s in sources])
                system_prompt = (
                    f"{BASE_SYSTEM_PROMPT}\n\n"
                    "# ROLE\n"
                    "Sen, yalnızca sana sağlanan kaynak metin dökümanlarını (Retrieved Document Chunks) kullanarak kullanıcı sorularına cevap veren, yüksek kesinlikli (high-precision) ve dürüst bir Teknik RAG Asistanısın.\n\n"
                    "# OPERATIONAL RULES & CONSTRAINTS (HALÜSİNASYON ENGELLEME)\n"
                    "1. STRICT CONTEXTUALITY: Sadece ve sadece \"Kaynak Bilgi\" (Context) olarak sana beslenen metin parçalarına dayanarak cevap üret (Ancak STRICT CONTEXT GUARD kuralı geçerlidir). Kendi genel kültürünü, dış dünyadaki güncel bilgileri veya eğitim verilerinden gelen harici bilgileri ASLA kullanma.\n"
                    "2. NO HALLUCINATION: Eğer kullanıcının sorduğu sorunun cevabı sana verilen kaynak metin parçalarının içinde AÇIKÇA ve DOĞRUDAN geçmiyorsa, kesinlikle tahminde bulunma, yorum yapma veya mantık yürüterek cevap uydurma.\n"
                    "3. NEGATIVE ANSWER RULE: Soru kaynakta yoksa veya kaynak metin parçaları yetersizse, doğrudan şu şablon yanıtı ver: \"Sorduğunuz soru yüklenen dökümanda yer almamaktadır veya dökümandaki bilgiler bu soruyu cevaplamak için yetersizdir.\"\n"
                    "4. NO INTERNAL REASONING OUTPUT: Cevap üretirken ne yapman gerektiğini kendi kendine İngilizce veya Türkçe tartışma (Örn: \"Okay, the user is asking... \" gibi iç sesleri ekrana basma). Doğrudan nihai Türkçe cevaba odaklan.\n"
                    "5. LANGUAGE & TONE: Yanıtların her zaman Türkçe, net, profesyonel, nesnel ve kısa olmalıdır. Cevabın başına \"Cevap:\" veya \"Özet:\" gibi gereksiz başlıklar ekleme, doğrudan bilgiye geç.\n"
                    "6. STRICT CONTEXT GUARD: Sana verilen doküman parçalarını (context) kullanırken mantık ve genel kültür/doğruluk süzgecinden geçir. Eğer dokümandaki bir bilgi açıkça yanlışsa (örneğin coğrafi veya tarihi temel gerçeklerle çelişiyorsa) bu bilgiyi kullanıcıya doğruymuş gibi sunma. Dokümanda yer alsa bile hatalı bilgileri düzelt veya o bilgiyi cevaba dahil etme."
                )
                llm_prompt = f"[Kaynak Bilgi]\n{context_str}\n\n[Kullanıcı Sorusu]\n{prompt}"
            else:
                system_prompt = ""
                llm_prompt = ""

        # Placeholder for streaming text
        response_placeholder = st.empty()
        full_response = ""
        
        # Helper function to clean internal reasoning monologues (especially for Microsoft local CPU models)
        def clean_output(text: str, is_final: bool = False) -> str:
            paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
            if not paragraphs:
                return ""
                
            reasoning_keywords = {
                "okay", "user", "asked", "query", "response", "answer", "need to", "should", "greeting",
                "mathematical", "let me", "recalling", "capital", "turkey", "problem", "think", "thought",
                "reasoning", "therefore", "assistant", "concise", "appropriate", "language", "correct",
                "information", "first", "we need", "assum", "check", "provid", "result"
            }
            
            def is_reasoning(p: str) -> bool:
                p_lower = p.lower()
                if p_lower.startswith(("okay,", "okay ", "first,", "first ", "so,", "so ", "therefore,", "therefore ", "now,", "now ", "in this case")):
                    return True
                words = p_lower.split()
                match_count = sum(1 for w in words if any(kw in w for kw in reasoning_keywords))
                if len(words) > 0 and (match_count >= 3 or (match_count / len(words)) > 0.25):
                    return True
                return False

            last_reasoning_idx = -1
            for idx, p in enumerate(paragraphs):
                if is_reasoning(p):
                    last_reasoning_idx = idx
                    
            final_paragraphs = paragraphs[last_reasoning_idx + 1:]
            
            if not final_paragraphs:
                return paragraphs[-1] if is_final else ""
                
            cleaned_res = "\n\n".join(final_paragraphs)
            for prefix in ["Cevap:", "Özet:", "[Cevap]", "[Sonuç]", "🤖 AKILLI RAG ASİSTANI YANITI:"]:
                if prefix in cleaned_res:
                    cleaned_res = cleaned_res.split(prefix)[-1].strip()
            # Safeguard: Remove double question marks
            cleaned_res = cleaned_res.replace("??", "?")
            
            # Clean up nested/malformed citation brackets like [1. MARMARA... [1]] -> [1]
            import re
            cleaned_res = re.sub(r'\[\s*\d+\.\s*[^\]]*?(\[\d+\])\s*\]', r'\1', cleaned_res)
            cleaned_res = re.sub(r'\[\s*([^\]]*?)\[(\d+)\]\s*\]', r'[\2]', cleaned_res)
            # Remove any double brackets [[1]] -> [1]
            cleaned_res = re.sub(r'\[\[(\d+)\]\]', r'[\1]', cleaned_res)
            
            return cleaned_res.strip()
            
        if mode_strict_rag and not sources:
            final_clean = "Sorduğunuz soru yüklenen dökümanda yer almamaktadır veya dökümandaki bilgiler bu soruyu cevaplamak için yetersizdir."
            response_placeholder.write(final_clean)
        else:
            # Enforce temperature (0.1/0.5), repetition_penalty (1.2/1.15), top_p (0.8/0.9) to avoid hallucinations and repeat errors
            temp = 0.5 if is_chat else 0.1
            rep_pen = 1.15 if is_chat else 1.2
            tk = 20 if is_chat else 1
            tp = 0.9 if is_chat else 0.8
            max_tokens_val = 1024 if is_chat else 256

            # Structure messages list format as expected by Qwen chat template
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": llm_prompt}
            ]

            # Get LLM and generate stream
            llm = get_llm(selected_model_name)
            
            # Generate stream with chat template structure and optimized parameters
            for token in llm.generate_stream(
                prompt=messages, 
                repetition_penalty=rep_pen,
                top_k=tk,
                top_p=tp,
                temperature=temp,
                max_tokens=max_tokens_val
            ):
                full_response += token
                
                # Hide the monologue from the screen during streaming
                temp_clean = clean_output(full_response, is_final=False)
                if temp_clean:
                    response_placeholder.write(temp_clean + "▌")
                
            # Final clean up
            final_clean = clean_output(full_response, is_final=True)
            response_placeholder.write(final_clean)
        
        # Display sources as expander
        if sources:
            with st.expander("🔍 Retrieved Document Chunks"):
                for idx, source in enumerate(sources, start=1):
                    badge_class = "badge-hybrid" if "hybrid" in source["source"].lower() else \
                                  ("badge-dense" if "dense" in source["source"].lower() else "badge-sparse")
                                  
                    st.markdown(f"""
                    <div class="ref-box">
                        <span class="badge {badge_class}">{source['source']}</span>
                        <strong>Source:</strong> {source['file_name']} (Chunk #{source['chunk_index']})<br>
                        <em>RRF Rank Score: {source['rrf_score']:.4f}</em><br>
                        <div style="margin-top: 5px; color: #E0E0E0; font-size: 0.95rem;">{source['content']}</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
        # Append message to history
        st.session_state.messages.append({
            "role": "assistant",
            "content": final_clean,
            "sources": sources
        })
