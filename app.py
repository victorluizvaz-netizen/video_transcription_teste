import os
import re
import tempfile
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple

import streamlit as st
import whisper
from groq import Groq

# =========================
# CONFIGURAÇÕES INICIAIS
# =========================
st.set_page_config(page_title="Transcritor IA Profissional", layout="wide", page_icon="🎙️")

# -------------------------
# GROQ CLIENT
# -------------------------
def get_groq_client() -> Groq:
    api_key = None
    if "GROQ_API_KEY" in st.secrets:
        api_key = st.secrets["GROQ_API_KEY"]
    else:
        api_key = os.environ.get("GROQ_API_KEY")

    if not api_key:
        st.error("Configure a variável GROQ_API_KEY nas Secrets do Streamlit (ou como variável de ambiente).")
        st.stop()

    return Groq(api_key=api_key)


client = get_groq_client()


# =========================
# UTILITÁRIOS
# =========================
def hhmmss_ms(seconds: float) -> str:
    """Converte segundos (float) em timestamp SRT: HH:MM:SS,mmm"""
    if seconds < 0:
        seconds = 0
    ms_total = int(round(seconds * 1000))
    ms = ms_total % 1000
    s_total = ms_total // 1000
    s = s_total % 60
    m_total = s_total // 60
    m = m_total % 60
    h = m_total // 60
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def hhmmss_dot_ms(seconds: float) -> str:
    """Converte segundos em timestamp VTT: HH:MM:SS.mmm"""
    if seconds < 0:
        seconds = 0
    ms_total = int(round(seconds * 1000))
    ms = ms_total % 1000
    s_total = ms_total // 1000
    s = s_total % 60
    m_total = s_total // 60
    m = m_total % 60
    h = m_total // 60
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def segments_to_srt(segments: List[Dict[str, Any]]) -> str:
    lines = []
    for i, seg in enumerate(segments, start=1):
        start = hhmmss_ms(float(seg.get("start", 0)))
        end = hhmmss_ms(float(seg.get("end", 0)))
        text = (seg.get("text") or "").strip()
        lines.append(str(i))
        lines.append(f"{start} --> {end}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def segments_to_vtt(segments: List[Dict[str, Any]]) -> str:
    lines = ["WEBVTT", ""]
    for seg in segments:
        start = hhmmss_dot_ms(float(seg.get("start", 0)))
        end = hhmmss_dot_ms(float(seg.get("end", 0)))
        text = (seg.get("text") or "").strip()
        lines.append(f"{start} --> {end}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def normalize_text(text: str) -> str:
    """Limpeza leve antes de mandar para LLM: remove excesso de espaços e quebra em parágrafos."""
    text = re.sub(r"[ \t]+", " ", text or "").strip()
    # Quebra simples em parágrafos quando há frases muito longas
    text = re.sub(r"([.!?])\s+", r"\1\n\n", text)
    # Remove parágrafos vazios duplicados
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def chunk_text(text: str, max_chars: int = 6000) -> List[str]:
    """Quebra o texto em blocos por parágrafo, para não estourar contexto do LLM."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text]

    parts = re.split(r"\n\s*\n", text)
    chunks: List[str] = []
    buff = ""
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(buff) + len(p) + 2 <= max_chars:
            buff = (buff + "\n\n" + p).strip() if buff else p
        else:
            if buff:
                chunks.append(buff)
            # Se um parágrafo sozinho for maior que o limite, corta bruto
            if len(p) > max_chars:
                for i in range(0, len(p), max_chars):
                    chunks.append(p[i:i + max_chars])
                buff = ""
            else:
                buff = p
    if buff:
        chunks.append(buff)
    return chunks


# =========================
# WHISPER (CACHE)
# =========================
@st.cache_resource
def get_whisper_model(model_name: str):
    return whisper.load_model(model_name)


# =========================
# GROQ (LLM)
# =========================
def groq_chat(
    messages: List[Dict[str, str]],
    model: str,
    temperature: float = 0.2,
    max_tokens: int = 1200,
) -> str:
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content


def processar_texto_com_ia(
    texto: str,
    instrucao: str,
    model: str,
    temperature: float,
    max_tokens: int,
    system_prompt: str,
    chunking: bool = True,
) -> str:
    texto = normalize_text(texto)
    if not chunking:
        return groq_chat(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Instrução:\n{instrucao}\n\nTexto:\n{texto}"},
            ],
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    chunks = chunk_text(texto, max_chars=6000)
    if len(chunks) == 1:
        return groq_chat(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Instrução:\n{instrucao}\n\nTexto:\n{chunks[0]}"},
            ],
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    # MAP: processa cada bloco para gerar "insights"/versão parcial
    partials = []
    for idx, ch in enumerate(chunks, start=1):
        partial = groq_chat(
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": f"Instrução:\n{instrucao}\n\n"
                               f"Bloco {idx}/{len(chunks)} (parte de uma transcrição maior):\n{ch}",
                },
            ],
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        partials.append(f"[BLOCO {idx}]\n{partial}".strip())

    # REDUCE: consolida
    joined = "\n\n".join(partials)
    return groq_chat(
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": "Agora consolide tudo abaixo em uma resposta final, sem repetir blocos.\n\n"
                           f"{joined}",
            },
        ],
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )


# =========================
# UI
# =========================
st.title("🎙️ Transcritor & Editor IA (Whisper + Groq)")

with st.sidebar:
    st.header("1) Upload e Transcrição")
    arquivo_video = st.file_uploader("Upload do Vídeo", type=["mp4", "mov", "mkv", "webm"])
    modelo_whisper = st.selectbox("Modelo Whisper (local)", ["base", "small"], index=1)
    idioma = st.selectbox("Idioma (opcional)", ["Auto", "pt", "en", "es"], index=0)
    mostrar_segmentos = st.checkbox("Mostrar segmentos com timestamps", value=True)
    st.divider()

    st.header("2) IA (Groq)")
    modelo_groq = st.selectbox(
        "Modelo Groq",
        ["llama-3.3-70b-versatile", "llama-3.1-70b-versatile", "llama-3.1-8b-instant"],
        index=0,
    )
    temperature = st.slider("Temperatura", 0.0, 1.0, 0.2, 0.05)
    max_tokens = st.slider("Max tokens (resposta)", 300, 3000, 1200, 100)
    chunking = st.checkbox("Ativar chunking (recomendado p/ vídeos longos)", value=True)
    st.divider()

    st.header("3) Templates de saída")
    modo = st.radio(
        "Escolha um modo",
        ["Editor (geral)", "Resumo", "Copys (Meta/Instagram)", "Roteiro Reels"],
        index=2,
    )

# Session state
if "transcricao" not in st.session_state:
    st.session_state["transcricao"] = None
if "segments" not in st.session_state:
    st.session_state["segments"] = []
if "meta" not in st.session_state:
    st.session_state["meta"] = {}
if "resultado_ia" not in st.session_state:
    st.session_state["resultado_ia"] = None

if not arquivo_video:
    st.info("Aguardando upload de vídeo.")
    st.stop()

# Lê bytes uma vez (evita problemas de buffer)
video_bytes = arquivo_video.getvalue()
st.video(video_bytes)

colA, colB = st.columns([1, 1])

with colA:
    if st.button("🚀 Iniciar Transcrição", use_container_width=True):
        st.session_state["transcricao"] = None
        st.session_state["resultado_ia"] = None
        st.session_state["segments"] = []
        st.session_state["meta"] = {}

        with st.spinner("Whisper transcrevendo..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(video_bytes)
                temp_path = tmp.name

            try:
                model = get_whisper_model(modelo_whisper)
                kwargs = {}
                if idioma != "Auto":
                    kwargs["language"] = idioma

                result = model.transcribe(temp_path, **kwargs)
                st.session_state["transcricao"] = (result.get("text") or "").strip()
                st.session_state["segments"] = result.get("segments", []) or []
                st.session_state["meta"] = {
                    "language": result.get("language"),
                    "duration_s": st.session_state["segments"][-1]["end"] if st.session_state["segments"] else None,
                }
                st.success("✅ Transcrição concluída!")
            except Exception as e:
                st.error(f"Erro no Whisper: {e}")
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)

with colB:
    if st.session_state["transcricao"]:
        st.metric("Idioma detectado", st.session_state["meta"].get("language") or "-")
        dur = st.session_state["meta"].get("duration_s")
        st.metric("Duração estimada (s)", f"{dur:.1f}" if isinstance(dur, (int, float)) else "-")

if not st.session_state["transcricao"]:
    st.stop()

st.divider()
left, right = st.columns(2)

with left:
    st.subheader("📝 Transcrição")
    st.text_area("Texto:", value=st.session_state["transcricao"], height=420)
    st.download_button(
        "Baixar TXT (original)",
        st.session_state["transcricao"],
        file_name="transcricao_original.txt",
        use_container_width=True,
    )

    if st.session_state["segments"]:
        srt = segments_to_srt(st.session_state["segments"])
        vtt = segments_to_vtt(st.session_state["segments"])
        c1, c2 = st.columns(2)
        c1.download_button("Baixar SRT", srt, file_name="legenda.srt", use_container_width=True)
        c2.download_button("Baixar VTT", vtt, file_name="legenda.vtt", use_container_width=True)

        if mostrar_segmentos:
            with st.expander("Ver segmentos com timestamps"):
                for seg in st.session_state["segments"][:400]:
                    st.write(f"**{hhmmss_ms(seg['start'])} → {hhmmss_ms(seg['end'])}** — {seg['text'].strip()}")

with right:
    st.subheader("🪄 IA (Groq)")

    # Campos de contexto para copy
    nicho = publico = oferta = objetivo = tom = cta = ""
    if modo in ["Copys (Meta/Instagram)", "Roteiro Reels"]:
        nicho = st.text_input("Nicho", placeholder="Ex: estética, odontologia, infoproduto, advocacia...")
        publico = st.text_input("Público-alvo", placeholder="Ex: mulheres 25-60, mães, empreendedoras...")
        oferta = st.text_input("Oferta / Produto / Serviço", placeholder="Ex: limpeza de pele SELECT, protocolo lipedema...")
        objetivo = st.text_input("Objetivo", placeholder="Ex: levar para WhatsApp, agendar avaliação, vender no direct...")
        tom = st.text_input("Tom de voz", placeholder="Ex: educativo, premium, direto, leve e humano...")
        cta = st.text_input("CTA", placeholder="Ex: 'Chama no WhatsApp' / 'Agende sua avaliação'")

    instrucao_usuario = st.text_area(
        "Instrução (opcional)",
        placeholder="Ex: Melhore o texto, tire repetições, organize e deixe mais persuasivo.",
        height=90,
    )

    # Prompts por modo
    if modo == "Editor (geral)":
        system_prompt = "Você é um editor especialista em transcrições profissionais em português do Brasil."
        instrucao_padrao = "Corrija concordância, pontuação, remova repetições e organize em parágrafos claros."
    elif modo == "Resumo":
        system_prompt = "Você é um especialista em síntese e organização de informação."
        instrucao_padrao = "Resuma em bullet points e traga: (1) ideia principal, (2) pontos-chave, (3) CTA sugerido."
    elif modo == "Copys (Meta/Instagram)":
        system_prompt = (
            "Você é um copywriter especialista em Meta Ads e conteúdo para Instagram. "
            "Escreva em PT-BR, com frases curtas, linguagem humana, sem promessas médicas."
        )
        instrucao_padrao = (
            "Com base na transcrição, gere 3 variações de copy:\n"
            "1) Educativa (hook + explicação + CTA)\n"
            "2) Direta (dor + solução + prova/autoridade + CTA)\n"
            "3) Story-selling curta (micro-história + transformação + CTA)\n\n"
            "Inclua também: 5 headlines e 10 ganchos (hooks) de 1 linha."
        )
    else:  # Roteiro Reels
        system_prompt = (
            "Você é um roteirista de Reels/TikTok focado em retenção. "
            "Entregue roteiro claro, com tempo estimado por bloco e CTA final."
        )
        instrucao_padrao = (
            "Crie 1 roteiro de Reels com:\n"
            "- Hook (0-2s)\n- Contexto (2-6s)\n- Valor (6-20s)\n- Fechamento + CTA (20-30s)\n"
            "Inclua sugestões de texto na tela (on-screen) e cortes."
        )

    # Injeta contexto se fornecido
    contexto = ""
    if modo in ["Copys (Meta/Instagram)", "Roteiro Reels"]:
        contexto = (
            f"Contexto:\n"
            f"- Nicho: {nicho or 'não informado'}\n"
            f"- Público-alvo: {publico or 'não informado'}\n"
            f"- Oferta: {oferta or 'não informado'}\n"
            f"- Objetivo: {objetivo or 'não informado'}\n"
            f"- Tom de voz: {tom or 'não informado'}\n"
            f"- CTA: {cta or 'não informado'}\n\n"
        )

    instrucao_final = instrucao_usuario.strip() if instrucao_usuario.strip() else instrucao_padrao
    instrucao_final = contexto + instrucao_final

    c1, c2 = st.columns(2)
    if c1.button("✨ Gerar", use_container_width=True):
        with st.spinner("IA processando..."):
            try:
                st.session_state["resultado_ia"] = processar_texto_com_ia(
                    st.session_state["transcricao"],
                    instrucao_final,
                    model=modelo_groq,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    system_prompt=system_prompt,
                    chunking=chunking,
                )
            except Exception as e:
                st.error(f"Erro na IA: {e}")

    if c2.button("🧼 Refinar transcrição (limpeza)", use_container_width=True):
        st.session_state["resultado_ia"] = normalize_text(st.session_state["transcricao"])

    if st.session_state["resultado_ia"]:
        st.markdown("---")
        st.subheader("Resultado")
        st.write(st.session_state["resultado_ia"])
        st.download_button(
            "Baixar resultado (TXT)",
            st.session_state["resultado_ia"],
            file_name="resultado_ia.txt",
            use_container_width=True,
        )
