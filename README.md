# Transcritor de Vídeo com IA 🎙️

App em **Streamlit** que:
- Faz upload de vídeo
- Transcreve localmente com **OpenAI Whisper** (via `openai-whisper`)
- Permite pós-processar (editar, resumir, criar copys e roteiros) usando **Groq** (LLAMA)

## Requisitos
- Python 3.10+
- Dependências em `requirements.txt`

## Como rodar localmente
1. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```

2. Configure a variável `GROQ_API_KEY`:
   - **Streamlit Cloud**: Settings → Secrets
     ```
     GROQ_API_KEY = "SUA_CHAVE_AQUI"
     ```
   - **Local**: variável de ambiente
     ```bash
     export GROQ_API_KEY="SUA_CHAVE_AQUI"
     ```

3. Rode o app:
   ```bash
   streamlit run app.py
   ```

## Funcionalidades
- Transcrição (modelo `base` ou `small`)
- Exibição opcional de **segmentos com timestamps**
- Download de:
  - Transcrição `.txt`
  - Legendas `.srt` e `.vtt`
- Templates prontos:
  - Editor (geral)
  - Resumo
  - Copys (Meta/Instagram)
  - Roteiro Reels

> Observação: Este projeto usa **Whisper local**. Se você quiser migrar para **API de transcrição**, dá para adaptar mantendo a UI.
