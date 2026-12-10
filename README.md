# Extrator de Letras por IA

Pipeline 100% local em Python para auditar, buscar, extrair e gravar letras de músicas usando **isolamento vocal + De-Reverb + Qwen3-ASR** e **gravação segura de tags via `kid3-cli`**.

## Stack e Política de Modelos (Zero Modelos da Meta / Sem Whisper)

- **Isolamento vocal:** `audio-separator` com **BS-RoFormer** (`model_bs_roformer_ep_317_sdr_12.9755.ckpt`) — alternativas: `mel_band_roformer`, `mdx23c`, `mdx_onnx`. Modelos da Meta (como Demucs/HTDemucs) são bloqueados por configuração.
- **De-Reverb / De-Echo:** `UVR-DeEcho-DeReverb.pth` (padrão, ~21s na RTX 5050) — alternativa: `mel_band_dereverb`. Limpa o eco/reverb antes da transcrição.
- **Transcrição vocal/musical (2 opções intercambiáveis):**
  - **Local (`--transcritor qwen`, padrão):** **Alibaba `Qwen/Qwen3-ASR-1.7B`** (~3,8 GB VRAM em `bfloat16`, Apache 2.0, 52+ idiomas). Alternativa ultraleve: `qwen3-asr-0.6b`.
  - **API (`--transcritor gemini`, opcional):** usa a API do **Gemini** (`google-genai`) enviando apenas o vocal seco isolado, com rotação automática das chaves `API_KEY_1..50` e `GEMINI_MODEL` configurados no `.env`.
- **Tags:** **`kid3-cli`**, gravando na versão configurada do Kid3, sincronizando `APEv2:LYRICS` quando existir e **preservando `ID3v1.1` intacta** com pós-verificação automática.

## Instalação (Windows + RTX 5050 / CUDA 12.8+)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 "torch==2.11.0+cu128" -r requirements.txt
python -m pip install --no-deps audio-separator
```

Verifique se GPU, FFmpeg e `kid3-cli` estão prontos:

```powershell
python cli.py verificar-ambiente
```

## Fluxo de Uso

### 1. Auditar faixas sem letra
```powershell
python cli.py auditar "C:\Users\Procopio\Music\sem_letras"
```

### 2. (Opcional) Buscar online no LRCLIB antes de usar GPU
```powershell
python cli.py buscar "C:\Users\Procopio\Music\sem_letras"
```

### 3. Extrair letras (BS-RoFormer → De-Reverb → Qwen3-ASR local ou Gemini API)
```powershell
# Local 100% offline com Qwen3-ASR-1.7B (padrão)
python cli.py extrair "C:\Users\Procopio\Music\sem_letras\Stonefield - Sister.mp3"
python cli.py extrair "C:\Users\Procopio\Music\sem_letras"

# Via API do Gemini (usa GEMINI_MODEL e API_KEY_1..50 do .env)
python cli.py extrair "C:\Users\Procopio\Music\sem_letras\Stonefield - Sister.mp3" --transcritor gemini --sobrescrever

# Modo com timestamps .lrc por estrofe (apenas Qwen3-ASR)
python cli.py extrair "C:\Users\Procopio\Music\sem_letras" --modo blocos
```

Os rascunhos saem em `revisao/`:
- `.txt`: letra formatada em versos pronta para edição humana;
- `.lrc`: timestamps por estrofe (quando usar `--modo blocos` ou via LRCLIB);
- `.meta.json`: metadados da extração (idioma, duração vocal, modelos e status).

### 4. Gravar letras revisadas via Kid3 (preservando ID3v1.1)
```powershell
# Simular primeiro (dry-run)
python cli.py gravar --simular

# Gravar de fato (com backup opcional)
python cli.py gravar --backup-dir backups_tags
```

## Testes

```powershell
python -m unittest discover -s tests -v
```
