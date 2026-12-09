# Extrator de Letras por IA

Pipeline local em Python para auditar, buscar, extrair e gravar letras de músicas usando **isolamento vocal + transcrição local por IA** e **gravação segura de tags via `kid3-cli`**.

## Stack e Política de Modelos (Zero Modelos da Meta)

- **Isolamento vocal:** `audio-separator` com **BS-RoFormer** (`model_bs_roformer_ep_317_sdr_12.9755.ckpt`, padrão) — alternativas: `mel_band_roformer`, `mdx23c`, `mdx_onnx`. Modelos da Meta (como Demucs/HTDemucs) são bloqueados por configuração.
- **Transcrição:** OpenAI **Whisper** (`large-v3` ou `large-v3-turbo`) via **SYSTRAN `faster-whisper` / CTranslate2** + **Silero VAD**.
- **Tags:** **`kid3-cli`**, gravando na versão configurada do Kid3, sincronizando `APEv2` quando existir e **preservando `ID3v1.1` intacta** com pós-verificação automática.

## Instalação (Windows + RTX 5050 / CUDA 12.8+)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt
python -m pip install --no-deps audio-separator
python -m pip uninstall -y onnxruntime
python -m pip install --force-reinstall --no-deps onnxruntime-gpu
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

### 3. Extrair letras localmente (BS-RoFormer → faster-whisper)
```powershell
# Testar em 1 faixa primeiro
python cli.py extrair "C:\Users\Procopio\Music\sem_letras\Stonefield - Sister.mp3"

# Rodar no lote inteiro (separa todos os vocais -> libera VRAM -> transcreve todos)
python cli.py extrair "C:\Users\Procopio\Music\sem_letras"
```

Os rascunhos saem em `revisao/` em 3 arquivos por música:
- `.txt`: letra limpa formatada em estrofes (edite este arquivo durante a conferência);
- `.lrc`: letra com timestamps para acompanhar ouvindo a música;
- `.meta.json`: metadados da extração (idioma, confiança, modelo e status).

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
