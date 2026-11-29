# bebeta-assistente

Assistente pessoal de linha de comando em português para gerenciar anotações/lembretes, consultar clima e previsão do tempo, verificar feriados nacionais/emendas, calcular dias úteis para entregas, fazer pesquisas no navegador e consultar hora e data.

## O que é

A Bebeta é uma assistente que roda no terminal. Ela entende comandos em linguagem natural (por exemplo, `"me lembre de comprar café"` ou `"editar lembrete 1 para comprar chá"`), mantém suas anotações salvas em um banco SQLite local e pode responder por texto e por voz.

## Como funciona

1. **Reconhecimento de intenção (`src/pln_proj/nlu.py`, `src/pln_proj/intents.py`)**
   - Cada intenção (criar anotação, listar, editar, concluir, excluir, pesquisar, horas, data, etc.) possui uma lista de frases-âncora em `src/pln_proj/modules/comandos_respostas.py`.
   - O modelo local `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` gera embeddings normalizados das âncoras (com cache em disco) e da mensagem digitada.
   - A intenção é escolhida pela maior similaridade de cosseno. Se a pontuação ficar abaixo do limiar (`0.58` por padrão) ou se houver empate próximo entre as duas melhores intenções (ambiguidade), nenhuma ação é executada e a assistente pede para o usuário ser mais específico, listando o que sabe fazer.
   - Para evitar anotações acidentais em perguntas genéricas, a criação direta de nota sem verbo/prefixo explícito de anotação exige confiança mais alta e não aceita frases terminadas em `?`.

2. **Extração de parâmetros e diálogo (`src/pln_proj/nlu.py`, `src/pln_proj/assistant.py`)**
   - Expressões regulares extraem o conteúdo da anotação, o termo de busca ou o ID da nota.
   - Quando falta alguma informação (por exemplo, `"quero anotar"` sem dizer o quê), a assistente guarda o estado pendente e pergunta o restante na mensagem seguinte.

3. **Armazenamento (`src/pln_proj/storage.py`)**
   - As anotações e o histórico de conversa são gravados em SQLite (`data/pln_proj.db` por padrão).
   - A busca de notas aceita ID numérico, trecho do texto (sem diferenciar maiúsculas ou acentos) ou ranqueamento semântico.

4. **Síntese de voz (`src/pln_proj/tts.py`)**
   - Usa **Edge Neural TTS (`edge-tts`)** como motor principal com a voz feminina natural **`pt-BR-ThalitaMultilingualNeural`** (com cache local por hash SHA-256 e divisão em trechos com síntese em paralelo para iniciar a fala rapidamente mesmo em respostas longas), reproduzida via `pygame.mixer` (ou `ffplay`).
   - Se estiver sem internet ou o Edge estiver indisponível, faz fallback automático para **Kokoro ONNX** (local offline, se os pesos já estiverem em cache), `gTTS` e `espeak-ng`/`espeak`/`pyttsx3` sem interromper o programa.

5. **Clima e previsão (`src/pln_proj/weather.py`)**
   - Integração sem autenticação com a [Open-Meteo](https://open-meteo.com) (Geocoding API + Forecast API), traduzindo códigos WMO para português com temperatura, sensação térmica, umidade, vento, máxima/mínima e probabilidade de chuva (até 16 dias).

6. **Feriados nacionais, emendas e dias úteis (`src/pln_proj/holidays.py`)**
   - Consulta `GET https://brasilapi.com.br/api/feriados/v1/{ano}` ([BrasilAPI](https://brasilapi.com.br/docs)) sem autenticação, com cache local em disco.
   - Lista feriados por ano/mês, identifica o próximo feriado, avisa sobre emendas (terças e quintas) e feriados prolongados (segundas e sextas), verifica se uma data é dia útil e calcula dias úteis até uma entrega ou a data final para um prazo em dias úteis.

7. **Interface no terminal (`src/pln_proj/ui.py`)**
   - Usa `Rich` para exibir respostas, menu de ajuda e tabela de anotações.
   - Também possui modo texto simples (`--plain`).

## Como usar

### Instalação e execução

```bash
uv sync
uv run bebeta-assistente
```

Opções de linha de comando:

```bash
uv run bebeta-assistente --plain          # modo texto simples, sem Rich
uv run bebeta-assistente --no-tts         # desativa a voz
uv run bebeta-assistente --db outro.db    # usa outro arquivo SQLite
```

### Comandos no chat

Em linguagem natural:
- `"me lembre de comprar café"` / `"anotar pagar luz"`
- `"quais são meus lembretes?"` / `"listar anotações"`
- `"editar lembrete 1 para comprar 12 ovos"`
- `"concluir lembrete 1"` / `"já fiz a nota dos ovos"`
- `"apagar lembrete 1"` / `"apagar todos os lembretes"`
- `"pesquisar sobre python"`
- `"como está o tempo em São Paulo?"` / `"previsão para amanhã no Rio"` / `"previsão para os próximos 5 dias em Curitiba"`
- `"qual o próximo feriado?"` / `"feriados de 2026"` / `"quais feriados têm emenda?"` / `"amanhã é feriado?"`
- `"quantos dias úteis faltam para 25/12?"` / `"prazo de 10 dias úteis"` / `"amanhã é dia útil?"`
- `"que horas são?"` / `"qual a data de hoje?"`

Atalhos com barra na interface Rich:
- `/ajuda`: mostra a tabela de comandos e exemplos
- `/notas`: exibe a tabela de anotações salvas
- `/mic` ou `/microfone`: ativa o microfone no estado **ouvindo** com barras de volume em tempo real; pressione `Enter` para enviar (`Esc` ou `Ctrl+C` para cancelar) e veja na tela o texto entendido antes da resposta
- `/mudo`: silencia ou reativa o áudio
- `/parar`: interrompe a fala atual
- `/limpar`: limpa a tela do terminal
- `/sair`: encerra a assistente

### Variáveis de ambiente opcionais

- `PLN_DB_PATH`: caminho do banco SQLite (padrão: `data/pln_proj.db`)
- `PLN_LEGACY_NOTES_PATH`: caminho de arquivo `.txt` legado para importação única (padrão: `lembretes.txt`)
- `PLN_EMBEDDING_MODEL`: modelo do `sentence-transformers` (padrão: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`)
- `PLN_INTENT_THRESHOLD`: limiar mínimo de similaridade de cosseno (padrão: `0.58`)
- `PLN_AMBIGUITY_MARGIN`: diferença mínima entre as duas melhores intenções perto do limiar (padrão: `0.03`)
- `PLN_TTS_ENABLED`: `true` ou `false` para ativar/desativar voz por padrão
- `PLN_TTS_ENGINE`: motor de voz principal (`edge`, `kokoro`, `gtts` ou `offline`; padrão: `edge`)
- `PLN_TTS_VOICE`: voz do Edge TTS (padrão: `pt-BR-ThalitaMultilingualNeural`; alternativa: `pt-BR-FranciscaNeural`)
- `PLN_TTS_RATE`: velocidade do Edge TTS (ex.: `+10%`, `-5%`; padrão: `+0%`)
- `PLN_KOKORO_VOICE`: voz do Kokoro ONNX quando usado como motor ou fallback offline (padrão: `pf_dora`)
- `PLN_KOKORO_SPEED`: velocidade da fala do Kokoro (padrão: `1.0`)
- `PLN_KOKORO_DIR`: diretório persistente para `kokoro-v1.0.onnx` e `voices-v1.0.bin` (padrão: `~/.cache/bebeta-assistente/kokoro`)
- `PLN_OPEN_BROWSER`: `true` ou `false` para abrir pesquisas no navegador
- `PLN_STT_LANGUAGE`: idioma do reconhecimento de voz no `/mic` (padrão: `pt-BR`)
- `PLN_STT_SAMPLE_RATE`: taxa de amostragem do microfone em Hz (padrão: `16000`)
- `PLN_DEFAULT_CITY`: cidade padrão para consultas de clima quando nenhuma cidade for mencionada (opcional)
- `PLN_HTTP_TIMEOUT`: tempo limite em segundos para chamadas HTTP (Open-Meteo e BrasilAPI; padrão: `10.0`)
