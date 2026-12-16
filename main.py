import asyncio
import hashlib
import json
import re
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

import feedparser
import numpy as np
from fastapi import BackgroundTasks, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from ollama import chat, embed
from pydantic import BaseModel, Field

DB_PATH = "noticias.db"
MODELO_LLM = "qwen2.5:7b"
MODELO_EMBED = "nomic-embed-text"
INTERVALO_COLETA_SEGUNDOS = 1800  # 30 minutos
LIMIAR_SIMILARIDADE = 0.76

FEEDS = [
    # Brasil
    {"nome": "G1", "ambito": "Brasil", "peso": 0.90, "url": "https://g1.globo.com/rss/g1/"},
    {"nome": "Agência Brasil", "ambito": "Brasil", "peso": 0.95, "url": "https://agenciabrasil.ebc.com.br/rss/ultimasnoticias/feed.xml"},
    {"nome": "CNN Brasil", "ambito": "Brasil", "peso": 0.85, "url": "https://www.cnnbrasil.com.br/feed/"},
    {"nome": "UOL Notícias", "ambito": "Brasil", "peso": 0.85, "url": "https://rss.uol.com.br/feed/noticias.xml"},
    {"nome": "Folha de S.Paulo", "ambito": "Brasil", "peso": 0.90, "url": "https://feeds.folha.uol.com.br/emcimadahora/rss091.xml"},
    {"nome": "Estadão", "ambito": "Brasil", "peso": 0.90, "url": "https://www.estadao.com.br/arc/outboundfeeds/rss/?outputType=xml"},
    # Mundo (fontes internacionais e editorias globais)
    {"nome": "BBC Brasil", "ambito": "Mundo", "peso": 0.95, "url": "https://feeds.bbci.co.uk/portuguese/rss.xml"},
    {"nome": "BBC World", "ambito": "Mundo", "peso": 0.95, "url": "https://feeds.bbci.co.uk/news/world/rss.xml"},
    {"nome": "Reuters World", "ambito": "Mundo", "peso": 0.98, "url": "https://feeds.reuters.com/Reuters/worldNews"},
    {"nome": "Al Jazeera", "ambito": "Mundo", "peso": 0.90, "url": "https://www.aljazeera.com/xml/rss/all.xml"},
    {"nome": "DW Brasil", "ambito": "Mundo", "peso": 0.92, "url": "https://rss.dw.com/rdf/rss-br-all"},
    {"nome": "The Guardian World", "ambito": "Mundo", "peso": 0.90, "url": "https://www.theguardian.com/world/rss"},
    {"nome": "El País", "ambito": "Mundo", "peso": 0.90, "url": "https://feeds.elpais.com/mrss-s/pages/ep/site/elpais.com/portada"},
]

ESTADO_COLETA = {
    "em_andamento": False,
    "etapa": "Aguardando",
    "atual": 0,
    "total": 0,
    "percentual": 0,
    "detalhe": "",
}


def atualizar_status(etapa: str, atual: int = 0, total: int = 0, detalhe: str = ""):
    percentual = int((atual / total) * 100) if total > 0 else 0
    ESTADO_COLETA.update({
        "em_andamento": True,
        "etapa": etapa,
        "atual": atual,
        "total": total,
        "percentual": min(percentual, 100),
        "detalhe": detalhe,
    })


class AnaliseNoticia(BaseModel):
    manchete_consolidada: str = Field(description="Título claro, neutro e em português do Brasil.")
    resumo_fato: str = Field(
        description="Resumo informativo direto em 2 a 3 frases sobre o que ocorreu, envolvidos e contexto. NÃO mencione fontes, confiabilidade ou notas."
    )
    nivel_confiabilidade: int = Field(ge=0, le=100)
    classificacao: Literal[
        "Alta confiabilidade",
        "Confiabilidade moderada",
        "Baixa confiabilidade / Fonte única",
        "Suspeita de desinformação",
    ]
    fontes_confirmadas: list[str]
    contradicoes_encontradas: str
    sinais_alerta: list[str]


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS noticias_analisadas (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                evento_hash TEXT UNIQUE,
                ambito TEXT,
                score_popularidade REAL,
                manchete TEXT,
                resumo TEXT,
                nivel_confiabilidade INTEGER,
                classificacao TEXT,
                fontes_json TEXT,
                contradicoes TEXT,
                sinais_alerta_json TEXT,
                links_json TEXT,
                criado_em TEXT
            )
        """)


def evento_ja_processado(evento_hash: str) -> bool:
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            "SELECT 1 FROM noticias_analisadas WHERE evento_hash = ?", (evento_hash,)
        )
        return cur.fetchone() is not None


def salvar_analise(evento_hash: str, ambito: str, score_pop: float, dados: dict):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO noticias_analisadas (
                evento_hash, ambito, score_popularidade, manchete, resumo,
                nivel_confiabilidade, classificacao, fontes_json, contradicoes,
                sinais_alerta_json, links_json, criado_em
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                evento_hash,
                ambito,
                score_pop,
                dados["manchete_consolidada"],
                dados["resumo_fato"],
                dados["nivel_confiabilidade"],
                dados["classificacao"],
                json.dumps(dados["fontes_confirmadas"], ensure_ascii=False),
                dados["contradicoes_encontradas"],
                json.dumps(dados["sinais_alerta"], ensure_ascii=False),
                json.dumps(dados["links"], ensure_ascii=False),
                datetime.now().isoformat(timespec="seconds"),
            ),
        )


def similaridade_cosseno(v1: list[float], v2: list[float]) -> float:
    a = np.array(v1, dtype=np.float32)
    b = np.array(v2, dtype=np.float32)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def coletar_e_vetorizar(limite_por_feed: int = 12) -> list[dict]:
    itens = []
    total_feeds = len(FEEDS)

    for idx, feed_info in enumerate(FEEDS, start=1):
        restante = total_feeds - idx
        atualizar_status(
            "1/3 • Lendo feeds RSS",
            idx,
            total_feeds,
            f"Baixando {feed_info['nome']} ({idx}/{total_feeds}, faltam {restante})...",
        )
        try:
            parsed = feedparser.parse(feed_info["url"])
            for pos, entry in enumerate(parsed.entries[:limite_por_feed]):
                titulo = entry.get("title", "").strip()
                resumo = re.sub(r"<[^>]+>", "", entry.get("summary", "")).strip()[:450]
                if not titulo:
                    continue
                itens.append({
                    "fonte": feed_info["nome"],
                    "ambito": feed_info["ambito"],
                    "peso_fonte": feed_info["peso"],
                    "posicao": pos,
                    "titulo": titulo,
                    "resumo": resumo,
                    "link": entry.get("link", ""),
                })
        except Exception as e:
            print(f"[ERRO RSS] {feed_info['nome']}: {e}")

    if not itens:
        return []

    atualizar_status(
        "2/3 • Agrupando notícias",
        1,
        2,
        f"Gerando embeddings de {len(itens)} manchetes com {MODELO_EMBED}...",
    )
    textos = [f"{item['titulo']}. {item['resumo'][:200]}" for item in itens]
    resp_embed = embed(model=MODELO_EMBED, input=textos)
    for item, vetor in zip(itens, resp_embed.embeddings):
        item["vetor"] = vetor

    atualizar_status(
        "2/3 • Agrupando notícias",
        2,
        2,
        "Calculando similaridade semântica entre portais...",
    )
    return itens


def calcular_popularidade(grupo: list[dict]) -> float:
    qtd_fontes = len(grupo)
    bonus_destaque = sum(max(0, 12 - item["posicao"]) * 0.4 for item in grupo)
    media_peso = sum(item["peso_fonte"] for item in grupo) / qtd_fontes
    return round((qtd_fontes * 25.0) + bonus_destaque + (media_peso * 10.0), 2)


def agrupar_semanticamente(noticias: list[dict]) -> list[dict]:
    clusters = []
    usadas = set()

    for i, base in enumerate(noticias):
        if i in usadas:
            continue

        grupo = [base]
        usadas.add(i)
        fontes_no_grupo = {base["fonte"]}

        for j, candidata in enumerate(noticias):
            if j in usadas or candidata["fonte"] in fontes_no_grupo:
                continue

            if candidata["ambito"] != base["ambito"]:
                continue

            sim = similaridade_cosseno(base["vetor"], candidata["vetor"])
            if sim >= LIMIAR_SIMILARIDADE:
                grupo.append(candidata)
                usadas.add(j)
                fontes_no_grupo.add(candidata["fonte"])

        clusters.append({
            "ambito": base["ambito"],
            "score_popularidade": calcular_popularidade(grupo),
            "itens": grupo,
        })

    clusters.sort(key=lambda c: c["score_popularidade"], reverse=True)
    return clusters


def avaliar_grupo(grupo: list[dict]) -> dict:
    contexto = ""
    for idx, item in enumerate(grupo, 1):
        contexto += (
            f"\n[Fonte {idx}: {item['fonte']} | Peso Editorial: {item['peso_fonte']}]\n"
            f"Título: {item['titulo']}\n"
            f"Resumo: {item['resumo']}\n"
        )

    prompt = f"""
Você é um editor jornalístico e analista de checagem de fatos.
Com base nos relatos abaixo (que podem estar em português, inglês ou espanhol), produza a síntese em PORTUGUÊS DO BRASIL.

Regras obrigatórias:
1. "manchete_consolidada": Título jornalístico claro e neutro em português.
2. "resumo_fato": Escreva um resumo direto e objetivo do acontecimento em 2 a 3 frases (o que aconteceu, onde, quem está envolvido e qual o impacto). NÃO explique a nota de confiabilidade e NÃO cite "segundo as fontes" neste campo.
3. "nivel_confiabilidade":
  - 85 a 100: Confirmado por 3 ou mais fontes sem contradições factuais.
  - 65 a 84: Confirmado por 2 fontes sem contradições relevantes.
  - 40 a 64: Apenas 1 fonte reportou ou faltam detalhes essenciais.
  - 0 a 39: Contradições graves, tom sensacionalista ou ausência de base verificável.

Relatos:
{contexto}
"""

    response = chat(
        model=MODELO_LLM,
        messages=[{"role": "user", "content": prompt}],
        format=AnaliseNoticia.model_json_schema(),
        options={"temperature": 0.1},
    )

    analise = AnaliseNoticia.model_validate_json(response.message.content)
    dados = analise.model_dump()
    dados["links"] = [item["link"] for item in grupo]
    return dados


def executar_pipeline_sync():
    if ESTADO_COLETA["em_andamento"]:
        return

    atualizar_status("1/3 • Lendo feeds RSS", 0, len(FEEDS), "Iniciando coleta nos 13 portais...")
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Coletando feeds Brasil e Mundo...")

    novos = 0
    try:
        noticias = coletar_e_vetorizar(limite_por_feed=12)
        clusters = agrupar_semanticamente(noticias)

        top_brasil = [c for c in clusters if c["ambito"] == "Brasil"][:10]
        top_mundo = [c for c in clusters if c["ambito"] == "Mundo"][:10]
        selecionados = top_brasil + top_mundo

        pendentes = []
        for cluster in selecionados:
            grupo = cluster["itens"]
            links_ordenados = sorted(item["link"] for item in grupo)
            evento_hash = hashlib.sha256("|".join(links_ordenados).encode()).hexdigest()
            if not evento_ja_processado(evento_hash):
                pendentes.append((evento_hash, cluster))

        total_pendentes = len(pendentes)
        for idx, (evento_hash, cluster) in enumerate(pendentes, start=1):
            restante = total_pendentes - idx
            grupo = cluster["itens"]
            manchete_preview = grupo[0]["titulo"][:65]
            atualizar_status(
                "3/3 • Resumindo com IA",
                idx,
                total_pendentes,
                f"Evento {idx}/{total_pendentes} (faltam {restante}): {manchete_preview}...",
            )
            try:
                resultado = avaliar_grupo(grupo)
                salvar_analise(
                    evento_hash,
                    cluster["ambito"],
                    cluster["score_popularidade"],
                    resultado,
                )
                novos += 1
            except Exception as e:
                print(f"[ERRO LLM] Falha ao avaliar grupo: {e}")

        print(f"[{datetime.now().strftime('%H:%M:%S')}] Ciclo finalizado. Novos eventos: {novos}")
    finally:
        ESTADO_COLETA.update({
            "em_andamento": False,
            "etapa": "Concluído",
            "percentual": 100,
            "detalhe": f"Coleta finalizada! {novos} novo(s) evento(s) adicionado(s).",
        })


async def loop_agendado():
    while True:
        await asyncio.to_thread(executar_pipeline_sync)
        await asyncio.sleep(INTERVALO_COLETA_SEGUNDOS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    task = asyncio.create_task(loop_agendado())
    yield
    task.cancel()


app = FastAPI(title="API Checagem de Notícias IA", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _formatar_row(r) -> dict:
    return {
        "id": r["id"],
        "ambito": r["ambito"],
        "score_popularidade": r["score_popularidade"],
        "manchete": r["manchete"],
        "resumo": r["resumo"],
        "nivel_confiabilidade": r["nivel_confiabilidade"],
        "classificacao": r["classificacao"],
        "fontes": json.loads(r["fontes_json"]),
        "contradicoes": r["contradicoes"],
        "sinais_alerta": json.loads(r["sinais_alerta_json"]),
        "links": json.loads(r["links_json"]),
        "criado_em": r["criado_em"],
    }


@app.get("/status-coleta")
def obter_status_coleta():
    return ESTADO_COLETA


@app.get("/destaques")
def obter_destaques():
    """Retorna a notícia mais popular do Brasil e a mais popular do Mundo nas últimas horas."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        br = conn.execute(
            """
            SELECT * FROM noticias_analisadas
            WHERE ambito = 'Brasil'
            ORDER BY date(criado_em) DESC, score_popularidade DESC, id DESC
            LIMIT 1
            """
        ).fetchone()

        mundo = conn.execute(
            """
            SELECT * FROM noticias_analisadas
            WHERE ambito = 'Mundo'
            ORDER BY date(criado_em) DESC, score_popularidade DESC, id DESC
            LIMIT 1
            """
        ).fetchone()

    return {
        "brasil": _formatar_row(br) if br else None,
        "mundo": _formatar_row(mundo) if mundo else None,
    }


@app.get("/noticias")
def listar_noticias(
    min_confiabilidade: int = 0,
    ambito: str = "TODOS",
    ordenar: str = "popularidade",
    limite: int = 40,
):
    query = "SELECT * FROM noticias_analisadas WHERE nivel_confiabilidade >= ?"
    params = [min_confiabilidade]

    if ambito in ("Brasil", "Mundo"):
        query += " AND ambito = ?"
        params.append(ambito)

    if ordenar == "popularidade":
        query += " ORDER BY date(criado_em) DESC, score_popularidade DESC, id DESC LIMIT ?"
    else:
        query += " ORDER BY id DESC LIMIT ?"

    params.append(limite)

    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(query, params).fetchall()

    return [_formatar_row(r) for r in rows]


@app.post("/atualizar")
async def forcar_atualizacao(background_tasks: BackgroundTasks):
    if ESTADO_COLETA["em_andamento"]:
        return {"status": "Coleta já está em andamento"}
    background_tasks.add_task(executar_pipeline_sync)
    return {"status": "Coleta iniciada em segundo plano"}


app.mount("/", StaticFiles(directory="static", html=True), name="static")