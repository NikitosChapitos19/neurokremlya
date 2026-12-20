"""
НейроКремля — обучаемый ИИ-ассистент.
Запуск: python neurokremlya.py
Открой: http://127.0.0.1:8000
"""

import os, re, json, time, hashlib, warnings
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import uvicorn

from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

# --- Лемматизация ---
HAS_MORPH = False
_MorphCls = None
try:
    import pymorphy3 as _pm
    _MorphCls = _pm.MorphAnalyzer
    HAS_MORPH = True
except ImportError:
    try:
        import pymorphy2 as _pm
        _MorphCls = _pm.MorphAnalyzer
        HAS_MORPH = True
    except ImportError:
        pass

# ============ КОНФИГ ============
BOT_NAME = "НейроКремля"
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

BASE_DIR = Path(__file__).parent
CACHE_DIR = Path("C:/nk_cache") if os.name == "nt" else (BASE_DIR / "model_cache")
DATA_FILE = BASE_DIR / "neurokremlya.json"

THRESHOLD_HIGH = 0.75
THRESHOLD_LOW = 0.45

SYNONYMS = {
    "привет": ["здравствуй", "здорово", "хай", "приветствую", "салют"],
    "пока": ["прощай", "до свидания", "бай", "увидимся"],
    "зовут": ["называют", "имя", "звать"],
    "работает": ["функционирует", "действует"],
    "большой": ["огромный", "крупный", "большущий"],
    "маленький": ["малый", "небольшой", "крошечный", "мелкий"],
    "быстрый": ["скорый", "шустрый"],
    "красивый": ["прекрасный", "великолепный", "симпатичный"],
    "умный": ["смышлёный", "толковый", "сообразительный"],
    "еда": ["пища", "кушанье", "провизия"],
    "автомобиль": ["машина", "авто", "тачка", "транспорт"],
    "компьютер": ["пк", "ноутбук"],
    "телефон": ["мобильник", "смартфон", "трубка"],
    "деньги": ["средства", "финансы", "капитал"],
    "работа": ["труд", "служба"],
    "дом": ["жилище", "квартира", "жильё"],
    "учить": ["обучать", "преподавать", "наставлять"],
    "знать": ["ведать", "понимать", "разбираться"],
    "нравится": ["люблю", "обожаю", "предпочитаю"],
    "бояться": ["страшиться", "пугаться"],
}

_SYN_MAP = {}
for _c, _s in SYNONYMS.items():
    _SYN_MAP[_c] = _c
    for _x in _s:
        _SYN_MAP[_x] = _c

STOPWORDS = set("""
и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только
ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже или ни
быть был него до вас нибудь опять уж вам сказал ведь там потом себя ничего ей может они
тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под
будет ж тогда кто этот того потому этого какой совсем ним здесь этом один почти мой тем
чтобы нее сейчас были куда зачем всех никогда можно при наконец два об другой хоть после
над больше тот через эти нас про всего них какая много разве три эту моя впрочем хорошо
свою этой перед иногда лучше чуть том нельзя такой им более всегда конечно всю между
""".split())


# ============ ПАМЯТЬ ============

class Memory:
    def __init__(self, data_file: Path = DATA_FILE):
        self.data_file = data_file
        self.entries: list[dict] = []
        self.emb_matrix: Optional[np.ndarray] = None
        self.bm25: Optional[BM25Okapi] = None
        self.dim = 0
        self.model: Optional[SentenceTransformer] = None
        self.morph = _MorphCls() if HAS_MORPH else None
        self._cache_emb: dict[str, np.ndarray] = {}

    def init_model(self):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        print(f"📁 Кэш модели: {CACHE_DIR.resolve()}")
        self.model = SentenceTransformer(
            MODEL_NAME, cache_folder=str(CACHE_DIR), device="cpu"
        )
        self.dim = self.model.get_sentence_embedding_dimension()

    def lemmatize(self, text: str) -> str:
        if not self.morph:
            return text.lower()
        words = re.findall(r"[\w']+", text.lower())
        return " ".join(self.morph.parse(w)[0].normal_form for w in words)

    def apply_synonyms(self, text: str) -> str:
        return " ".join(_SYN_MAP.get(w, w) for w in text.split())

    def preprocess(self, text: str) -> str:
        text = text.lower().strip()
        text = self.apply_synonyms(text)
        text = self.lemmatize(text)
        text = self.apply_synonyms(text)
        return text

    def tokens(self, text: str) -> list[str]:
        return [w for w in self.preprocess(text).split() if w not in STOPWORDS]

    def embed(self, texts: list[str]) -> np.ndarray:
        out = []
        to_compute, idx = [], []
        for i, t in enumerate(texts):
            h = hashlib.md5(t.encode()).hexdigest()
            if h in self._cache_emb:
                out.append(self._cache_emb[h])
            else:
                to_compute.append(t)
                idx.append(i)
                out.append(None)
        if to_compute:
            vecs = self.model.encode(
                to_compute, normalize_embeddings=True,
                show_progress_bar=False, convert_to_numpy=True
            ).astype(np.float32, copy=False)
            for j, i in enumerate(idx):
                out[i] = vecs[j]
                h = hashlib.md5(texts[i].encode()).hexdigest()
                self._cache_emb[h] = vecs[j]
        return np.vstack(out)

    def load(self):
        if not self.data_file.exists():
            return
        try:
            with open(self.data_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.entries = data.get("entries", data) if isinstance(data, dict) else data
            if self.entries:
                self._rebuild_indexes()
        except Exception as e:
            print(f"⚠️  Ошибка загрузки базы: {e}")

    def save(self):
        payload = {"version": 2, "entries": self.entries}
        tmp = self.data_file.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        tmp.replace(self.data_file)

    def _rebuild_indexes(self):
        pre = [e["question"] for e in self.entries]
        self.emb_matrix = self.embed(pre)
        corpus = [self.tokens(e["raw_question"]) for e in self.entries]
        self.bm25 = BM25Okapi(corpus) if corpus else None

    def teach(self, question: str, answer: str) -> dict:
        q = self.preprocess(question)
        vec = self.embed([q])[0]
        entry = {
            "question": q,
            "raw_question": question,
            "answer": answer,
            "created": time.time(),
        }
        self.entries.append(entry)
        if self.emb_matrix is None:
            self.emb_matrix = vec[None, :]
        else:
            self.emb_matrix = np.vstack([self.emb_matrix, vec])
        corpus = [self.tokens(e["raw_question"]) for e in self.entries]
        self.bm25 = BM25Okapi(corpus)
        self.save()
        return entry

    def remove(self, idx: int):
        if 0 <= idx < len(self.entries):
            self.entries.pop(idx)
            self._rebuild_indexes()
            self.save()

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if not self.entries:
            return []
        qv = self.embed([self.preprocess(query)])[0]
        sem_scores = self.emb_matrix @ qv

        if self.bm25 is not None:
            bm25_scores = np.array(self.bm25.get_scores(self.tokens(query)))
            mx = bm25_scores.max()
            if mx > 0:
                bm25_scores = bm25_scores / mx
        else:
            bm25_scores = np.zeros(len(self.entries))

        combined = 0.7 * sem_scores + 0.3 * bm25_scores

        k = min(top_k, len(combined))
        idx_part = np.argpartition(-combined, k - 1)[:k]
        idx_sorted = idx_part[np.argsort(-combined[idx_part])]

        results = []
        for i in idx_sorted:
            results.append({
                "index": int(i),
                "entry": self.entries[i],
                "score": float(combined[i]),
                "semantic": float(sem_scores[i]),
                "lexical": float(bm25_scores[i]),
            })
        return results


# ============ ГЛУБОКОЕ МЫШЛЕНИЕ ============

class DeepThinker:
    def __init__(self, memory: Memory):
        self.mem = memory

    def analyze_query(self, query: str) -> dict:
        words = query.split()
        is_question = any(w in query.lower() for w in
                          ("?", "как", "что", "где", "когда", "почему", "зачем",
                           "кто", "сколько", "какой", "какая", "какое"))
        return {
            "length": len(words),
            "is_question": is_question,
            "keywords": self.mem.tokens(query),
        }

    def decompose(self, query: str) -> list[str]:
        parts = re.split(r"[?.!;]|,\s*(?:и|а|но)\s+", query)
        parts = [p.strip() for p in parts if p.strip()]
        if len(parts) <= 1 and " и " in query.lower():
            parts = [p.strip() for p in query.split(" и ") if p.strip()]
        return parts if parts else [query]

    def think(self, query: str) -> dict:
        trace = []
        t0 = time.time()

        analysis = self.analyze_query(query)
        trace.append({
            "step": "Анализ запроса",
            "details": f"Слов: {analysis['length']}, "
                       f"вопрос: {'да' if analysis['is_question'] else 'нет'}, "
                       f"ключевые слова: {', '.join(analysis['keywords'][:5]) or '—'}",
        })

        subqueries = self.decompose(query)
        trace.append({
            "step": "Декомпозиция",
            "details": f"Подвопросов: {len(subqueries)} — "
                       + "; ".join(f"«{q}»" for q in subqueries[:3]),
        })

        all_results = []
        for sq in subqueries:
            res = self.mem.search(sq, top_k=5)
            all_results.append({"subquery": sq, "results": res})
        trace.append({
            "step": "Поиск в памяти",
            "details": f"Найдено кандидатов: "
                       f"{sum(len(r['results']) for r in all_results)}",
        })

        best_score = 0.0
        best_entry = None
        candidates = []
        for grp in all_results:
            for r in grp["results"]:
                candidates.append(r)
                if r["score"] > best_score:
                    best_score = r["score"]
                    best_entry = r["entry"]

        trace.append({
            "step": "Синтез",
            "details": (f"Лучший кандидат: «{best_entry['raw_question']}» "
                        f"(оценка {best_score:.2f})" if best_entry else "нет кандидатов"),
        })

        if best_entry is None:
            decision, reason = "unknown", "База знаний пуста или ничего не найдено"
        elif best_score >= THRESHOLD_HIGH:
            decision, reason = "confident", f"Высокая уверенность ({best_score:.2f} ≥ {THRESHOLD_HIGH})"
        elif best_score >= THRESHOLD_LOW:
            decision, reason = "uncertain", f"Средняя уверенность ({best_score:.2f}) — нужен выбор"
        else:
            decision, reason = "unknown", f"Низкая уверенность ({best_score:.2f} < {THRESHOLD_LOW})"

        trace.append({"step": "Критика", "details": reason})
        elapsed = (time.time() - t0) * 1000
        trace.append({"step": "Итог", "details": f"Обработано за {elapsed:.0f} мс"})

        return {
            "decision": decision,
            "answer": best_entry["answer"] if best_entry else None,
            "entry": best_entry,
            "score": best_score,
            "candidates": candidates[:3],
            "trace": trace,
        }


# ============ FastAPI ============

memory = Memory()
thinker: Optional[DeepThinker] = None


@asynccontextmanager
async def lifespan(app):
    global thinker
    print(f"🔄 Загружаю модель для {BOT_NAME}...")
    memory.init_model()
    memory.load()
    thinker = DeepThinker(memory)
    print(f"✅ Готово. Записей в базе: {len(memory.entries)}")
    print(f"🌐 Открой http://127.0.0.1:8000")
    yield
    print("👋 До встречи!")


app = FastAPI(title=BOT_NAME, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")


class AskReq(BaseModel):
    query: str
    deep: bool = True


class TeachReq(BaseModel):
    question: str
    answer: str


class ConfirmReq(BaseModel):
    query: str
    chosen_index: int
    answer: Optional[str] = None


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {
        "request": request,
        "bot_name": BOT_NAME,
    })


@app.post("/api/ask")
def api_ask(req: AskReq):
    if not req.query.strip():
        raise HTTPException(400, "Пустой запрос")
    if req.deep:
        return thinker.think(req.query)
    res = memory.search(req.query, top_k=3)
    if not res:
        return {"decision": "unknown", "answer": None, "candidates": [], "trace": []}
    best = res[0]
    if best["score"] >= THRESHOLD_HIGH:
        d = "confident"
    elif best["score"] >= THRESHOLD_LOW:
        d = "uncertain"
    else:
        d = "unknown"
    return {"decision": d, "answer": best["entry"]["answer"],
            "score": best["score"], "candidates": res[:3], "trace": []}


@app.post("/api/teach")
def api_teach(req: TeachReq):
    if not req.question.strip() or not req.answer.strip():
        raise HTTPException(400, "Пустые поля")
    e = memory.teach(req.question.strip(), req.answer.strip())
    return {"ok": True, "entry": e, "total": len(memory.entries)}


@app.post("/api/confirm")
def api_confirm(req: ConfirmReq):
    res = memory.search(req.query, top_k=5)
    chosen = None
    for r in res:
        if r["index"] == req.chosen_index:
            chosen = r["entry"]
            break
    if chosen is None:
        raise HTTPException(404, "Вариант не найден")
    return {"ok": True, "answer": chosen["answer"]}


@app.get("/api/list")
def api_list():
    return {"entries": [
        {"index": i, "question": e["raw_question"], "answer": e["answer"]}
        for i, e in enumerate(memory.entries)
    ]}


@app.delete("/api/delete/{idx}")
def api_delete(idx: int):
    memory.remove(idx)
    return {"ok": True, "total": len(memory.entries)}


@app.post("/api/clear")
def api_clear():
    memory.entries.clear()
    memory.emb_matrix = None
    memory.bm25 = None
    memory.save()
    return {"ok": True}


@app.get("/api/stats")
def api_stats():
    return {
        "total": len(memory.entries),
        "dim": memory.dim,
        "model": MODEL_NAME,
        "morph": HAS_MORPH,
        "file": str(memory.data_file.resolve()),
    }


# ============ ЗАПУСК ============

def main():
    print(f"""
╔══════════════════════════════════════════════════════╗
║              🧠  Н Е Й Р О К Р Е М Л Я  🧠           ║
║     Веб-интерфейс · Глубокое мышление · Умный поиск  ║
╚══════════════════════════════════════════════════════╝
""")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")


if __name__ == "__main__":
    main()
