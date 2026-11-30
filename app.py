"""
WONKIE AI — Advanced Memory & Context Retention Edition
FastAPI + Groq (OpenAI-compatible) + Supabase (auth, DB, pgvector) + embedded console.

Adds:
  • Persistent conversation history with restore on reload
  • Conversation summaries for long threads
  • Automatic memory extraction (facts, preferences, decisions, project info)
  • Hybrid retrieval: PostgreSQL full-text search (always) + pgvector (optional)
  • Memory management dashboard
  • Project-scoped memory
"""
import asyncio
import json
import logging
import os
import re
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import asyncpg
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse
from openai import OpenAI
from pgvector.asyncpg import register_vector
from pydantic import BaseModel
from pydantic_settings import BaseSettings
from supabase import create_client, Client

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("wonkie")


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
class Settings(BaseSettings):
    OPENAI_API_KEY: str = ""            # Groq key (kept as OPENAI_API_KEY for compatibility)
    SUPABASE_URL: str = ""
    SUPABASE_ANON_KEY: str = ""
    SUPABASE_SERVICE_ROLE_KEY: str = ""
    DATABASE_URL: str = ""
    APP_URL: str = "http://localhost:8000"
    GEMINI_API_KEY: str = ""            # optional — enables semantic memory search
    GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"
    EMBEDDING_MODEL: str = "text-embedding-004"   # Gemini model when GEMINI_API_KEY is set

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()

llm = OpenAI(api_key=settings.OPENAI_API_KEY, base_url=settings.GROQ_BASE_URL)
supabase_anon: Client = create_client(settings.SUPABASE_URL, settings.SUPABASE_ANON_KEY)
supabase_service: Client = create_client(settings.SUPABASE_URL, settings.SUPABASE_SERVICE_ROLE_KEY)

db_pool: Optional[asyncpg.Pool] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global db_pool
    if settings.DATABASE_URL:
        db_pool = await asyncpg.create_pool(
            settings.DATABASE_URL, min_size=1, max_size=5, init=register_vector
        )
    yield
    if db_pool:
        await db_pool.close()


app = FastAPI(lifespan=lifespan)


# ---------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------
async def get_current_user(authorization: str = Header(default="")):
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    token = authorization.replace("Bearer ", "", 1)
    try:
        user_resp = supabase_anon.auth.get_user(token)
        if not user_resp or not user_resp.user:
            raise HTTPException(status_code=401, detail="Invalid token")
        return user_resp.user
    except Exception as exc:
        logger.warning("Auth failure: %s", exc)
        raise HTTPException(status_code=401, detail="Invalid token")


# ---------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------
AGENT_MODELS = {
    "main": "openai/gpt-oss-120b",
    "research": "openai/gpt-oss-120b",
    "coding": "openai/gpt-oss-120b",
    "personal": "openai/gpt-oss-120b",
    "business": "openai/gpt-oss-120b",
}

AGENT_INSTRUCTIONS = {
    "main": (
        "You are WONKIE MAIN AGENT, the coordinator of a multi-agent workforce. "
        "You have access to the user's conversation history, prior decisions, and long-term memory. "
        "Use that context naturally — refer to earlier messages, projects, budgets, and preferences "
        "without asking the user to repeat themselves. If context is missing, say so honestly rather "
        "than inventing a memory. Delegate specialized work via the delegate tool."
    ),
    "research": (
        "You are WONKIE RESEARCH AGENT. You do NOT have live web access in this configuration. "
        "Use your training knowledge and the provided context. Flag when facts may be outdated."
    ),
    "coding": (
        "You are WONKIE CODING AGENT. Write and review code, explain trade-offs, and include tests. "
        "You cannot execute code in this configuration."
    ),
    "personal": (
        "You are WONKIE PERSONAL ASSISTANT. Help with tasks, reminders, schedules, drafts, and summaries."
    ),
    "business": (
        "You are WONKIE BUSINESS AGENT. Analyze markets and financials. "
        "Clearly separate actual data from estimates."
    ),
}


# ---------------------------------------------------------------------
# Embedding (optional — activates when GEMINI_API_KEY is present)
# ---------------------------------------------------------------------
async def compute_embedding(text: str) -> Optional[List[float]]:
    """Return a 1536-dim embedding, or None if no provider is configured."""
    if not settings.GEMINI_API_KEY:
        return None
    try:
        import httpx
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{settings.EMBEDDING_MODEL}:embedContent?key={settings.GEMINI_API_KEY}"
        )
        payload = {"model": f"models/{settings.EMBEDDING_MODEL}", "content": {"parts": [{"text": text}]}}
        async with httpx.AsyncClient(timeout=20) as client:
            r = await client.post(url, json=payload)
            r.raise_for_status()
            vec = r.json()["embedding"]["values"]
        # Gemini text-embedding-004 returns 768 dims; pad/truncate to 1536 for schema compatibility
        if len(vec) < 1536:
            vec = vec + [0.0] * (1536 - len(vec))
        return vec[:1536]
    except Exception as exc:
        logger.warning("embedding skipped: %s", exc)
        return None


# ---------------------------------------------------------------------
# Memory retrieval (hybrid)
# ---------------------------------------------------------------------
async def retrieve_memories(user_id: str, query: str, limit: int = 8) -> List[Dict[str, Any]]:
    """Keyword search always runs; vector search runs only if embeddings are available."""
    if not db_pool:
        return []
    results: Dict[int, Dict[str, Any]] = {}

    # --- keyword pass ---
    try:
        async with db_pool.acquire() as conn:
            rows = await conn.fetch(
                "select id, content, memory_type, importance, confidence, rank "
                "from public.search_memory_keyword($1::uuid, $2, $3)",
                user_id, query, limit,
            )
            for r in rows:
                results[r["id"]] = {
                    "id": r["id"],
                    "content": r["content"],
                    "memory_type": r["memory_type"],
                    "importance": r["importance"],
                    "score": float(r["rank"]) + 0.05 * (r["importance"] or 5),
                }
    except Exception as exc:
        logger.warning("keyword search failed: %s", exc)

    # --- vector pass (only when embeddings exist) ---
    emb = await compute_embedding(query)
    if emb is not None:
        try:
            async with db_pool.acquire() as conn:
                rows = await conn.fetch(
                    "select id, content, memory_type, importance, similarity "
                    "from public.match_memory($1::vector, 0.65, $2, $3::uuid)",
                    emb, limit, user_id,
                )
                for r in rows:
                    cur = results.get(r["id"])
                    score = float(r["similarity"]) + 0.05 * (r["importance"] or 5)
                    if cur:
                        cur["score"] = max(cur["score"], score)
                    else:
                        results[r["id"]] = {
                            "id": r["id"],
                            "content": r["content"],
                            "memory_type": r["memory_type"],
                            "importance": r["importance"],
                            "score": score,
                        }
        except Exception as exc:
            logger.warning("vector search failed: %s", exc)

    ranked = sorted(results.values(), key=lambda x: x["score"], reverse=True)[:limit]
    return ranked


def format_memory_block(memories: List[Dict[str, Any]]) -> str:
    if not memories:
        return "(No relevant memories found.)"
    lines = ["Relevant long-term memory:"]
    for m in memories:
        lines.append(f"- [{m['memory_type']}] {m['content']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------
# Memory storage + extraction
# ---------------------------------------------------------------------
MEMORY_TYPES = {"fact", "preference", "project", "decision", "instruction", "commitment"}

EXTRACTION_PROMPT = """You extract long-term memories from a conversation exchange.
Return ONLY a JSON array (no prose, no markdown fences). Each element:
{
  "content": "concise self-contained statement from the user's perspective",
  "memory_type": "fact" | "preference" | "project" | "decision" | "instruction" | "commitment",
  "importance": 1-10,
  "confidence": 0.0-1.0,
  "is_inferred": true | false
}

Rules:
- Only extract information the USER explicitly stated or clearly implied.
- Do not extract temporary states ("I'm tired today").
- Never extract passwords, API keys, tokens, or financial credentials.
- Do not extract the assistant's suggestions unless the user agreed.
- If nothing is worth remembering, return [].
"""


async def extract_memories(user_id: str, conversation_id: str, user_msg: str, assistant_msg: str) -> None:
    """Fire-and-forget extraction. Never raises to the caller."""
    try:
        prompt = (
            "USER MESSAGE:\n" + user_msg +
            "\n\nASSISTANT RESPONSE:\n" + assistant_msg[:3000]
        )
        resp = llm.chat.completions.create(
            model=AGENT_MODELS["main"],
            messages=[
                {"role": "system", "content": EXTRACTION_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=800,
        )
        raw = (resp.choices[0].message.content or "").strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
        items = json.loads(raw)
        if not isinstance(items, list):
            return
    except Exception as exc:
        logger.warning("extraction parse failed: %s", exc)
        return

    if not db_pool:
        return

    for item in items:
        content = (item.get("content") or "").strip()
        mtype = (item.get("memory_type") or "fact").lower()
        if not content or mtype not in MEMORY_TYPES:
            continue
        importance = max(1, min(10, int(item.get("importance", 5))))
        confidence = max(0.0, min(1.0, float(item.get("confidence", 1.0))))
        is_inferred = bool(item.get("is_inferred", False))

        try:
            async with db_pool.acquire() as conn:
                # Deduplicate: skip if a near-identical memory exists
                dup = await conn.fetchval(
                    "select id from public.memory_chunks "
                    "where user_id = $1 and lower(content) = lower($2) limit 1",
                    user_id, content,
                )
                if dup:
                    continue
                emb = await compute_embedding(content)
                await conn.execute(
                    "insert into public.memory_chunks "
                    "(user_id, source_type, source_id, content, embedding, memory_type, importance, confidence, is_inferred) "
                    "values ($1,$2,$3,$4,$5,$6,$7,$8,$9)",
                    user_id, "conversation", conversation_id, content, emb,
                    mtype, importance, confidence, is_inferred,
                )
        except Exception as exc:
            logger.warning("memory insert failed: %s", exc)


# ---------------------------------------------------------------------
# Conversation summarization
# ---------------------------------------------------------------------
SUMMARIZATION_PROMPT = """Summarize the conversation below for future context. Preserve:
- Key facts the user shared
- Preferences and standing instructions
- Project details and technical decisions
- Unresolved questions and open commitments
- Corrections the user made

Be concise (max ~250 words), bulleted, and lossless for decisions.
"""


async def maybe_summarize(conversation_id: str, user_id: str) -> None:
    """Summarize when the thread grows past 20 messages. Never raises."""
    if not db_pool:
        return
    try:
        async with db_pool.acquire() as conn:
            count = await conn.fetchval(
                "select count(*) from public.messages where conversation_id = $1::uuid",
                conversation_id,
            )
            if count is None or count < 20 or count % 10 != 0:
                return  # only refresh every 10 messages once past the threshold

            rows = await conn.fetch(
                "select role, content from public.messages "
                "where conversation_id = $1::uuid order by created_at",
                conversation_id,
            )
        transcript = "\n".join(f"{r['role'].upper()}: {r['content']}" for r in rows)[-12000:]

        resp = llm.chat.completions.create(
            model=AGENT_MODELS["main"],
            messages=[
                {"role": "system", "content": SUMMARIZATION_PROMPT},
                {"role": "user", "content": transcript},
            ],
            temperature=0.2,
            max_tokens=600,
        )
        summary = (resp.choices[0].message.content or "").strip()
        if not summary:
            return

        async with db_pool.acquire() as conn:
            await conn.execute(
                "insert into public.conversation_summaries "
                "(conversation_id, user_id, summary, message_count, last_message_at) "
                "values ($1::uuid,$2::uuid,$3,$4,now()) "
                "on conflict (conversation_id) do update set "
                "summary = excluded.summary, message_count = excluded.message_count, "
                "last_message_at = now(), updated_at = now()",
                conversation_id, user_id, summary, count,
            )
    except Exception as exc:
        logger.warning("summarization failed: %s", exc)


# ---------------------------------------------------------------------
# Context builder
# ---------------------------------------------------------------------
async def build_context(user_id: str, conversation_id: Optional[str], user_message: str):
    """Return (system_instructions, recent_messages, conversation_id)."""
    recent: List[Dict[str, str]] = []
    summary_text = ""
    conv_id = conversation_id

    if conv_id:
        try:
            rows = (
                supabase_service.table("messages")
                .select("role,content")
                .eq("conversation_id", conv_id)
                .order("created_at")
                .limit(15)
                .execute()
            )
            recent = [{"role": r["role"], "content": r["content"]} for r in (rows.data or [])]
        except Exception as exc:
            logger.warning("history load failed: %s", exc)

        try:
            s = (
                supabase_service.table("conversation_summaries")
                .select("summary")
                .eq("conversation_id", conv_id)
                .limit(1)
                .execute()
            )
            if s.data:
                summary_text = s.data[0]["summary"]
        except Exception as exc:
            logger.warning("summary load failed: %s", exc)

    memories = await retrieve_memories(user_id, user_message)
    memory_block = format_memory_block(memories)

    system = AGENT_INSTRUCTIONS["main"]
    if summary_text:
        system += "\n\nConversation summary (compressed history):\n" + summary_text
    system += "\n\n" + memory_block
    system += (
        "\n\nUse the above memory and summary to answer naturally. "
        "If the user references something from earlier, resolve it from this context. "
        "If the information is not present, say you don't have it rather than guessing."
    )
    return system, recent, conv_id


# ---------------------------------------------------------------------
# Agent execution
# ---------------------------------------------------------------------
async def run_specialist(agent_name: str, task: str) -> str:
    try:
        resp = llm.responses.create(
            model=AGENT_MODELS[agent_name],
            instructions=AGENT_INSTRUCTIONS[agent_name],
            input=[{"role": "user", "content": task}],
        )
        return resp.output_text
    except Exception as exc:
        logger.exception("Specialist %s failed", agent_name)
        return f"[{agent_name} error] {exc}"


async def run_main_agent(system: str, user_message: str, history: List[Dict[str, str]]) -> str:
    delegate_schema = {
        "type": "function",
        "name": "delegate",
        "description": "Delegate a task to a specialized agent.",
        "parameters": {
            "type": "object",
            "properties": {
                "agent_name": {"type": "string", "enum": ["research", "coding", "personal", "business"]},
                "task": {"type": "string"},
            },
            "required": ["agent_name", "task"],
        },
    }

    input_items: List[Dict[str, Any]] = []
    for turn in history[-10:]:
        input_items.append({"role": turn["role"], "content": turn["content"]})
    input_items.append({"role": "user", "content": user_message})

    for _ in range(6):
        resp = llm.responses.create(
            model=AGENT_MODELS["main"],
            instructions=system,
            input=input_items,
            tools=[delegate_schema],
        )
        calls = [item for item in resp.output if getattr(item, "type", "") == "function_call"]
        if not calls:
            return resp.output_text

        async def _exec(tc):
            args = json.loads(tc.arguments)
            return {
                "type": "function_call_output",
                "call_id": tc.call_id,
                "output": await run_specialist(args.get("agent_name", ""), args.get("task", "")),
            }

        outputs = await asyncio.gather(*[_exec(c) for c in calls])
        input_items.extend(outputs)

    return "The main agent exceeded its tool-call budget. Please refine the request."


# ---------------------------------------------------------------------
# API
# ---------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None


class MemoryCreate(BaseModel):
    content: str
    memory_type: str = "fact"
    importance: int = 5
    confidence: float = 1.0
    project_key: Optional[str] = None


class MemoryUpdate(BaseModel):
    content: Optional[str] = None
    importance: Optional[int] = None
    confidence: Optional[float] = None
    memory_type: Optional[str] = None


@app.get("/healthz")
async def healthz():
    return {"status": "ok", "embeddings": bool(settings.GEMINI_API_KEY)}


@app.post("/chat")
async def chat(req: ChatRequest, user=Depends(get_current_user)):
    user_id = str(user.id)

    # 1. Resolve / create conversation
    conv_id = req.conversation_id
    if not conv_id:
        try:
            conv = supabase_service.table("conversations").insert(
                {"user_id": user_id, "title": req.message[:60]}
            ).execute()
            conv_id = conv.data[0]["id"]
        except Exception as exc:
            logger.warning("conversation create failed: %s", exc)

    # 2. Build context (recent messages + summary + relevant memories)
    system, history, conv_id = await build_context(user_id, conv_id, req.message)

    # 3. Run main agent
    try:
        answer = await run_main_agent(system, req.message, history)
    except Exception as exc:
        logger.exception("Main agent failed")
        raise HTTPException(status_code=500, detail=f"Agent error: {exc}")

    # 4. Persist both turns
    try:
        if conv_id:
            supabase_service.table("messages").insert([
                {"conversation_id": conv_id, "role": "user", "content": req.message},
                {"conversation_id": conv_id, "role": "assistant", "agent_name": "main", "content": answer},
            ]).execute()
    except Exception as exc:
        logger.warning("persist conversation failed: %s", exc)

    # 5. Post-turn background work (non-blocking)
    if conv_id:
        asyncio.create_task(_post_turn(user_id, conv_id, req.message, answer))

    return {"reply": answer, "conversation_id": conv_id}


async def _post_turn(user_id: str, conv_id: str, user_msg: str, answer: str):
    """Runs after the response is sent: extraction + summarization."""
    settings_row = await _get_memory_settings(user_id)
    if settings_row.get("auto_extract", True):
        await extract_memories(user_id, conv_id, user_msg, answer)
    if settings_row.get("auto_summarize", True):
        await maybe_summarize(conv_id, user_id)


async def _get_memory_settings(user_id: str) -> Dict[str, Any]:
    try:
        r = supabase_service.table("memory_settings").select("*").eq("user_id", user_id).limit(1).execute()
        if r.data:
            return r.data[0]
        # seed defaults
        supabase_service.table("memory_settings").insert(
            {"user_id": user_id, "auto_extract": True, "auto_summarize": True}
        ).execute()
    except Exception as exc:
        logger.warning("memory settings read failed: %s", exc)
    return {"auto_extract": True, "auto_summarize": True}


# ---------- Conversation APIs ----------
@app.get("/conversations")
async def list_conversations(user=Depends(get_current_user)):
    user_id = str(user.id)
    try:
        r = (
            supabase_service.table("conversations")
            .select("id,title,created_at,updated_at")
            .eq("user_id", user_id)
            .order("updated_at", desc=True)
            .limit(50)
            .execute()
        )
        return {"conversations": r.data or []}
    except Exception as exc:
        logger.warning("list conversations failed: %s", exc)
        return {"conversations": []}


@app.get("/conversations/{conversation_id}/messages")
async def get_conversation(conversation_id: str, user=Depends(get_current_user)):
    user_id = str(user.id)
    # verify ownership
    try:
        c = (
            supabase_service.table("conversations")
            .select("id")
            .eq("id", conversation_id)
            .eq("user_id", user_id)
            .limit(1)
            .execute()
        )
        if not c.data:
            raise HTTPException(status_code=404, detail="Conversation not found")
        m = (
            supabase_service.table("messages")
            .select("role,content,agent_name,created_at")
            .eq("conversation_id", conversation_id)
            .order("created_at")
            .execute()
        )
        return {"messages": m.data or []}
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("get conversation failed: %s", exc)
        return {"messages": []}


@app.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str, user=Depends(get_current_user)):
    user_id = str(user.id)
    try:
        supabase_service.table("conversations").delete().eq("id", conversation_id).eq("user_id", user_id).execute()
        return {"ok": True}
    except Exception as exc:
        logger.warning("delete conversation failed: %s", exc)
        raise HTTPException(status_code=500, detail="Delete failed")


# ---------- Memory APIs ----------
@app.get("/memories")
async def list_memories(q: str = "", limit: int = 50, user=Depends(get_current_user)):
    user_id = str(user.id)
    try:
        if q.strip():
            async with db_pool.acquire() as conn:
                rows = await conn.fetch(
                    "select id, content, memory_type, importance, confidence, is_inferred, "
                    "source_type, source_id, project_key, created_at, updated_at "
                    "from public.memory_chunks "
                    "where user_id = $1::uuid "
                    "and to_tsvector('english', content) @@ plainto_tsquery('english', $2) "
                    "order by importance desc, created_at desc limit $3",
                    user_id, q, limit,
                )
            return {"memories": [dict(r) for r in rows]}
        r = (
            supabase_service.table("memory_chunks")
            .select("id,content,memory_type,importance,confidence,is_inferred,source_type,source_id,project_key,created_at,updated_at")
            .eq("user_id", user_id)
            .order("importance", desc=True)
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        return {"memories": r.data or []}
    except Exception as exc:
        logger.warning("list memories failed: %s", exc)
        return {"memories": []}


@app.post("/memories")
async def create_memory(body: MemoryCreate, user=Depends(get_current_user)):
    user_id = str(user.id)
    if body.memory_type not in MEMORY_TYPES:
        raise HTTPException(status_code=400, detail="Invalid memory_type")
    importance = max(1, min(10, body.importance))
    confidence = max(0.0, min(1.0, body.confidence))
    emb = await compute_embedding(body.content)
    if not db_pool:
        raise HTTPException(status_code=503, detail="Database unavailable")
    async with db_pool.acquire() as conn:
        row = await conn.fetchrow(
            "insert into public.memory_chunks "
            "(user_id, source_type, content, embedding, memory_type, importance, confidence, is_inferred, project_key) "
            "values ($1,'manual',$2,$3,$4,$5,$6,false,$7) returning id",
            user_id, body.content, emb, body.memory_type, importance, confidence, body.project_key,
        )
    return {"id": row["id"], "ok": True}


@app.patch("/memories/{memory_id}")
async def update_memory(memory_id: int, body: MemoryUpdate, user=Depends(get_current_user)):
    user_id = str(user.id)
    updates = {}
    if body.content is not None:
        updates["content"] = body.content
        updates["embedding"] = await compute_embedding(body.content)
    if body.memory_type is not None:
        if body.memory_type not in MEMORY_TYPES:
            raise HTTPException(status_code=400, detail="Invalid memory_type")
        updates["memory_type"] = body.memory_type
    if body.importance is not None:
        updates["importance"] = max(1, min(10, body.importance))
    if body.confidence is not None:
        updates["confidence"] = max(0.0, min(1.0, body.confidence))
    if not updates:
        return {"ok": True}
    try:
        supabase_service.table("memory_chunks").update(updates).eq("id", memory_id).eq("user_id", user_id).execute()
        return {"ok": True}
    except Exception as exc:
        logger.warning("update memory failed: %s", exc)
        raise HTTPException(status_code=500, detail="Update failed")


@app.delete("/memories/{memory_id}")
async def delete_memory(memory_id: int, user=Depends(get_current_user)):
    user_id = str(user.id)
    try:
        supabase_service.table("memory_chunks").delete().eq("id", memory_id).eq("user_id", user_id).execute()
        return {"ok": True}
    except Exception as exc:
        logger.warning("delete memory failed: %s", exc)
        raise HTTPException(status_code=500, detail="Delete failed")


@app.get("/memory-settings")
async def get_memory_settings(user=Depends(get_current_user)):
    return await _get_memory_settings(str(user.id))


@app.patch("/memory-settings")
async def update_memory_settings(body: Dict[str, Any], user=Depends(get_current_user)):
    user_id = str(user.id)
    payload = {
        "auto_extract": bool(body.get("auto_extract", True)),
        "auto_summarize": bool(body.get("auto_summarize", True)),
        "user_id": user_id,
    }
    try:
        supabase_service.table("memory_settings").upsert(payload, on_conflict="user_id").execute()
        return {"ok": True, **payload}
    except Exception as exc:
        logger.warning("memory settings update failed: %s", exc)
        raise HTTPException(status_code=500, detail="Update failed")


# ---------------------------------------------------------------------
# Embedded frontend
# ---------------------------------------------------------------------
INDEX_HTML = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"/>
<meta name="theme-color" content="#08080c"/>
<title>WONKIE AI — Command Centre</title>
<script src="https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2.47.0/dist/umd/supabase.js"></script>
<script>
  if (typeof supabase === "undefined") {
    document.write('<script src="https://unpkg.com/@supabase/supabase-js@2.47.0/dist/umd/supabase.js"><\/script>');
  }
</script>
<style>
  :root{
    color-scheme:dark;
    --bg-base:#08080c; --bg-elevated:#0d0d14; --bg-panel:#111119; --bg-panel-2:#15151f;
    --bg-input:#17171f; --bg-hover:#1a1a24;
    --border-subtle:#1c1c26; --border-default:#262633; --border-strong:#333342;
    --text-primary:#ececf4; --text-secondary:#9b9bab; --text-muted:#60606f;
    --accent-blue:#4f8cff; --accent-violet:#8b5cf6; --accent-cyan:#22d3ee;
    --accent-green:#10b981; --accent-amber:#f59e0b; --accent-red:#ef4444;
    --gradient-primary:linear-gradient(135deg,#4f8cff 0%,#8b5cf6 100%);
    --gradient-soft:linear-gradient(135deg,rgba(79,140,255,.12) 0%,rgba(139,92,246,.12) 100%);
    --shadow-md:0 8px 24px rgba(0,0,0,.4); --shadow-lg:0 16px 48px rgba(0,0,0,.5);
    --radius-sm:8px; --radius-md:12px; --radius-lg:16px; --radius-xl:20px; --radius-full:999px;
    --font-sans:'Inter',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;
    --font-mono:'JetBrains Mono','SF Mono',ui-monospace,Consolas,monospace;
    --sidebar-w:280px; --topbar-h:60px;
    --transition:cubic-bezier(.16,1,.3,1);
  }
  *{box-sizing:border-box}
  html,body{margin:0;padding:0;height:100%}
  body{font-family:var(--font-sans);background:var(--bg-base);color:var(--text-primary);
    font-size:14px;line-height:1.5;-webkit-font-smoothing:antialiased;overflow:hidden}
  button{font-family:inherit;cursor:pointer;border:none;background:none;color:inherit}
  input,textarea{font-family:inherit;color:inherit}
  ::-webkit-scrollbar{width:8px;height:8px}
  ::-webkit-scrollbar-track{background:transparent}
  ::-webkit-scrollbar-thumb{background:#22222d;border-radius:4px}
  ::-webkit-scrollbar-thumb:hover{background:#2e2e3c}

  .screen{position:fixed;inset:0;display:none}
  .screen.active{display:flex}

  #auth-screen{align-items:center;justify-content:center;padding:24px;
    background:radial-gradient(circle at 20% 20%,rgba(79,140,255,.08) 0%,transparent 50%),
               radial-gradient(circle at 80% 80%,rgba(139,92,246,.08) 0%,transparent 50%),var(--bg-base)}
  .auth-card{width:100%;max-width:400px;background:var(--bg-panel);border:1px solid var(--border-default);
    border-radius:var(--radius-xl);padding:40px 32px;box-shadow:var(--shadow-lg)}
  .auth-logo{display:flex;align-items:center;gap:12px;margin-bottom:24px;justify-content:center}
  .logo-mark{width:44px;height:44px;border-radius:12px;background:var(--gradient-primary);
    display:flex;align-items:center;justify-content:center;box-shadow:0 0 24px rgba(79,140,255,.35)}
  .logo-mark svg{width:24px;height:24px;color:#fff}
  .logo-text{font-size:20px;font-weight:700}
  .logo-text span{background:var(--gradient-primary);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
  .auth-card h1{font-size:22px;font-weight:600;margin:0 0 6px;text-align:center}
  .auth-card .sub{color:var(--text-secondary);font-size:13px;text-align:center;margin:0 0 28px}
  .auth-field{margin-bottom:14px}
  .auth-field label{display:block;font-size:12px;font-weight:500;color:var(--text-secondary);margin-bottom:6px}
  .auth-field input{width:100%;padding:11px 14px;background:var(--bg-input);
    border:1px solid var(--border-default);border-radius:var(--radius-md);font-size:14px;outline:none}
  .auth-field input:focus{border-color:var(--accent-blue);box-shadow:0 0 0 3px rgba(79,140,255,.12)}
  .auth-btn{width:100%;padding:12px;border-radius:var(--radius-md);background:var(--gradient-primary);
    color:#fff;font-weight:600;font-size:14px}
  .auth-btn:disabled{opacity:.5;cursor:not-allowed}
  .auth-toggle{text-align:center;font-size:13px;color:var(--text-secondary);margin-top:20px}
  .auth-toggle button{color:var(--accent-blue);font-weight:500}
  .auth-error,.auth-notice{padding:10px 12px;border-radius:var(--radius-sm);font-size:13px;margin-bottom:14px;display:none}
  .auth-error{background:rgba(239,68,68,.1);border:1px solid rgba(239,68,68,.3);color:#fca5a5}
  .auth-notice{background:rgba(16,185,129,.1);border:1px solid rgba(16,185,129,.3);color:#6ee7b7}
  .auth-error.show,.auth-notice.show{display:block}

  #app-screen{display:none}
  #app-screen.active{display:flex}
  .app{display:flex;height:100vh;width:100vw;overflow:hidden}
  .backdrop{position:fixed;inset:0;background:rgba(0,0,0,.6);backdrop-filter:blur(4px);
    opacity:0;pointer-events:none;transition:opacity .25s;z-index:40}
  .backdrop.show{opacity:1;pointer-events:auto}

  /* Sidebar */
  .sidebar{width:var(--sidebar-w);flex-shrink:0;background:var(--bg-elevated);
    border-right:1px solid var(--border-subtle);display:flex;flex-direction:column;z-index:50;
    transition:transform .3s var(--transition)}
  .sidebar-header{display:flex;align-items:center;gap:10px;padding:16px 18px;height:var(--topbar-h);
    border-bottom:1px solid var(--border-subtle)}
  .sidebar-logo{width:32px;height:32px;border-radius:9px;flex-shrink:0;background:var(--gradient-primary);
    display:flex;align-items:center;justify-content:center}
  .sidebar-logo svg{width:18px;height:18px;color:#fff}
  .sidebar-brand{font-weight:700;font-size:15px}
  .sidebar-brand span{background:var(--gradient-primary);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
  .sidebar-new{padding:14px 14px 8px}
  .new-chat-btn{width:100%;display:flex;align-items:center;gap:10px;padding:10px 14px;
    border-radius:var(--radius-md);background:var(--bg-panel);border:1px solid var(--border-default);
    font-weight:500;font-size:13.5px;color:var(--text-primary)}
  .new-chat-btn:hover{background:var(--bg-hover);border-color:var(--border-strong)}
  .new-chat-btn svg{width:16px;height:16px;color:var(--text-secondary)}
  .sidebar-nav{flex:1;overflow-y:auto;padding:8px 10px}
  .nav-section-label{font-size:10.5px;font-weight:600;text-transform:uppercase;letter-spacing:.08em;
    color:var(--text-muted);padding:12px 10px 6px}
  .nav-item{display:flex;align-items:center;gap:11px;width:100%;padding:9px 10px;
    border-radius:var(--radius-sm);color:var(--text-secondary);font-size:13.5px;font-weight:500;
    transition:background .15s,color .15s;margin-bottom:1px;text-align:left}
  .nav-item:hover{background:var(--bg-hover);color:var(--text-primary)}
  .nav-item.active{background:var(--bg-panel-2);color:var(--text-primary);position:relative}
  .nav-item.active::before{content:'';position:absolute;left:-10px;top:50%;transform:translateY(-50%);
    width:3px;height:18px;background:var(--gradient-primary);border-radius:0 3px 3px 0}
  .nav-item svg{width:16px;height:16px;flex-shrink:0;opacity:.9}
  .nav-item.active svg{color:var(--accent-blue);opacity:1}
  .conv-item{display:flex;align-items:center;gap:8px;width:100%;padding:7px 10px;
    border-radius:var(--radius-sm);color:var(--text-secondary);font-size:12.5px;
    text-align:left;overflow:hidden}
  .conv-item:hover{background:var(--bg-hover);color:var(--text-primary)}
  .conv-item .conv-title{flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .conv-item .conv-del{opacity:0;color:var(--text-muted);padding:2px}
  .conv-item:hover .conv-del{opacity:1}
  .conv-item .conv-del:hover{color:var(--accent-red)}
  .history-empty{font-size:12px;color:var(--text-muted);padding:8px 10px}
  .sidebar-footer{padding:12px 14px;border-top:1px solid var(--border-subtle)}
  .user-chip{display:flex;align-items:center;gap:10px;padding:8px;border-radius:var(--radius-md);width:100%}
  .user-chip:hover{background:var(--bg-hover)}
  .user-avatar{width:32px;height:32px;border-radius:50%;flex-shrink:0;background:var(--gradient-primary);
    display:flex;align-items:center;justify-content:center;font-weight:600;font-size:13px;color:#fff}
  .user-info{flex:1;min-width:0;text-align:left}
  .user-email{font-size:12.5px;font-weight:500;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .user-role{font-size:11px;color:var(--text-muted)}
  .signout-btn{width:32px;height:32px;border-radius:var(--radius-sm);display:flex;
    align-items:center;justify-content:center;color:var(--text-muted)}
  .signout-btn:hover{background:var(--bg-hover);color:var(--accent-red)}
  .signout-btn svg{width:15px;height:15px}

  .main-column{flex:1;display:flex;flex-direction:column;min-width:0;overflow:hidden}
  .topbar{display:flex;align-items:center;gap:12px;height:var(--topbar-h);padding:0 20px;
    flex-shrink:0;background:rgba(13,13,20,.75);backdrop-filter:blur(20px);
    border-bottom:1px solid var(--border-subtle);z-index:20}
  .icon-btn{width:34px;height:34px;border-radius:var(--radius-sm);display:flex;
    align-items:center;justify-content:center;color:var(--text-secondary)}
  .icon-btn:hover{background:var(--bg-hover);color:var(--text-primary)}
  .icon-btn svg{width:18px;height:18px}
  .topbar-title{font-size:14px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .topbar-title .sub{font-size:11.5px;font-weight:400;color:var(--text-muted);margin-left:8px}
  .topbar-spacer{flex:1}
  .status-pill{display:inline-flex;align-items:center;gap:7px;padding:5px 11px;
    border-radius:var(--radius-full);background:var(--bg-panel);border:1px solid var(--border-subtle);
    font-size:11.5px;font-weight:500;color:var(--text-secondary)}
  .status-dot{width:6px;height:6px;border-radius:50%;background:var(--text-muted)}
  .status-pill.checking .status-dot{background:var(--accent-amber);animation:pulse 1.6s infinite}
  .status-pill.online .status-dot{background:var(--accent-green);box-shadow:0 0 8px rgba(16,185,129,.6)}
  .status-pill.offline .status-dot{background:var(--accent-red)}
  @keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}

  .content{flex:1;display:flex;min-height:0;overflow:hidden}
  .chat-area{flex:1;display:flex;flex-direction:column;min-width:0;position:relative}
  .messages-scroll{flex:1;overflow-y:auto;scroll-behavior:smooth;padding:24px 0}
  .messages-inner{max-width:820px;margin:0 auto;padding:0 28px;display:flex;flex-direction:column;gap:20px}
  .msg{display:flex;gap:14px;animation:fadeUp .35s var(--transition)}
  @keyframes fadeUp{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}
  .msg-avatar{width:32px;height:32px;border-radius:9px;flex-shrink:0;display:flex;
    align-items:center;justify-content:center;font-weight:600;font-size:12px}
  .msg.user .msg-avatar{background:var(--bg-panel-2);border:1px solid var(--border-default);color:var(--text-secondary)}
  .msg.assistant .msg-avatar{background:var(--gradient-primary);color:#fff;box-shadow:0 0 16px rgba(79,140,255,.3)}
  .msg-avatar svg{width:16px;height:16px}
  .msg-body{flex:1;min-width:0;padding-top:4px}
  .msg-meta{display:flex;align-items:baseline;gap:10px;margin-bottom:6px}
  .msg-role{font-size:13px;font-weight:600}
  .msg-time{font-size:11px;color:var(--text-muted)}
  .msg-content{font-size:14.5px;line-height:1.65;word-wrap:break-word;overflow-wrap:break-word}
  .msg-content p{margin:0 0 12px}
  .msg-content strong{font-weight:600;color:#fff}
  .msg-content code{font-family:var(--font-mono);font-size:12.5px;background:rgba(255,255,255,.06);
    padding:2px 6px;border-radius:5px;border:1px solid var(--border-subtle);color:#c9d1d9}
  .msg-content pre{position:relative;background:#0a0a10;border:1px solid var(--border-default);
    border-radius:var(--radius-md);padding:14px 16px;margin:10px 0;overflow-x:auto;
    font-family:var(--font-mono);font-size:12.5px;line-height:1.6}
  .msg-content pre code{background:none;border:none;padding:0;color:#c9d1d9;font-size:inherit}
  .msg-content pre .copy-btn{position:absolute;top:8px;right:8px;padding:4px 9px;border-radius:6px;
    background:var(--bg-panel-2);border:1px solid var(--border-default);color:var(--text-secondary);
    font-size:11px;opacity:0;transition:opacity .15s}
  .msg-content pre:hover .copy-btn{opacity:1}
  .msg.user .msg-content{color:var(--text-secondary)}
  .typing{display:inline-flex;gap:5px;align-items:center;padding:4px 0}
  .typing span{width:7px;height:7px;border-radius:50%;background:var(--accent-blue);opacity:.4;
    animation:typing 1.4s infinite}
  .typing span:nth-child(2){animation-delay:.15s;background:var(--accent-violet)}
  .typing span:nth-child(3){animation-delay:.3s;background:var(--accent-cyan)}
  @keyframes typing{0%,60%,100%{transform:translateY(0);opacity:.4}30%{transform:translateY(-6px);opacity:1}}

  .welcome{display:none;flex:1;align-items:center;justify-content:center;padding:24px;overflow-y:auto}
  .welcome.show{display:flex}
  .welcome-inner{max-width:640px;width:100%;text-align:center}
  .welcome-icon{width:72px;height:72px;margin:0 auto 24px;border-radius:20px;background:var(--gradient-primary);
    display:flex;align-items:center;justify-content:center;
    box-shadow:0 0 60px rgba(79,140,255,.35),0 0 100px rgba(139,92,246,.2);
    animation:float 4s ease-in-out infinite}
  @keyframes float{0%,100%{transform:translateY(0)}50%{transform:translateY(-8px)}}
  .welcome-icon svg{width:36px;height:36px;color:#fff}
  .welcome h2{font-size:26px;font-weight:600;margin:0 0 8px}
  .welcome h2 .gradient{background:var(--gradient-primary);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
  .welcome p{color:var(--text-secondary);font-size:14.5px;margin:0 0 32px}
  .suggestions{display:grid;grid-template-columns:repeat(2,1fr);gap:10px;max-width:560px;margin:0 auto}
  .suggestion{display:flex;align-items:flex-start;gap:11px;text-align:left;padding:13px 15px;
    border-radius:var(--radius-md);background:var(--bg-panel);border:1px solid var(--border-subtle)}
  .suggestion:hover{border-color:var(--border-strong);background:var(--bg-panel-2);transform:translateY(-1px)}
  .suggestion-icon{width:28px;height:28px;border-radius:7px;flex-shrink:0;background:var(--gradient-soft);
    border:1px solid var(--border-subtle);display:flex;align-items:center;justify-content:center;color:var(--accent-blue)}
  .suggestion-icon svg{width:14px;height:14px}
  .suggestion-title{font-size:13px;font-weight:600;color:var(--text-primary);margin-bottom:2px}
  .suggestion-desc{font-size:11.5px;color:var(--text-muted);line-height:1.4}

  .composer-wrapper{padding:0 28px 20px;flex-shrink:0;
    background:linear-gradient(to top,var(--bg-base) 60%,transparent)}
  .composer-inner{max-width:820px;margin:0 auto}
  .composer{display:flex;align-items:flex-end;gap:8px;background:var(--bg-panel);
    border:1px solid var(--border-default);border-radius:var(--radius-lg);padding:8px 8px 8px 14px;
    box-shadow:var(--shadow-md)}
  .composer:focus-within{border-color:var(--border-strong);box-shadow:var(--shadow-md),0 0 0 3px rgba(79,140,255,.1)}
  .composer textarea{flex:1;background:none;border:none;outline:none;resize:none;
    font-size:14.5px;line-height:1.5;padding:8px 0;max-height:200px;min-height:24px}
  .composer textarea::placeholder{color:var(--text-muted)}
  .composer-actions{display:flex;gap:4px;align-items:center;padding-bottom:2px}
  .composer-btn{width:34px;height:34px;border-radius:var(--radius-sm);display:flex;
    align-items:center;justify-content:center;color:var(--text-secondary)}
  .composer-btn:hover{background:var(--bg-hover);color:var(--text-primary)}
  .composer-btn svg{width:17px;height:17px}
  .composer-btn.send{background:var(--gradient-primary);color:#fff;box-shadow:0 2px 12px rgba(79,140,255,.3)}
  .composer-btn.send:disabled{opacity:.4;cursor:not-allowed;box-shadow:none}
  .composer-footer{display:flex;justify-content:space-between;align-items:center;
    padding:8px 6px 0;font-size:11px;color:var(--text-muted)}
  .composer-footer kbd{font-family:var(--font-mono);font-size:10.5px;
    background:var(--bg-panel-2);border:1px solid var(--border-subtle);padding:1px 5px;border-radius:4px;color:var(--text-secondary)}

  /* Toast */
  .toast-container{position:fixed;bottom:24px;right:24px;z-index:100;
    display:flex;flex-direction:column;gap:8px;pointer-events:none}
  .toast{pointer-events:auto;padding:12px 16px;border-radius:var(--radius-md);
    background:var(--bg-panel-2);border:1px solid var(--border-default);font-size:13px;
    box-shadow:var(--shadow-lg);display:flex;align-items:center;gap:10px;
    min-width:220px;max-width:380px;animation:toastIn .25s var(--transition)}
  .toast.error{border-color:rgba(239,68,68,.4);color:#fca5a5}
  .toast.success{border-color:rgba(16,185,129,.4);color:#6ee7b7}
  .toast svg{width:16px;height:16px;flex-shrink:0}
  @keyframes toastIn{from{opacity:0;transform:translateX(20px)}to{opacity:1;transform:translateX(0)}}

  /* Memory modal */
  .modal-backdrop{position:fixed;inset:0;background:rgba(0,0,0,.65);backdrop-filter:blur(6px);
    z-index:200;display:none;align-items:center;justify-content:center;padding:24px}
  .modal-backdrop.show{display:flex}
  .modal{width:100%;max-width:820px;max-height:86vh;background:var(--bg-panel);
    border:1px solid var(--border-default);border-radius:var(--radius-xl);
    display:flex;flex-direction:column;overflow:hidden;box-shadow:var(--shadow-lg)}
  .modal-header{display:flex;align-items:center;gap:12px;padding:20px 24px;
    border-bottom:1px solid var(--border-subtle)}
  .modal-header h2{font-size:16px;font-weight:600;margin:0;flex:1}
  .modal-body{flex:1;overflow-y:auto;padding:20px 24px}
  .modal-toolbar{display:flex;gap:8px;margin-bottom:16px}
  .modal-toolbar input{flex:1;padding:9px 12px;background:var(--bg-input);
    border:1px solid var(--border-default);border-radius:var(--radius-md);font-size:13px;outline:none}
  .modal-toolbar input:focus{border-color:var(--accent-blue)}
  .memory-row{display:flex;gap:12px;padding:12px 14px;border:1px solid var(--border-subtle);
    border-radius:var(--radius-md);margin-bottom:8px;background:var(--bg-panel-2)}
  .memory-row:hover{border-color:var(--border-default)}
  .memory-content{flex:1;min-width:0}
  .memory-text{font-size:13.5px;color:var(--text-primary);margin-bottom:6px;line-height:1.5}
  .memory-meta{display:flex;gap:8px;flex-wrap:wrap;font-size:11px;color:var(--text-muted)}
  .memory-tag{padding:2px 7px;border-radius:var(--radius-full);background:var(--bg-panel);
    border:1px solid var(--border-subtle);font-weight:500}
  .memory-tag.fact{color:var(--accent-cyan)}
  .memory-tag.preference{color:var(--accent-violet)}
  .memory-tag.project{color:var(--accent-green)}
  .memory-tag.decision{color:var(--accent-amber)}
  .memory-tag.instruction{color:var(--accent-blue)}
  .memory-tag.commitment{color:#f472b6}
  .memory-actions{display:flex;flex-direction:column;gap:4px}
  .memory-actions button{width:28px;height:28px;border-radius:6px;display:flex;
    align-items:center;justify-content:center;color:var(--text-muted)}
  .memory-actions button:hover{background:var(--bg-hover);color:var(--text-primary)}
  .memory-actions button.del:hover{color:var(--accent-red)}
  .memory-actions button svg{width:14px;height:14px}
  .empty-state{text-align:center;padding:40px 20px;color:var(--text-muted);font-size:13px}
  .settings-row{display:flex;align-items:center;justify-content:space-between;
    padding:14px 0;border-bottom:1px solid var(--border-subtle)}
  .settings-row:last-child{border-bottom:none}
  .settings-row .label{font-size:13.5px;font-weight:500}
  .settings-row .hint{font-size:11.5px;color:var(--text-muted);margin-top:2px}
  .toggle{width:40px;height:22px;border-radius:11px;background:var(--bg-input);
    border:1px solid var(--border-default);position:relative;transition:background .2s}
  .toggle.on{background:var(--accent-blue);border-color:var(--accent-blue)}
  .toggle::after{content:'';position:absolute;top:2px;left:2px;width:16px;height:16px;
    border-radius:50%;background:#fff;transition:transform .2s}
  .toggle.on::after{transform:translateX(18px)}
  .add-memory{display:flex;gap:8px;margin-bottom:16px;padding:12px;background:var(--bg-panel-2);
    border:1px solid var(--border-subtle);border-radius:var(--radius-md)}
  .add-memory input{flex:1;padding:8px 11px;background:var(--bg-input);
    border:1px solid var(--border-default);border-radius:var(--radius-sm);font-size:13px;outline:none}
  .add-memory select{padding:8px 10px;background:var(--bg-input);border:1px solid var(--border-default);
    border-radius:var(--radius-sm);font-size:12.5px;outline:none;color:var(--text-primary)}
  .add-memory button{padding:8px 14px;border-radius:var(--radius-sm);background:var(--gradient-primary);
    color:#fff;font-size:12.5px;font-weight:600}

  @media(max-width:820px){
    .sidebar{position:fixed;top:0;left:0;bottom:0;transform:translateX(-100%)}
    .sidebar.mobile-open{transform:translateX(0);box-shadow:var(--shadow-lg)}
    .messages-inner{padding:0 16px}
    .composer-wrapper{padding:0 16px 16px}
    .suggestions{grid-template-columns:1fr}
    .welcome h2{font-size:22px}
    .topbar{padding:0 12px}
    .topbar-title .sub{display:none}
  }
</style>
</head>
<body>

<!-- Auth -->
<div id="auth-screen" class="screen active">
  <div class="auth-card">
    <div class="auth-logo">
      <div class="logo-mark">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2L3 7l9 5 9-5-9-5z"/><path d="M3 12l9 5 9-5"/><path d="M3 17l9 5 9-5"/></svg>
      </div>
      <div class="logo-text">WONKIE <span>AI</span></div>
    </div>
    <h1 id="auth-title">Welcome back</h1>
    <p class="sub" id="auth-sub">Sign in to your command centre</p>
    <div id="auth-error" class="auth-error"></div>
    <div id="auth-notice" class="auth-notice"></div>
    <form id="auth-form">
      <div class="auth-field"><label>Email</label><input id="email" type="email" placeholder="you@example.com" required autocomplete="email"/></div>
      <div class="auth-field"><label>Password</label><input id="password" type="password" placeholder="••••••••" required autocomplete="current-password"/></div>
      <button type="submit" class="auth-btn" id="auth-submit">Sign in</button>
    </form>
    <div class="auth-toggle"><span id="auth-toggle-text">Don't have an account?</span> <button type="button" id="auth-toggle-btn">Sign up</button></div>
  </div>
</div>

<!-- App -->
<div id="app-screen" class="app">
  <aside id="sidebar" class="sidebar">
    <div class="sidebar-header">
      <div class="sidebar-logo"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2L3 7l9 5 9-5-9-5z"/><path d="M3 12l9 5 9-5"/><path d="M3 17l9 5 9-5"/></svg></div>
      <div class="sidebar-brand">WONKIE <span>AI</span></div>
    </div>
    <div class="sidebar-new">
      <button class="new-chat-btn" onclick="newConversation()">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg>
        <span>New conversation</span>
      </button>
    </div>
    <nav class="sidebar-nav">
      <div class="nav-section-label">Workspace</div>
      <button class="nav-item active">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
        <span>Chat</span>
      </button>
      <button class="nav-item" onclick="openMemoryModal()">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2a7 7 0 0 0-7 7c0 2 1 3.5 2 4.5V19a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2v-5.5c1-1 2-2.5 2-4.5a7 7 0 0 0-7-7z"/><path d="M9 22v-4"/><path d="M15 22v-4"/></svg>
        <span>Memory</span>
      </button>

      <div class="nav-section-label">History</div>
      <div id="conversation-list"><div class="history-empty">No saved conversations yet.</div></div>

      <div class="nav-section-label">System</div>
      <button class="nav-item" onclick="openSettingsModal()">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
        <span>Settings</span>
      </button>
    </nav>
    <div class="sidebar-footer">
      <div class="user-chip">
        <div class="user-avatar" id="user-avatar">?</div>
        <div class="user-info"><div class="user-email" id="user-email">—</div><div class="user-role">Signed in</div></div>
        <button class="signout-btn" title="Sign out" onclick="handleSignOut()">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/><polyline points="16 17 21 12 16 7"/><line x1="21" y1="12" x2="9" y2="12"/></svg>
        </button>
      </div>
    </div>
  </aside>
  <div id="sidebar-backdrop" class="backdrop"></div>

  <div class="main-column">
    <header class="topbar">
      <button class="icon-btn" onclick="toggleSidebar()" title="Toggle sidebar">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="12" x2="21" y2="12"/><line x1="3" y1="18" x2="21" y2="18"/></svg>
      </button>
      <div class="topbar-title">WONKIE AI <span class="sub" id="topbar-sub">Command Centre</span></div>
      <div class="topbar-spacer"></div>
      <div class="status-pill checking" id="status-pill"><span class="status-dot"></span><span class="label" id="status-label">Checking…</span></div>
    </header>

    <div class="content">
      <main class="chat-area">
        <div class="messages-scroll" id="messages-scroll"><div class="messages-inner" id="messages"></div></div>

        <div class="welcome show" id="welcome">
          <div class="welcome-inner">
            <div class="welcome-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2L3 7l9 5 9-5-9-5z"/><path d="M3 12l9 5 9-5"/><path d="M3 17l9 5 9-5"/></svg></div>
            <h2><span id="greeting">Good evening</span>. I'm <span class="gradient">WONKIE</span>.</h2>
            <p>I remember our conversations and the details you share. What would you like to work on?</p>
            <div class="suggestions">
              <button class="suggestion" onclick="useSuggestion('What do you remember about me so far?')">
                <div class="suggestion-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2a7 7 0 0 0-7 7c0 2 1 3.5 2 4.5V19a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2v-5.5c1-1 2-2.5 2-4.5a7 7 0 0 0-7-7z"/></svg></div>
                <div class="suggestion-text"><div class="suggestion-title">Recall my context</div><div class="suggestion-desc">See what I've remembered</div></div>
              </button>
              <button class="suggestion" onclick="useSuggestion('Let\\'s continue the project we discussed earlier.')">
                <div class="suggestion-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg></div>
                <div class="suggestion-text"><div class="suggestion-title">Continue a project</div><div class="suggestion-desc">Pick up where we left off</div></div>
              </button>
              <button class="suggestion" onclick="useSuggestion('Research the latest developments in AI agents and summarize the key trends.')">
                <div class="suggestion-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg></div>
                <div class="suggestion-text"><div class="suggestion-title">Research a topic</div><div class="suggestion-desc">Get an intelligence summary</div></div>
              </button>
              <button class="suggestion" onclick="useSuggestion('Analyze a business idea and remember the key conclusions for future reference.')">
                <div class="suggestion-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg></div>
                <div class="suggestion-text"><div class="suggestion-title">Analyze a business idea</div><div class="suggestion-desc">Market, competitors, strategy</div></div>
              </button>
            </div>
          </div>
        </div>

        <div class="composer-wrapper">
          <div class="composer-inner">
            <form class="composer" id="composer" onsubmit="handleSend(event)">
              <textarea id="composer-input" placeholder="Message WONKIE…" rows="1" oninput="autoResize(this)" onkeydown="composerKeydown(event)"></textarea>
              <div class="composer-actions">
                <button type="button" class="composer-btn" title="Attach" onclick="showToast('File uploads require a backend endpoint','error')">
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48"/></svg>
                </button>
                <button type="submit" class="composer-btn send" id="send-btn" disabled>
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="19" x2="12" y2="5"/><polyline points="5 12 12 5 19 12"/></svg>
                </button>
              </div>
            </form>
            <div class="composer-footer">
              <span><kbd>Enter</kbd> to send · <kbd>Shift</kbd>+<kbd>Enter</kbd> for new line</span>
              <span id="composer-hint"></span>
            </div>
          </div>
        </div>
      </main>
    </div>
  </div>
</div>

<!-- Memory modal -->
<div class="modal-backdrop" id="memory-modal">
  <div class="modal">
    <div class="modal-header">
      <h2>Memory</h2>
      <button class="icon-btn" onclick="closeMemoryModal()"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg></button>
    </div>
    <div class="modal-body">
      <div class="modal-toolbar">
        <input id="memory-search" placeholder="Search memories…" onkeydown="if(event.key==='Enter')loadMemories()"/>
        <button class="auth-btn" style="width:auto;padding:9px 16px" onclick="loadMemories()">Search</button>
      </div>
      <div class="add-memory">
        <input id="new-memory-content" placeholder="Add a memory manually…"/>
        <select id="new-memory-type">
          <option value="fact">Fact</option><option value="preference">Preference</option>
          <option value="project">Project</option><option value="decision">Decision</option>
          <option value="instruction">Instruction</option><option value="commitment">Commitment</option>
        </select>
        <button onclick="addMemory()">Add</button>
      </div>
      <div id="memory-list"><div class="empty-state">Loading…</div></div>
    </div>
  </div>
</div>

<!-- Settings modal -->
<div class="modal-backdrop" id="settings-modal">
  <div class="modal" style="max-width:520px">
    <div class="modal-header">
      <h2>Memory Settings</h2>
      <button class="icon-btn" onclick="closeSettingsModal()"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg></button>
    </div>
    <div class="modal-body">
      <div class="settings-row">
        <div><div class="label">Auto-extract memories</div><div class="hint">Extract facts and preferences after each turn.</div></div>
        <button class="toggle" id="toggle-extract" onclick="toggleSetting('auto_extract')"></button>
      </div>
      <div class="settings-row">
        <div><div class="label">Auto-summarize long conversations</div><div class="hint">Compress threads past 20 messages.</div></div>
        <button class="toggle" id="toggle-summarize" onclick="toggleSetting('auto_summarize')"></button>
      </div>
    </div>
  </div>
</div>

<div class="toast-container" id="toast-container"></div>

<script>
(function(){
  "use strict";
  if (typeof supabase === "undefined") {
    document.body.innerHTML = '<div style="padding:40px;text-align:center;color:#fca5a5;font-family:system-ui;">Failed to load Supabase library. Reload the page.</div>';
    return;
  }
  const SUPABASE_URL = "{{SUPABASE_URL}}";
  const SUPABASE_ANON_KEY = "{{SUPABASE_ANON_KEY}}";
  const sb = supabase.createClient(SUPABASE_URL, SUPABASE_ANON_KEY);

  const state = {
    token: null, user: null, conversationId: null, processing: false,
    authMode: "signin", memorySettings: { auto_extract: true, auto_summarize: true }
  };

  const $ = id => document.getElementById(id);
  const authScreen = $("auth-screen"), appScreen = $("app-screen");
  const authForm = $("auth-form"), authError = $("auth-error"), authNotice = $("auth-notice");
  const authSubmit = $("auth-submit"), authTitle = $("auth-title"), authSub = $("auth-sub");
  const authToggleText = $("auth-toggle-text"), authToggleBtn = $("auth-toggle-btn");
  const messages = $("messages"), messagesScroll = $("messages-scroll"), welcome = $("welcome");
  const composerInput = $("composer-input"), sendBtn = $("send-btn"), composer = $("composer");
  const statusPill = $("status-pill"), statusLabel = $("status-label");
  const sidebar = $("sidebar"), sidebarBackdrop = $("sidebar-backdrop");
  const convList = $("conversation-list"), toastContainer = $("toast-container");
  const memoryModal = $("memory-modal"), settingsModal = $("settings-modal");
  const memoryList = $("memory-list");

  const hour = new Date().getHours();
  $("greeting").textContent = hour < 5 ? "Working late" : hour < 12 ? "Good morning" : hour < 18 ? "Good afternoon" : "Good evening";

  function showToast(msg, type) {
    const t = document.createElement("div");
    t.className = "toast " + (type === "success" ? "success" : type === "error" ? "error" : "");
    const icon = type === "success"
      ? '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>'
      : '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>';
    t.innerHTML = icon + "<span></span>";
    t.querySelector("span").textContent = msg;
    toastContainer.appendChild(t);
    setTimeout(() => { t.style.opacity = "0"; t.style.transition = "opacity .25s"; setTimeout(() => t.remove(), 250); }, 4200);
  }
  window.showToast = showToast;

  function setAuthMode(mode) {
    state.authMode = mode;
    if (mode === "signin") {
      authTitle.textContent = "Welcome back"; authSub.textContent = "Sign in to your command centre";
      authSubmit.textContent = "Sign in"; authToggleText.textContent = "Don't have an account?";
      authToggleBtn.textContent = "Sign up";
    } else {
      authTitle.textContent = "Create your account"; authSub.textContent = "Set up your WONKIE AI command centre";
      authSubmit.textContent = "Create account"; authToggleText.textContent = "Already have an account?";
      authToggleBtn.textContent = "Sign in";
    }
    authError.classList.remove("show"); authNotice.classList.remove("show");
  }
  authToggleBtn.addEventListener("click", () => setAuthMode(state.authMode === "signin" ? "signup" : "signin"));

  authForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    authError.classList.remove("show"); authNotice.classList.remove("show");
    const email = $("email").value.trim(), password = $("password").value;
    if (!email || !password) return;
    authSubmit.disabled = true;
    authSubmit.textContent = state.authMode === "signin" ? "Signing in…" : "Creating account…";
    try {
      if (state.authMode === "signin") {
        const { data, error } = await sb.auth.signInWithPassword({ email, password });
        if (error) throw error;
        if (data.session) enterApp(data.session);
      } else {
        const { data, error } = await sb.auth.signUp({ email, password });
        if (error) throw error;
        if (data.session) enterApp(data.session);
        else { authNotice.textContent = "Account created. Check your email to confirm, then sign in."; authNotice.classList.add("show"); setAuthMode("signin"); }
      }
    } catch (err) {
      authError.textContent = err && err.message ? err.message : "Something went wrong.";
      authError.classList.add("show");
    } finally {
      authSubmit.disabled = false;
      authSubmit.textContent = state.authMode === "signin" ? "Sign in" : "Create account";
    }
  });

  function enterApp(session) {
    state.token = session.access_token; state.user = session.user;
    const email = session.user && session.user.email ? session.user.email : "user";
    $("user-email").textContent = email;
    $("user-avatar").textContent = email.charAt(0).toUpperCase();
    authScreen.classList.remove("active"); appScreen.classList.add("active");
    checkHealth(); loadConversations(); loadMemorySettings(); composerInput.focus();
  }

  async function handleSignOut() {
    try { await sb.auth.signOut(); } catch(e) {}
    state.token = null; state.user = null; state.conversationId = null;
    appScreen.classList.remove("active"); authScreen.classList.add("active");
    setAuthMode("signin"); messages.innerHTML = ""; welcome.classList.add("show");
    composerInput.value = ""; autoResize(composerInput); sendBtn.disabled = true;
    authForm.reset(); convList.innerHTML = '<div class="history-empty">No saved conversations yet.</div>';
  }
  window.handleSignOut = handleSignOut;

  (async function restore() {
    try {
      const { data } = await sb.auth.getSession();
      if (data && data.session) enterApp(data.session);
    } catch(e) {}
  })();

  sb.auth.onAuthStateChange((event, session) => {
    if (event === "SIGNED_OUT") {
      state.token = null; state.user = null;
      appScreen.classList.remove("active"); authScreen.classList.add("active");
    } else if (session && !state.token) enterApp(session);
    else if (session) state.token = session.access_token;
  });

  async function checkHealth() {
    statusPill.className = "status-pill checking"; statusLabel.textContent = "Checking…";
    try {
      const r = await fetch("/healthz", { cache: "no-store" });
      const d = await r.json();
      if (r.ok) {
        statusPill.className = "status-pill online";
        statusLabel.textContent = d.embeddings ? "Operational · semantic memory on" : "Operational · keyword memory";
      } else { statusPill.className = "status-pill offline"; statusLabel.textContent = "Degraded"; }
    } catch(e) { statusPill.className = "status-pill offline"; statusLabel.textContent = "Offline"; }
  }
  setInterval(() => { if (state.token) checkHealth(); }, 60000);

  function isMobile(){ return window.innerWidth <= 820; }
  window.toggleSidebar = function() {
    if (isMobile()) {
      sidebar.classList.toggle("mobile-open");
      sidebarBackdrop.classList.toggle("show", sidebar.classList.contains("mobile-open"));
    } else {
      sidebar.style.display = sidebar.style.display === "none" ? "flex" : "none";
    }
  };
  sidebarBackdrop.addEventListener("click", () => {
    sidebar.classList.remove("mobile-open"); sidebarBackdrop.classList.remove("show");
  });

  function autoResize(el) {
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 200) + "px";
    sendBtn.disabled = el.value.trim() === "" || state.processing;
  }
  window.autoResize = autoResize;
  window.composerKeydown = function(e) {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); if (!sendBtn.disabled) composer.requestSubmit(); }
  };
  window.useSuggestion = function(text) { composerInput.value = text; autoResize(composerInput); composerInput.focus(); composerInput.setSelectionRange(text.length, text.length); };

  window.newConversation = function() {
    if (state.processing) { showToast("Wait for the current response.", "error"); return; }
    messages.innerHTML = ""; state.conversationId = null; welcome.classList.add("show");
    composerInput.value = ""; autoResize(composerInput); composerInput.focus();
    document.querySelectorAll(".conv-item").forEach(el => el.style.background = "");
    if (isMobile()) { sidebar.classList.remove("mobile-open"); sidebarBackdrop.classList.remove("show"); }
  };

  // ---------- Send ----------
  window.handleSend = async function(e) {
    e.preventDefault();
    if (state.processing) return;
    const text = composerInput.value.trim();
    if (!text) return;
    welcome.classList.remove("show");
    appendMessage("user", text);
    composerInput.value = ""; autoResize(composerInput);
    state.processing = true; sendBtn.disabled = true;
    const typingEl = appendTyping();
    try {
      const res = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json", "Authorization": "Bearer " + state.token },
        body: JSON.stringify({ message: text, conversation_id: state.conversationId }),
      });
      if (res.status === 401) throw new Error("Session expired. Please sign in again.");
      const data = await res.json();
      typingEl.remove();
      if (!res.ok) {
        const detail = data && data.detail ? data.detail : "Request failed.";
        appendMessage("assistant", "**Error:** " + detail);
        showToast("Request failed", "error");
      } else {
        appendMessage("assistant", data.reply || "(empty response)");
        if (data.conversation_id) state.conversationId = data.conversation_id;
        loadConversations();
      }
    } catch (err) {
      typingEl.remove();
      const msg = err && err.message ? err.message : "Network error.";
      appendMessage("assistant", "**Error:** " + msg);
      showToast(msg, "error");
      if (msg.toLowerCase().includes("session expired")) setTimeout(handleSignOut, 1500);
    } finally {
      state.processing = false; sendBtn.disabled = composerInput.value.trim() === "";
      composerInput.focus();
    }
  };

  // ---------- Conversations ----------
  async function loadConversations() {
    if (!state.token) return;
    try {
      const r = await fetch("/conversations", { headers: { "Authorization": "Bearer " + state.token } });
      if (!r.ok) return;
      const d = await r.json();
      const list = d.conversations || [];
      convList.innerHTML = "";
      if (!list.length) { convList.innerHTML = '<div class="history-empty">No saved conversations yet.</div>'; return; }
      list.forEach(c => {
        const row = document.createElement("div");
        row.className = "conv-item";
        row.dataset.id = c.id;
        row.innerHTML = '<span class="conv-title"></span><button class="conv-del" title="Delete">✕</button>';
        row.querySelector(".conv-title").textContent = c.title || "Untitled conversation";
        row.addEventListener("click", (ev) => { if (ev.target.closest(".conv-del")) return; openConversation(c.id); });
        row.querySelector(".conv-del").addEventListener("click", async (ev) => {
          ev.stopPropagation();
          await fetch("/conversations/" + c.id, { method: "DELETE", headers: { "Authorization": "Bearer " + state.token } });
          if (state.conversationId === c.id) newConversation();
          loadConversations();
        });
        convList.appendChild(row);
      });
      if (state.conversationId) {
        document.querySelectorAll(".conv-item").forEach(el => {
          if (el.dataset.id === state.conversationId) el.style.background = "var(--bg-panel-2)";
        });
      }
    } catch(e) { console.warn("conv list failed", e); }
  }

  async function openConversation(id) {
    if (state.processing) { showToast("Wait for the current response.", "error"); return; }
    try {
      const r = await fetch("/conversations/" + id + "/messages", { headers: { "Authorization": "Bearer " + state.token } });
      if (!r.ok) { showToast("Could not load conversation", "error"); return; }
      const d = await r.json();
      messages.innerHTML = ""; welcome.classList.remove("show");
      (d.messages || []).forEach(m => appendMessage(m.role, m.content, true));
      state.conversationId = id;
      loadConversations();
      messagesScroll.scrollTop = messagesScroll.scrollHeight;
      if (isMobile()) { sidebar.classList.remove("mobile-open"); sidebarBackdrop.classList.remove("show"); }
    } catch(e) { showToast("Could not load conversation", "error"); }
  }

  // ---------- Memory modal ----------
  window.openMemoryModal = function() { memoryModal.classList.add("show"); loadMemories(); };
  window.closeMemoryModal = function() { memoryModal.classList.remove("show"); };
  memoryModal.addEventListener("click", (e) => { if (e.target === memoryModal) closeMemoryModal(); });

  async function loadMemories() {
    if (!state.token) return;
    const q = $("memory-search").value.trim();
    memoryList.innerHTML = '<div class="empty-state">Loading…</div>';
    try {
      const r = await fetch("/memories?limit=80" + (q ? "&q=" + encodeURIComponent(q) : ""), {
        headers: { "Authorization": "Bearer " + state.token }
      });
      const d = await r.json();
      const items = d.memories || [];
      memoryList.innerHTML = "";
      if (!items.length) { memoryList.innerHTML = '<div class="empty-state">No memories yet. They appear automatically after conversations.</div>'; return; }
      items.forEach(m => memoryList.appendChild(renderMemoryRow(m)));
    } catch(e) { memoryList.innerHTML = '<div class="empty-state">Failed to load memories.</div>'; }
  }
  window.loadMemories = loadMemories;

  function renderMemoryRow(m) {
    const row = document.createElement("div");
    row.className = "memory-row";
    const type = (m.memory_type || "fact").toLowerCase();
    row.innerHTML = `
      <div class="memory-content">
        <div class="memory-text"></div>
        <div class="memory-meta">
          <span class="memory-tag ${type}">${type}</span>
          <span>importance ${m.importance || 5}/10</span>
          <span>confidence ${(m.confidence != null ? Math.round(m.confidence * 100) : 100)}%</span>
          ${m.is_inferred ? '<span>inferred</span>' : ''}
        </div>
      </div>
      <div class="memory-actions">
        <button class="edit" title="Edit">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4z"/></svg>
        </button>
        <button class="del" title="Delete">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/></svg>
        </button>
      </div>
    `;
    row.querySelector(".memory-text").textContent = m.content;
    row.querySelector(".del").addEventListener("click", async () => {
      if (!confirm("Delete this memory?")) return;
      await fetch("/memories/" + m.id, { method: "DELETE", headers: { "Authorization": "Bearer " + state.token } });
      loadMemories();
    });
    row.querySelector(".edit").addEventListener("click", async () => {
      const updated = prompt("Edit memory:", m.content);
      if (updated == null || updated.trim() === "" || updated === m.content) return;
      await fetch("/memories/" + m.id, {
        method: "PATCH",
        headers: { "Content-Type": "application/json", "Authorization": "Bearer " + state.token },
        body: JSON.stringify({ content: updated.trim() })
      });
      loadMemories();
    });
    return row;
  }

  window.addMemory = async function() {
    const content = $("new-memory-content").value.trim();
    if (!content) return;
    const type = $("new-memory-type").value;
    try {
      await fetch("/memories", {
        method: "POST",
        headers: { "Content-Type": "application/json", "Authorization": "Bearer " + state.token },
        body: JSON.stringify({ content, memory_type: type, importance: 7, confidence: 1.0 })
      });
      $("new-memory-content").value = "";
      loadMemories();
      showToast("Memory saved", "success");
    } catch(e) { showToast("Could not save memory", "error"); }
  };

  // ---------- Settings ----------
  async function loadMemorySettings() {
    if (!state.token) return;
    try {
      const r = await fetch("/memory-settings", { headers: { "Authorization": "Bearer " + state.token } });
      if (!r.ok) return;
      const d = await r.json();
      state.memorySettings = { auto_extract: !!d.auto_extract, auto_summarize: !!d.auto_summarize };
      $("toggle-extract").classList.toggle("on", state.memorySettings.auto_extract);
      $("toggle-summarize").classList.toggle("on", state.memorySettings.auto_summarize);
    } catch(e) {}
  }
  window.openSettingsModal = function() { settingsModal.classList.add("show"); loadMemorySettings(); };
  window.closeSettingsModal = function() { settingsModal.classList.remove("show"); };
  settingsModal.addEventListener("click", (e) => { if (e.target === settingsModal) closeSettingsModal(); });

  window.toggleSetting = async function(key) {
    const next = !state.memorySettings[key];
    state.memorySettings[key] = next;
    const el = key === "auto_extract" ? $("toggle-extract") : $("toggle-summarize");
    el.classList.toggle("on", next);
    try {
      await fetch("/memory-settings", {
        method: "PATCH",
        headers: { "Content-Type": "application/json", "Authorization": "Bearer " + state.token },
        body: JSON.stringify(state.memorySettings)
      });
    } catch(e) { showToast("Could not save setting", "error"); }
  };

  // ---------- Messages ----------
  function appendMessage(role, text, silent) {
    const wrap = document.createElement("div");
    wrap.className = "msg " + role;
    const avatar = document.createElement("div"); avatar.className = "msg-avatar";
    if (role === "user") {
      avatar.textContent = (state.user && state.user.email ? state.user.email.charAt(0) : "U").toUpperCase();
    } else {
      avatar.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2L3 7l9 5 9-5-9-5z"/><path d="M3 12l9 5 9-5"/><path d="M3 17l9 5 9-5"/></svg>';
    }
    const body = document.createElement("div"); body.className = "msg-body";
    const meta = document.createElement("div"); meta.className = "msg-meta";
    const roleEl = document.createElement("div"); roleEl.className = "msg-role";
    roleEl.textContent = role === "user" ? "You" : "WONKIE";
    const timeEl = document.createElement("div"); timeEl.className = "msg-time";
    timeEl.textContent = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    meta.appendChild(roleEl); meta.appendChild(timeEl);
    const content = document.createElement("div"); content.className = "msg-content";
    content.innerHTML = role === "user" ? escapeHtml(text).replace(/\n/g, "<br>") : renderMarkdown(text);
    body.appendChild(meta); body.appendChild(content);
    wrap.appendChild(avatar); wrap.appendChild(body);
    messages.appendChild(wrap);
    if (!silent) messagesScroll.scrollTop = messagesScroll.scrollHeight;
    return wrap;
  }

  function appendTyping() {
    const wrap = document.createElement("div"); wrap.className = "msg assistant";
    const avatar = document.createElement("div"); avatar.className = "msg-avatar";
    avatar.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2L3 7l9 5 9-5-9-5z"/><path d="M3 12l9 5 9-5"/><path d="M3 17l9 5 9-5"/></svg>';
    const body = document.createElement("div"); body.className = "msg-body";
    body.innerHTML = '<div class="msg-meta"><div class="msg-role">WONKIE</div><div class="msg-time">working…</div></div><div class="msg-content"><div class="typing"><span></span><span></span><span></span></div></div>';
    wrap.appendChild(avatar); wrap.appendChild(body);
    messages.appendChild(wrap); messagesScroll.scrollTop = messagesScroll.scrollHeight;
    return wrap;
  }

  function escapeHtml(s) { return s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;"); }

  function renderMarkdown(text) {
    let html = escapeHtml(text);
    html = html.replace(/```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
      const label = lang ? '<span style="position:absolute;top:8px;left:14px;font-size:10.5px;color:#60606f;text-transform:uppercase;letter-spacing:.06em;">' + lang + '</span>' : "";
      return "<pre>" + label + "<code>" + code.replace(/\n$/, "") + '</code><button class="copy-btn" onclick="copyCode(this)">Copy</button></pre>';
    });
    html = html.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    html = html.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
    html = html.replace(/\[([^\]]+)\]\(([^)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    html = html.split(/\n{2,}/).map(block => {
      if (block.indexOf("<pre>") !== -1) return block;
      return "<p>" + block.replace(/\n/g, "<br>") + "</p>";
    }).join("");
    return html;
  }
  window.copyCode = function(btn) {
    const code = btn.parentElement.querySelector("code");
    if (!code) return;
    navigator.clipboard.writeText(code.textContent).then(() => {
      const o = btn.textContent; btn.textContent = "Copied";
      setTimeout(() => btn.textContent = o, 1400);
    });
  };

  autoResize(composerInput);
})();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index():
    html = (
        INDEX_HTML.replace("{{SUPABASE_URL}}", settings.SUPABASE_URL)
        .replace("{{SUPABASE_ANON_KEY}}", settings.SUPABASE_ANON_KEY)
    )
    return HTMLResponse(html)
