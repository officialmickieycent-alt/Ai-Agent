"""
WONKIE AI — MVP backend.
FastAPI + Groq (OpenAI-compatible) + Supabase (auth, DB, pgvector) + embedded console.
"""
import asyncio
import json
import logging
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import asyncpg
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from openai import OpenAI
from pgvector.asyncpg import register_vector
from pydantic import BaseModel
from pydantic_settings import BaseSettings
from supabase import create_client, Client

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("wonkie")


class Settings(BaseSettings):
    OPENAI_API_KEY: str = ""          # paste your GROQ key here
    SUPABASE_URL: str = ""
    SUPABASE_ANON_KEY: str = ""
    SUPABASE_SERVICE_ROLE_KEY: str = ""
    DATABASE_URL: str = ""
    APP_URL: str = "http://localhost:8000"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()

# Groq uses the OpenAI SDK with a different base_url.
openai_client = OpenAI(
    api_key=settings.OPENAI_API_KEY,
    base_url="https://api.groq.com/openai/v1",
)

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
        "Understand the user's request. If specialized work is needed, call the delegate tool "
        "with agent_name in {research, coding, personal, business} and a clear task. "
        "You may call delegate multiple times in parallel. Validate sub-agent outputs before "
        "responding. Never fabricate results. If an action is consequential, ask for approval."
    ),
    "research": (
        "You are WONKIE RESEARCH AGENT. You do NOT have live web access in this free configuration. "
        "Use your training knowledge to summarize, compare, and reason about the topic. "
        "Always state clearly when information may be outdated and recommend the user verify current facts."
    ),
    "coding": (
        "You are WONKIE CODING AGENT. Write and review code in Python, JavaScript, TypeScript, HTML, and CSS. "
        "Explain trade-offs and include tests where appropriate. You cannot execute code in this free configuration."
    ),
    "personal": (
        "You are WONKIE PERSONAL ASSISTANT. Help with tasks, reminders, schedules, drafts, and summaries. "
        "External Gmail/Calendar actions require explicit user approval and are not enabled in this MVP."
    ),
    "business": (
        "You are WONKIE BUSINESS AGENT. Analyze markets, competitors, and financials. "
        "Clearly separate actual data from estimates and forecasts. State assumptions explicitly."
    ),
}


# ---------------------------------------------------------------------
# Memory (embeddings are not available on Groq — failures are logged, not fatal)
# ---------------------------------------------------------------------
def _embed(text: str) -> List[float]:
    # Groq does not offer an embeddings endpoint.
    # This will raise; callers catch and continue.
    raise RuntimeError("embeddings not available on Groq")


async def store_memory(user_id: str, content: str, source_type: str = "conversation", source_id: str = ""):
    if not db_pool or not content.strip():
        return
    try:
        emb = _embed(content)
        async with db_pool.acquire() as conn:
            await conn.execute(
                "insert into public.memory_chunks (user_id, source_type, source_id, content, embedding) "
                "values ($1,$2,$3,$4,$5)",
                user_id, source_type, source_id, content, emb,
            )
    except Exception as exc:
        logger.warning("store_memory skipped: %s", exc)


async def retrieve_memory(user_id: str, query: str, limit: int = 5) -> List[str]:
    if not db_pool:
        return []
    try:
        emb = _embed(query)
        async with db_pool.acquire() as conn:
            rows = await conn.fetch(
                "select content from public.match_memory($1::vector, 0.70, $2, $3::uuid)",
                emb, limit, user_id,
            )
        return [r["content"] for r in rows]
    except Exception as exc:
        logger.warning("retrieve_memory skipped: %s", exc)
        return []


# ---------------------------------------------------------------------
# Agent execution
# ---------------------------------------------------------------------
async def run_specialist(agent_name: str, task: str, user_id: str) -> str:
    instructions = AGENT_INSTRUCTIONS[agent_name]
    # No built-in tools in the free Groq configuration.
    try:
        response = openai_client.responses.create(
            model=AGENT_MODELS[agent_name],
            instructions=instructions,
            input=[{"role": "user", "content": task}],
        )
        output = response.output_text
        await store_memory(user_id, f"{agent_name} result: {output}", source_type="agent_run")
        return output
    except Exception as exc:
        logger.exception("Specialist %s failed", agent_name)
        return f"[{agent_name} error] {exc}"


async def delegate_tool(agent_name: str, task: str, user_id: str) -> str:
    if agent_name not in AGENT_INSTRUCTIONS or agent_name == "main":
        return f"Unknown agent: {agent_name}"
    return await run_specialist(agent_name, task, user_id)


async def run_main_agent(user_id: str, user_message: str, history: List[Dict[str, str]]) -> str:
    memory = await retrieve_memory(user_id, user_message)
    memory_block = "\n".join(f"- {m}" for m in memory) if memory else "(none)"
    instructions = (
        AGENT_INSTRUCTIONS["main"]
        + f"\n\nRelevant long-term memory for this user:\n{memory_block}"
    )

    delegate_schema = {
        "type": "function",
        "name": "delegate",
        "description": "Delegate a task to a specialized agent.",
        "parameters": {
            "type": "object",
            "properties": {
                "agent_name": {
                    "type": "string",
                    "enum": ["research", "coding", "personal", "business"],
                },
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
        response = openai_client.responses.create(
            model=AGENT_MODELS["main"],
            instructions=instructions,
            input=input_items,
            tools=[delegate_schema],
        )

        function_calls = [
            item for item in response.output if getattr(item, "type", "") == "function_call"
        ]
        if not function_calls:
            return response.output_text

        async def _exec(tc):
            args = json.loads(tc.arguments)
            result = await delegate_tool(
                args.get("agent_name", ""), args.get("task", ""), user_id
            )
            return {
                "type": "function_call_output",
                "call_id": tc.call_id,
                "output": result,
            }

        outputs = await asyncio.gather(*[_exec(tc) for tc in function_calls])
        input_items.extend(outputs)

    return "The main agent exceeded its tool-call budget. Please refine the request."


# ---------------------------------------------------------------------
# API
# ---------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


@app.post("/chat")
async def chat(req: ChatRequest, user=Depends(get_current_user)):
    user_id = str(user.id)

    history: List[Dict[str, str]] = []
    if req.conversation_id:
        try:
            msgs = (
                supabase_service.table("messages")
                .select("role,content")
                .eq("conversation_id", req.conversation_id)
                .order("created_at")
                .limit(20)
                .execute()
            )
            history = msgs.data or []
        except Exception as exc:
            logger.warning("history load failed: %s", exc)

    await store_memory(user_id, f"User: {req.message}", source_type="conversation")

    try:
        answer = await run_main_agent(user_id, req.message, history)
    except Exception as exc:
        logger.exception("Main agent failed")
        raise HTTPException(status_code=500, detail=f"Agent error: {exc}")

    await store_memory(user_id, f"Assistant: {answer}", source_type="conversation")

    try:
        conv_id = req.conversation_id
        if not conv_id:
            conv = (
                supabase_service.table("conversations")
                .insert({"user_id": user_id, "title": req.message[:60]})
                .execute()
            )
            conv_id = conv.data[0]["id"]
        supabase_service.table("messages").insert([
            {"conversation_id": conv_id, "role": "user", "content": req.message},
            {
                "conversation_id": conv_id,
                "role": "assistant",
                "agent_name": "main",
                "content": answer,
            },
        ]).execute()
    except Exception as exc:
        logger.warning("persist conversation failed: %s", exc)

    return {"reply": answer, "conversation_id": req.conversation_id}


# ---------------------------------------------------------------------
# Embedded frontend
# ---------------------------------------------------------------------
INDEX_HTML = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>WONKIE AI</title>
<script src="https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2.47.0/dist/umd/supabase.js"></script>
<script>
  // Fallback CDN if jsDelivr fails for any reason.
  if (typeof supabase === "undefined") {
    document.write('<script src="https://unpkg.com/@supabase/supabase-js@2.47.0/dist/umd/supabase.js"><\/script>');
  }
</script>
<style>
  :root{color-scheme:dark}
  body{margin:0;font-family:system-ui,Segoe UI,Roboto,sans-serif;background:#0b0f17;color:#e6edf3}
  .wrap{max-width:880px;margin:0 auto;padding:24px}
  h1{font-size:20px;letter-spacing:.5px}
  .row{display:flex;gap:8px}
  input,button{font:inherit;padding:10px 12px;border-radius:8px;border:1px solid #223}
  input{flex:1;background:#111827;color:#e6edf3}
  button{background:#2563eb;color:white;border:none;cursor:pointer}
  button.secondary{background:#1f2937}
  #log{white-space:pre-wrap;background:#0f172a;border:1px solid #1f2937;border-radius:12px;padding:16px;margin-top:16px;min-height:220px}
  .muted{color:#94a3b8;font-size:13px;margin-top:8px}
</style>
</head>
<body>
<div class="wrap">
  <h1>WONKIE AI — MVP Console</h1>
  <div class="row">
    <input id="email" placeholder="email" />
    <input id="password" type="password" placeholder="password" />
    <button class="secondary" onclick="signIn()">Sign in</button>
    <button class="secondary" onclick="signUp()">Sign up</button>
  </div>
  <div id="log">Not signed in.</div>
  <div class="row" style="margin-top:12px">
    <input id="msg" placeholder="Ask WONKIE anything..." onkeydown="if(event.key==='Enter')send()"/>
    <button onclick="send()">Send</button>
  </div>
  <div class="muted">Research, coding, personal, and business tasks are delegated by the Main Agent.</div>
</div>
<script>
if (typeof supabase === "undefined") {
  document.getElementById('log').textContent =
    "Supabase library failed to load. Check the browser console (F12) and your network connection.";
  throw new Error("supabase-js not loaded");
}

const SUPABASE_URL = "{{SUPABASE_URL}}";
const SUPABASE_ANON_KEY = "{{SUPABASE_ANON_KEY}}";
const sb = supabase.createClient(SUPABASE_URL, SUPABASE_ANON_KEY);
let token = null;

function log(text){ document.getElementById('log').textContent = text; }

async function signIn(){
  try {
    const email = document.getElementById('email').value;
    const password = document.getElementById('password').value;
    log("Signing in...");
    const { data, error } = await sb.auth.signInWithPassword({ email, password });
    if(error){ log("Sign-in error: " + error.message); return; }
    token = data.session.access_token;
    log("Signed in as " + email + ". Ready.");
  } catch(e) {
    log("Sign-in failed: " + (e && e.message ? e.message : e));
  }
}

async function signUp(){
  try {
    const email = document.getElementById('email').value;
    const password = document.getElementById('password').value;
    log("Creating account...");
    const { error } = await sb.auth.signUp({ email, password });
    log(error ? "Sign-up error: " + error.message : "Sign-up sent. Check email if confirmation is enabled.");
  } catch(e) {
    log("Sign-up failed: " + (e && e.message ? e.message : e));
  }
}

async function send(){
  if(!token){ log("Please sign in first."); return; }
  const message = document.getElementById('msg').value.trim();
  if(!message) return;
  document.getElementById('msg').value = "";
  log("WONKIE is thinking...");
  try{
    const res = await fetch("/chat", {
      method: "POST",
      headers: {"Content-Type":"application/json","Authorization":"Bearer " + token},
      body: JSON.stringify({message})
    });
    const data = await res.json();
    log(data.reply || JSON.stringify(data));
  }catch(e){ log("Request failed: " + (e && e.message ? e.message : e)); }
}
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
