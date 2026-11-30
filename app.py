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
# Embedded frontend — WONKIE AI Command Centre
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
    color-scheme: dark;
    --bg-base:#08080c;
    --bg-elevated:#0d0d14;
    --bg-panel:#111119;
    --bg-panel-2:#15151f;
    --bg-input:#17171f;
    --bg-hover:#1a1a24;
    --border-subtle:#1c1c26;
    --border-default:#262633;
    --border-strong:#333342;
    --text-primary:#ececf4;
    --text-secondary:#9b9bab;
    --text-muted:#60606f;
    --accent-blue:#4f8cff;
    --accent-violet:#8b5cf6;
    --accent-cyan:#22d3ee;
    --accent-green:#10b981;
    --accent-amber:#f59e0b;
    --accent-red:#ef4444;
    --gradient-primary:linear-gradient(135deg,#4f8cff 0%,#8b5cf6 100%);
    --gradient-soft:linear-gradient(135deg,rgba(79,140,255,.12) 0%,rgba(139,92,246,.12) 100%);
    --shadow-sm:0 1px 2px rgba(0,0,0,.4);
    --shadow-md:0 8px 24px rgba(0,0,0,.4);
    --shadow-lg:0 16px 48px rgba(0,0,0,.5);
    --shadow-glow:0 0 40px rgba(79,140,255,.15);
    --radius-sm:8px;
    --radius-md:12px;
    --radius-lg:16px;
    --radius-xl:20px;
    --radius-full:999px;
    --font-sans:'Inter',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;
    --font-mono:'JetBrains Mono','SF Mono',ui-monospace,Consolas,monospace;
    --sidebar-w:268px;
    --sidebar-w-collapsed:68px;
    --agents-w:300px;
    --topbar-h:60px;
    --transition:cubic-bezier(.16,1,.3,1);
  }
  *{box-sizing:border-box}
  html,body{margin:0;padding:0;height:100%}
  body{
    font-family:var(--font-sans);
    background:var(--bg-base);
    color:var(--text-primary);
    font-size:14px;
    line-height:1.5;
    -webkit-font-smoothing:antialiased;
    overflow:hidden;
  }
  button{font-family:inherit;cursor:pointer;border:none;background:none;color:inherit}
  input,textarea{font-family:inherit;color:inherit}
  a{color:var(--accent-blue);text-decoration:none}
  a:hover{text-decoration:underline}
  ::selection{background:rgba(79,140,255,.3)}
  ::-webkit-scrollbar{width:8px;height:8px}
  ::-webkit-scrollbar-track{background:transparent}
  ::-webkit-scrollbar-thumb{background:#22222d;border-radius:4px}
  ::-webkit-scrollbar-thumb:hover{background:#2e2e3c}

  /* ---------- Screens ---------- */
  .screen{position:fixed;inset:0;display:none}
  .screen.active{display:flex}

  /* ---------- Auth ---------- */
  #auth-screen{
    align-items:center;justify-content:center;
    background:radial-gradient(circle at 20% 20%,rgba(79,140,255,.08) 0%,transparent 50%),
               radial-gradient(circle at 80% 80%,rgba(139,92,246,.08) 0%,transparent 50%),
               var(--bg-base);
    padding:24px;
  }
  .auth-card{
    width:100%;max-width:400px;
    background:var(--bg-panel);
    border:1px solid var(--border-default);
    border-radius:var(--radius-xl);
    padding:40px 32px;
    box-shadow:var(--shadow-lg),var(--shadow-glow);
  }
  .auth-logo{
    display:flex;align-items:center;gap:12px;margin-bottom:24px;justify-content:center;
  }
  .auth-logo .logo-mark{
    width:44px;height:44px;border-radius:12px;
    background:var(--gradient-primary);
    display:flex;align-items:center;justify-content:center;
    box-shadow:0 0 24px rgba(79,140,255,.35);
  }
  .auth-logo .logo-mark svg{width:24px;height:24px;color:#fff}
  .auth-logo .logo-text{font-size:20px;font-weight:700;letter-spacing:-.02em}
  .auth-logo .logo-text span{background:var(--gradient-primary);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
  .auth-card h1{font-size:22px;font-weight:600;margin:0 0 6px;text-align:center;letter-spacing:-.01em}
  .auth-card .sub{color:var(--text-secondary);font-size:13px;text-align:center;margin:0 0 28px}
  .auth-field{margin-bottom:14px}
  .auth-field label{display:block;font-size:12px;font-weight:500;color:var(--text-secondary);margin-bottom:6px}
  .auth-field input{
    width:100%;padding:11px 14px;background:var(--bg-input);
    border:1px solid var(--border-default);border-radius:var(--radius-md);
    font-size:14px;outline:none;transition:border-color .15s;
  }
  .auth-field input:focus{border-color:var(--accent-blue);box-shadow:0 0 0 3px rgba(79,140,255,.12)}
  .auth-btn{
    width:100%;padding:12px;border-radius:var(--radius-md);
    background:var(--gradient-primary);color:#fff;font-weight:600;font-size:14px;
    transition:opacity .15s,transform .15s;
  }
  .auth-btn:hover{opacity:.92}
  .auth-btn:active{transform:scale(.99)}
  .auth-btn:disabled{opacity:.5;cursor:not-allowed}
  .auth-toggle{
    text-align:center;font-size:13px;color:var(--text-secondary);margin-top:20px;
  }
  .auth-toggle button{color:var(--accent-blue);font-weight:500}
  .auth-toggle button:hover{text-decoration:underline}
  .auth-error{
    background:rgba(239,68,68,.1);border:1px solid rgba(239,68,68,.3);
    color:#fca5a5;padding:10px 12px;border-radius:var(--radius-sm);
    font-size:13px;margin-bottom:14px;display:none;
  }
  .auth-error.show{display:block}
  .auth-notice{
    background:rgba(16,185,129,.1);border:1px solid rgba(16,185,129,.3);
    color:#6ee7b7;padding:10px 12px;border-radius:var(--radius-sm);
    font-size:13px;margin-bottom:14px;display:none;
  }
  .auth-notice.show{display:block}

  /* ---------- App shell ---------- */
  #app-screen{display:none}
  #app-screen.active{display:flex}

  .app{display:flex;height:100vh;width:100vw;overflow:hidden}
  .backdrop{
    position:fixed;inset:0;background:rgba(0,0,0,.6);backdrop-filter:blur(4px);
    opacity:0;pointer-events:none;transition:opacity .25s;z-index:40;
  }
  .backdrop.show{opacity:1;pointer-events:auto}

  /* ---------- Sidebar ---------- */
  .sidebar{
    width:var(--sidebar-w);flex-shrink:0;
    background:var(--bg-elevated);
    border-right:1px solid var(--border-subtle);
    display:flex;flex-direction:column;
    transition:width .25s var(--transition);
    z-index:50;
  }
  .sidebar-header{
    display:flex;align-items:center;gap:10px;
    padding:16px 18px;height:var(--topbar-h);
    border-bottom:1px solid var(--border-subtle);
  }
  .sidebar-logo{
    width:32px;height:32px;border-radius:9px;flex-shrink:0;
    background:var(--gradient-primary);
    display:flex;align-items:center;justify-content:center;
    box-shadow:0 0 16px rgba(79,140,255,.3);
  }
  .sidebar-logo svg{width:18px;height:18px;color:#fff}
  .sidebar-brand{font-weight:700;font-size:15px;letter-spacing:-.01em;white-space:nowrap}
  .sidebar-brand span{background:var(--gradient-primary);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}

  .sidebar-new{padding:14px 14px 8px}
  .new-chat-btn{
    width:100%;display:flex;align-items:center;gap:10px;
    padding:10px 14px;border-radius:var(--radius-md);
    background:var(--bg-panel);border:1px solid var(--border-default);
    font-weight:500;font-size:13.5px;color:var(--text-primary);
    transition:background .15s,border-color .15s;
  }
  .new-chat-btn:hover{background:var(--bg-hover);border-color:var(--border-strong)}
  .new-chat-btn svg{width:16px;height:16px;color:var(--text-secondary)}

  .sidebar-nav{flex:1;overflow-y:auto;padding:8px 10px}
  .nav-section-label{
    font-size:10.5px;font-weight:600;text-transform:uppercase;letter-spacing:.08em;
    color:var(--text-muted);padding:12px 10px 6px;
  }
  .nav-item{
    display:flex;align-items:center;gap:11px;
    width:100%;padding:9px 10px;border-radius:var(--radius-sm);
    color:var(--text-secondary);font-size:13.5px;font-weight:500;
    transition:background .15s,color .15s;
    margin-bottom:1px;
  }
  .nav-item:hover{background:var(--bg-hover);color:var(--text-primary)}
  .nav-item.active{background:var(--bg-panel-2);color:var(--text-primary);position:relative}
  .nav-item.active::before{
    content:'';position:absolute;left:-10px;top:50%;transform:translateY(-50%);
    width:3px;height:18px;background:var(--gradient-primary);border-radius:0 3px 3px 0;
  }
  .nav-item svg{width:16px;height:16px;flex-shrink:0;opacity:.9}
  .nav-item.active svg{color:var(--accent-blue);opacity:1}
  .nav-item .nav-label{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}

  .history-empty{
    font-size:12px;color:var(--text-muted);padding:8px 10px;line-height:1.5;
  }

  .sidebar-footer{
    padding:12px 14px;border-top:1px solid var(--border-subtle);
  }
  .user-chip{
    display:flex;align-items:center;gap:10px;
    padding:8px;border-radius:var(--radius-md);
    transition:background .15s;cursor:pointer;width:100%;
  }
  .user-chip:hover{background:var(--bg-hover)}
  .user-avatar{
    width:32px;height:32px;border-radius:50%;flex-shrink:0;
    background:var(--gradient-primary);display:flex;align-items:center;justify-content:center;
    font-weight:600;font-size:13px;color:#fff;
  }
  .user-info{flex:1;min-width:0;text-align:left}
  .user-email{font-size:12.5px;font-weight:500;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .user-role{font-size:11px;color:var(--text-muted)}
  .signout-btn{
    width:32px;height:32px;border-radius:var(--radius-sm);
    display:flex;align-items:center;justify-content:center;
    color:var(--text-muted);transition:background .15s,color .15s;
  }
  .signout-btn:hover{background:var(--bg-hover);color:var(--accent-red)}
  .signout-btn svg{width:15px;height:15px}

  /* Collapsed sidebar (desktop) */
  .sidebar.collapsed{width:var(--sidebar-w-collapsed)}
  .sidebar.collapsed .sidebar-brand,
  .sidebar.collapsed .nav-section-label,
  .sidebar.collapsed .nav-label,
  .sidebar.collapsed .new-chat-btn span,
  .sidebar.collapsed .user-info,
  .sidebar.collapsed .signout-btn,
  .sidebar.collapsed .history-empty{display:none}
  .sidebar.collapsed .sidebar-header{justify-content:center;padding:16px 8px}
  .sidebar.collapsed .new-chat-btn{justify-content:center;padding:10px}
  .sidebar.collapsed .nav-item{justify-content:center;padding:10px}

  /* ---------- Main column ---------- */
  .main-column{flex:1;display:flex;flex-direction:column;min-width:0;overflow:hidden}

  .topbar{
    display:flex;align-items:center;gap:12px;
    height:var(--topbar-h);padding:0 20px;flex-shrink:0;
    background:rgba(13,13,20,.75);backdrop-filter:blur(20px);
    border-bottom:1px solid var(--border-subtle);
    z-index:20;
  }
  .icon-btn{
    width:34px;height:34px;border-radius:var(--radius-sm);
    display:flex;align-items:center;justify-content:center;
    color:var(--text-secondary);transition:background .15s,color .15s;
    flex-shrink:0;
  }
  .icon-btn:hover{background:var(--bg-hover);color:var(--text-primary)}
  .icon-btn svg{width:18px;height:18px}
  .topbar-title{font-size:14px;font-weight:600;letter-spacing:-.01em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .topbar-title .sub{font-size:11.5px;font-weight:400;color:var(--text-muted);margin-left:8px}
  .topbar-spacer{flex:1}
  .status-pill{
    display:inline-flex;align-items:center;gap:7px;
    padding:5px 11px;border-radius:var(--radius-full);
    background:var(--bg-panel);border:1px solid var(--border-subtle);
    font-size:11.5px;font-weight:500;color:var(--text-secondary);
    white-space:nowrap;
  }
  .status-dot{width:6px;height:6px;border-radius:50%;background:var(--text-muted);flex-shrink:0}
  .status-pill.checking .status-dot{background:var(--accent-amber);animation:pulse 1.6s infinite}
  .status-pill.online .status-dot{background:var(--accent-green);box-shadow:0 0 8px rgba(16,185,129,.6)}
  .status-pill.offline .status-dot{background:var(--accent-red)}
  @keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}

  /* ---------- Content grid ---------- */
  .content{
    flex:1;display:flex;min-height:0;overflow:hidden;
  }

  /* ---------- Chat area ---------- */
  .chat-area{
    flex:1;display:flex;flex-direction:column;min-width:0;
    position:relative;
  }
  .messages-scroll{
    flex:1;overflow-y:auto;scroll-behavior:smooth;
    padding:24px 0;
  }
  .messages-inner{
    max-width:820px;margin:0 auto;padding:0 28px;
    display:flex;flex-direction:column;gap:20px;
  }

  .msg{
    display:flex;gap:14px;animation:fadeUp .35s var(--transition);
  }
  @keyframes fadeUp{
    from{opacity:0;transform:translateY(8px)}
    to{opacity:1;transform:translateY(0)}
  }
  .msg-avatar{
    width:32px;height:32px;border-radius:9px;flex-shrink:0;
    display:flex;align-items:center;justify-content:center;
    font-weight:600;font-size:12px;
  }
  .msg.user .msg-avatar{background:var(--bg-panel-2);border:1px solid var(--border-default);color:var(--text-secondary)}
  .msg.assistant .msg-avatar{background:var(--gradient-primary);color:#fff;box-shadow:0 0 16px rgba(79,140,255,.3)}
  .msg-avatar svg{width:16px;height:16px}
  .msg-body{flex:1;min-width:0;padding-top:4px}
  .msg-meta{display:flex;align-items:baseline;gap:10px;margin-bottom:6px}
  .msg-role{font-size:13px;font-weight:600;color:var(--text-primary)}
  .msg-time{font-size:11px;color:var(--text-muted)}
  .msg-content{
    font-size:14.5px;line-height:1.65;color:var(--text-primary);
    word-wrap:break-word;overflow-wrap:break-word;
  }
  .msg-content > *:first-child{margin-top:0}
  .msg-content > *:last-child{margin-bottom:0}
  .msg-content p{margin:0 0 12px}
  .msg-content strong{font-weight:600;color:#fff}
  .msg-content em{font-style:italic}
  .msg-content code{
    font-family:var(--font-mono);font-size:12.5px;
    background:rgba(255,255,255,.06);padding:2px 6px;border-radius:5px;
    border:1px solid var(--border-subtle);color:#c9d1d9;
  }
  .msg-content pre{
    position:relative;background:#0a0a10;border:1px solid var(--border-default);
    border-radius:var(--radius-md);padding:14px 16px;margin:10px 0;
    overflow-x:auto;font-family:var(--font-mono);font-size:12.5px;line-height:1.6;
  }
  .msg-content pre code{
    background:none;border:none;padding:0;color:#c9d1d9;font-size:inherit;
  }
  .msg-content pre .copy-btn{
    position:absolute;top:8px;right:8px;
    padding:4px 9px;border-radius:6px;
    background:var(--bg-panel-2);border:1px solid var(--border-default);
    color:var(--text-secondary);font-size:11px;font-weight:500;
    opacity:0;transition:opacity .15s,background .15s,color .15s;
  }
  .msg-content pre:hover .copy-btn{opacity:1}
  .msg-content pre .copy-btn:hover{background:var(--bg-hover);color:var(--text-primary)}

  .msg.user .msg-content{color:var(--text-secondary)}
  .msg.user .msg-content strong{color:var(--text-primary)}

  /* Typing indicator */
  .typing{display:inline-flex;gap:5px;align-items:center;padding:4px 0}
  .typing span{
    width:7px;height:7px;border-radius:50%;background:var(--accent-blue);opacity:.4;
    animation:typing 1.4s infinite;
  }
  .typing span:nth-child(2){animation-delay:.15s;background:var(--accent-violet)}
  .typing span:nth-child(3){animation-delay:.3s;background:var(--accent-cyan)}
  @keyframes typing{
    0%,60%,100%{transform:translateY(0);opacity:.4}
    30%{transform:translateY(-6px);opacity:1}
  }

  /* Welcome state */
  .welcome{
    display:none;flex:1;align-items:center;justify-content:center;
    padding:24px;overflow-y:auto;
  }
  .welcome.show{display:flex}
  .messages-scroll:has(.msg){display:block}
  .welcome-inner{max-width:640px;width:100%;text-align:center}
  .welcome-icon{
    width:72px;height:72px;margin:0 auto 24px;border-radius:20px;
    background:var(--gradient-primary);display:flex;align-items:center;justify-content:center;
    box-shadow:0 0 60px rgba(79,140,255,.35),0 0 100px rgba(139,92,246,.2);
    animation:float 4s ease-in-out infinite;
  }
  @keyframes float{0%,100%{transform:translateY(0)}50%{transform:translateY(-8px)}}
  .welcome-icon svg{width:36px;height:36px;color:#fff}
  .welcome h2{font-size:26px;font-weight:600;margin:0 0 8px;letter-spacing:-.02em}
  .welcome h2 .gradient{background:var(--gradient-primary);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
  .welcome p{color:var(--text-secondary);font-size:14.5px;margin:0 0 32px}
  .suggestions{
    display:grid;grid-template-columns:repeat(2,1fr);gap:10px;
    max-width:560px;margin:0 auto;
  }
  .suggestion{
    display:flex;align-items:flex-start;gap:11px;text-align:left;
    padding:13px 15px;border-radius:var(--radius-md);
    background:var(--bg-panel);border:1px solid var(--border-subtle);
    transition:border-color .15s,background .15s,transform .15s;
  }
  .suggestion:hover{
    border-color:var(--border-strong);background:var(--bg-panel-2);transform:translateY(-1px);
  }
  .suggestion-icon{
    width:28px;height:28px;border-radius:7px;flex-shrink:0;
    background:var(--gradient-soft);border:1px solid var(--border-subtle);
    display:flex;align-items:center;justify-content:center;color:var(--accent-blue);
  }
  .suggestion-icon svg{width:14px;height:14px}
  .suggestion-text{flex:1;min-width:0}
  .suggestion-title{font-size:13px;font-weight:600;color:var(--text-primary);margin-bottom:2px}
  .suggestion-desc{font-size:11.5px;color:var(--text-muted);line-height:1.4}

  /* Composer */
  .composer-wrapper{
    padding:0 28px 20px;flex-shrink:0;
    background:linear-gradient(to top,var(--bg-base) 60%,transparent);
  }
  .composer-inner{max-width:820px;margin:0 auto}
  .composer{
    display:flex;align-items:flex-end;gap:8px;
    background:var(--bg-panel);border:1px solid var(--border-default);
    border-radius:var(--radius-lg);padding:8px 8px 8px 14px;
    transition:border-color .15s,box-shadow .15s;
    box-shadow:var(--shadow-md);
  }
  .composer:focus-within{
    border-color:var(--border-strong);
    box-shadow:var(--shadow-md),0 0 0 3px rgba(79,140,255,.1);
  }
  .composer.processing{border-color:rgba(79,140,255,.4)}
  .composer textarea{
    flex:1;background:none;border:none;outline:none;resize:none;
    font-size:14.5px;line-height:1.5;padding:8px 0;
    max-height:200px;min-height:24px;color:var(--text-primary);
  }
  .composer textarea::placeholder{color:var(--text-muted)}
  .composer-actions{display:flex;gap:4px;align-items:center;padding-bottom:2px}
  .composer-btn{
    width:34px;height:34px;border-radius:var(--radius-sm);
    display:flex;align-items:center;justify-content:center;
    color:var(--text-secondary);transition:background .15s,color .15s;
  }
  .composer-btn:hover{background:var(--bg-hover);color:var(--text-primary)}
  .composer-btn svg{width:17px;height:17px}
  .composer-btn.send{
    background:var(--gradient-primary);color:#fff;
    box-shadow:0 2px 12px rgba(79,140,255,.3);
  }
  .composer-btn.send:hover{opacity:.9}
  .composer-btn.send:disabled{opacity:.4;cursor:not-allowed;box-shadow:none}
  .composer-footer{
    display:flex;justify-content:space-between;align-items:center;
    padding:8px 6px 0;font-size:11px;color:var(--text-muted);
  }
  .composer-footer kbd{
    font-family:var(--font-mono);font-size:10.5px;
    background:var(--bg-panel-2);border:1px solid var(--border-subtle);
    padding:1px 5px;border-radius:4px;color:var(--text-secondary);
  }

  /* ---------- Agents panel ---------- */
  .agents-panel{
    width:var(--agents-w);flex-shrink:0;
    background:var(--bg-elevated);
    border-left:1px solid var(--border-subtle);
    display:flex;flex-direction:column;
    overflow-y:auto;
  }
  .agents-header{
    padding:18px 18px 12px;border-bottom:1px solid var(--border-subtle);
    display:flex;align-items:center;justify-content:space-between;
  }
  .agents-header h3{font-size:13px;font-weight:600;letter-spacing:-.01em;margin:0}
  .agents-header .count{
    font-size:11px;color:var(--text-muted);font-weight:500;
    background:var(--bg-panel);padding:2px 7px;border-radius:var(--radius-full);
    border:1px solid var(--border-subtle);
  }
  .agent-list{padding:12px;display:flex;flex-direction:column;gap:8px}
  .agent-card{
    background:var(--bg-panel);border:1px solid var(--border-subtle);
    border-radius:var(--radius-md);padding:12px 13px;
    transition:border-color .15s,background .15s;
  }
  .agent-card:hover{border-color:var(--border-default);background:var(--bg-panel-2)}
  .agent-card[data-status="working"]{border-color:rgba(79,140,255,.35);background:rgba(79,140,255,.04)}
  .agent-top{display:flex;align-items:center;gap:10px;margin-bottom:6px}
  .agent-icon{
    width:30px;height:30px;border-radius:8px;flex-shrink:0;
    display:flex;align-items:center;justify-content:center;
    background:var(--bg-panel-2);border:1px solid var(--border-default);
    color:var(--text-secondary);
  }
  .agent-icon svg{width:15px;height:15px}
  .agent-card[data-agent="main"] .agent-icon{color:var(--accent-blue);background:rgba(79,140,255,.08);border-color:rgba(79,140,255,.2)}
  .agent-card[data-agent="research"] .agent-icon{color:var(--accent-cyan);background:rgba(34,211,238,.08);border-color:rgba(34,211,238,.2)}
  .agent-card[data-agent="coding"] .agent-icon{color:var(--accent-violet);background:rgba(139,92,246,.08);border-color:rgba(139,92,246,.2)}
  .agent-card[data-agent="personal"] .agent-icon{color:var(--accent-amber);background:rgba(245,158,11,.08);border-color:rgba(245,158,11,.2)}
  .agent-card[data-agent="business"] .agent-icon{color:var(--accent-green);background:rgba(16,185,129,.08);border-color:rgba(16,185,129,.2)}
  .agent-name{font-size:12.5px;font-weight:600;color:var(--text-primary);letter-spacing:-.005em}
  .agent-desc{font-size:11px;color:var(--text-muted);line-height:1.4;margin-bottom:8px}
  .agent-status{display:flex;align-items:center;gap:6px;font-size:11px;color:var(--text-secondary)}
  .agent-status .dot{
    width:6px;height:6px;border-radius:50%;background:var(--text-muted);flex-shrink:0;
  }
  .agent-card[data-status="working"] .agent-status .dot{background:var(--accent-blue);box-shadow:0 0 8px rgba(79,140,255,.6);animation:pulse 1.4s infinite}
  .agent-card[data-status="completed"] .agent-status .dot{background:var(--accent-green)}
  .agent-card[data-status="failed"] .agent-status .dot{background:var(--accent-red)}
  .agent-status .label{text-transform:capitalize}

  .agents-note{
    margin:8px 12px 16px;padding:10px 12px;
    background:rgba(245,158,11,.06);border:1px solid rgba(245,158,11,.18);
    border-radius:var(--radius-sm);font-size:11px;color:#d4b169;line-height:1.5;
  }
  .agents-note strong{color:#f0c674;font-weight:600}

  /* ---------- Toast ---------- */
  .toast-container{
    position:fixed;bottom:24px;right:24px;z-index:100;
    display:flex;flex-direction:column;gap:8px;pointer-events:none;
  }
  .toast{
    pointer-events:auto;
    padding:12px 16px;border-radius:var(--radius-md);
    background:var(--bg-panel-2);border:1px solid var(--border-default);
    font-size:13px;color:var(--text-primary);box-shadow:var(--shadow-lg);
    display:flex;align-items:center;gap:10px;
    min-width:220px;max-width:380px;
    animation:toastIn .25s var(--transition);
  }
  .toast.error{border-color:rgba(239,68,68,.4);color:#fca5a5}
  .toast.success{border-color:rgba(16,185,129,.4);color:#6ee7b7}
  .toast svg{width:16px;height:16px;flex-shrink:0}
  @keyframes toastIn{from{opacity:0;transform:translateX(20px)}to{opacity:1;transform:translateX(0)}}

  /* ---------- Responsive ---------- */
  @media(max-width:1180px){
    .agents-panel{display:none}
    .agents-panel.mobile-open{
      display:flex;position:fixed;top:0;right:0;bottom:0;
      width:min(var(--agents-w),85vw);z-index:60;box-shadow:var(--shadow-lg);
    }
  }
  @media(max-width:820px){
    :root{--sidebar-w:280px}
    .sidebar{
      position:fixed;top:0;left:0;bottom:0;z-index:60;
      transform:translateX(-100%);transition:transform .3s var(--transition);
    }
    .sidebar.mobile-open{transform:translateX(0);box-shadow:var(--shadow-lg)}
    .sidebar.collapsed{width:var(--sidebar-w)}
    .sidebar.collapsed .sidebar-brand,
    .sidebar.collapsed .nav-section-label,
    .sidebar.collapsed .nav-label,
    .sidebar.collapsed .new-chat-btn span,
    .sidebar.collapsed .user-info{display:block}
    .sidebar.collapsed .sidebar-header{justify-content:flex-start;padding:16px 18px}
    .sidebar.collapsed .new-chat-btn{justify-content:flex-start;padding:10px 14px}
    .sidebar.collapsed .nav-item{justify-content:flex-start;padding:9px 10px}
    .messages-inner{padding:0 16px}
    .composer-wrapper{padding:0 16px 16px}
    .suggestions{grid-template-columns:1fr}
    .welcome h2{font-size:22px}
    .topbar{padding:0 12px}
    .topbar-title .sub{display:none}
  }
  @media(max-width:480px){
    .msg{gap:10px}
    .msg-avatar{width:28px;height:28px}
    .msg-content{font-size:14px}
    .topbar-title{font-size:13px}
    .status-pill span.label{display:none}
    .status-pill{padding:6px 9px}
  }
</style>
</head>
<body>

<!-- ============ AUTH SCREEN ============ -->
<div id="auth-screen" class="screen active">
  <div class="auth-card">
    <div class="auth-logo">
      <div class="logo-mark">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M12 2L3 7l9 5 9-5-9-5z"/>
          <path d="M3 12l9 5 9-5"/>
          <path d="M3 17l9 5 9-5"/>
        </svg>
      </div>
      <div class="logo-text">WONKIE <span>AI</span></div>
    </div>
    <h1 id="auth-title">Welcome back</h1>
    <p class="sub" id="auth-sub">Sign in to your command centre</p>

    <div id="auth-error" class="auth-error"></div>
    <div id="auth-notice" class="auth-notice"></div>

    <form id="auth-form" autocomplete="on">
      <div class="auth-field">
        <label for="email">Email</label>
        <input id="email" type="email" placeholder="you@example.com" required autocomplete="email"/>
      </div>
      <div class="auth-field">
        <label for="password">Password</label>
        <input id="password" type="password" placeholder="••••••••" required autocomplete="current-password"/>
      </div>
      <button type="submit" class="auth-btn" id="auth-submit">Sign in</button>
    </form>
    <div class="auth-toggle">
      <span id="auth-toggle-text">Don't have an account?</span>
      <button type="button" id="auth-toggle-btn">Sign up</button>
    </div>
  </div>
</div>

<!-- ============ APP SCREEN ============ -->
<div id="app-screen" class="app">
  <!-- Sidebar -->
  <aside id="sidebar" class="sidebar">
    <div class="sidebar-header">
      <div class="sidebar-logo">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M12 2L3 7l9 5 9-5-9-5z"/>
          <path d="M3 12l9 5 9-5"/>
          <path d="M3 17l9 5 9-5"/>
        </svg>
      </div>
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
        <span class="nav-label">Chat</span>
      </button>
      <button class="nav-item" onclick="showToast('Coming soon — requires backend endpoint','error')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="9" cy="7" r="4"/><path d="M3 21v-2a4 4 0 0 1 4-4h4"/><path d="M16 11h6"/><path d="M19 8v6"/></svg>
        <span class="nav-label">AI Agents</span>
      </button>
      <button class="nav-item" onclick="showToast('Coming soon — requires backend endpoint','error')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>
        <span class="nav-label">Research</span>
      </button>
      <button class="nav-item" onclick="showToast('Coming soon — requires backend endpoint','error')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg>
        <span class="nav-label">Coding</span>
      </button>
      <button class="nav-item" onclick="showToast('Coming soon — requires backend endpoint','error')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="18" rx="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/></svg>
        <span class="nav-label">Personal</span>
      </button>
      <button class="nav-item" onclick="showToast('Coming soon — requires backend endpoint','error')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>
        <span class="nav-label">Business</span>
      </button>

      <div class="nav-section-label">Library</div>
      <div class="history-empty">No saved conversations. History persistence requires a backend endpoint.</div>

      <div class="nav-section-label">System</div>
      <button class="nav-item" onclick="showToast('Coming soon — requires backend endpoint','error')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
        <span class="nav-label">Settings</span>
      </button>
    </nav>

    <div class="sidebar-footer">
      <div class="user-chip">
        <div class="user-avatar" id="user-avatar">?</div>
        <div class="user-info">
          <div class="user-email" id="user-email">—</div>
          <div class="user-role">Signed in</div>
        </div>
        <button class="signout-btn" title="Sign out" onclick="handleSignOut()">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/><polyline points="16 17 21 12 16 7"/><line x1="21" y1="12" x2="9" y2="12"/></svg>
        </button>
      </div>
    </div>
  </aside>

  <div id="sidebar-backdrop" class="backdrop"></div>

  <!-- Main column -->
  <div class="main-column">
    <header class="topbar">
      <button class="icon-btn" onclick="toggleSidebar()" title="Toggle sidebar">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="12" x2="21" y2="12"/><line x1="3" y1="18" x2="21" y2="18"/></svg>
      </button>
      <div class="topbar-title">
        WONKIE AI <span class="sub" id="topbar-sub">Command Centre</span>
      </div>
      <div class="topbar-spacer"></div>
      <div class="status-pill checking" id="status-pill" title="Backend status">
        <span class="status-dot"></span>
        <span class="label" id="status-label">Checking…</span>
      </div>
      <button class="icon-btn" onclick="toggleAgentsPanel()" title="Agents" style="margin-left:4px">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="9" cy="7" r="4"/><path d="M3 21v-2a4 4 0 0 1 4-4h4"/><path d="M16 11h6"/><path d="M19 8v6"/></svg>
      </button>
    </header>

    <div class="content">
      <main class="chat-area">
        <div class="messages-scroll" id="messages-scroll">
          <div class="messages-inner" id="messages"></div>
        </div>

        <div class="welcome show" id="welcome">
          <div class="welcome-inner">
            <div class="welcome-icon">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M12 2L3 7l9 5 9-5-9-5z"/>
                <path d="M3 12l9 5 9-5"/>
                <path d="M3 17l9 5 9-5"/>
              </svg>
            </div>
            <h2><span id="greeting">Good evening</span>. I'm <span class="gradient">WONKIE</span>.</h2>
            <p>Your personal AI command centre. What would you like me to work on today?</p>
            <div class="suggestions">
              <button class="suggestion" onclick="useSuggestion('Research the latest developments in AI agents and summarize the key trends')">
                <div class="suggestion-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg></div>
                <div class="suggestion-text"><div class="suggestion-title">Research a topic</div><div class="suggestion-desc">Get an intelligence summary</div></div>
              </button>
              <button class="suggestion" onclick="useSuggestion('Build a landing page for a SaaS product using modern HTML and CSS')">
                <div class="suggestion-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg></div>
                <div class="suggestion-text"><div class="suggestion-title">Build a website</div><div class="suggestion-desc">Code, debug, and deploy</div></div>
              </button>
              <button class="suggestion" onclick="useSuggestion('Analyze a business idea: an AI-powered meal planning app for busy professionals')">
                <div class="suggestion-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg></div>
                <div class="suggestion-text"><div class="suggestion-title">Analyze a business idea</div><div class="suggestion-desc">Market, competitors, strategy</div></div>
              </button>
              <button class="suggestion" onclick="useSuggestion('Help me organize my day with a focus on deep work and finishing my top three priorities')">
                <div class="suggestion-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="18" rx="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/></svg></div>
                <div class="suggestion-text"><div class="suggestion-title">Organize my day</div><div class="suggestion-desc">Plan priorities and focus</div></div>
              </button>
              <button class="suggestion" onclick="useSuggestion('Review this Python snippet and suggest improvements:\n\ndef add(a, b):\n    return a + b')">
                <div class="suggestion-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg></div>
                <div class="suggestion-text"><div class="suggestion-title">Write and debug code</div><div class="suggestion-desc">Review, fix, and explain</div></div>
              </button>
            </div>
          </div>
        </div>

        <div class="composer-wrapper">
          <div class="composer-inner">
            <form class="composer" id="composer" onsubmit="handleSend(event)">
              <textarea id="composer-input" placeholder="Message WONKIE…" rows="1"
                oninput="autoResize(this)" onkeydown="composerKeydown(event)"></textarea>
              <div class="composer-actions">
                <button type="button" class="composer-btn" title="Attach file" onclick="showToast('File uploads require a backend endpoint','error')">
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48"/></svg>
                </button>
                <button type="submit" class="composer-btn send" id="send-btn" title="Send" disabled>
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

      <aside class="agents-panel" id="agents-panel">
        <div class="agents-header">
          <h3>AI Workforce</h3>
          <span class="count">5 agents</span>
        </div>
        <div class="agent-list" id="agent-list"></div>
        <div class="agents-note">
          <strong>Note:</strong> The backend does not yet emit per-agent events. Statuses reflect honest UI state only.
        </div>
      </aside>
    </div>
  </div>
</div>

<div id="agents-backdrop" class="backdrop" onclick="closeAgentsPanel()"></div>
<div class="toast-container" id="toast-container"></div>

<script>
(function() {
  "use strict";

  if (typeof supabase === "undefined") {
    document.body.innerHTML = '<div style="padding:40px;text-align:center;color:#fca5a5;font-family:system-ui;">Failed to load Supabase library. Check your internet connection and reload.</div>';
    return;
  }

  const SUPABASE_URL = "{{SUPABASE_URL}}";
  const SUPABASE_ANON_KEY = "{{SUPABASE_ANON_KEY}}";
  const sb = supabase.createClient(SUPABASE_URL, SUPABASE_ANON_KEY);

  const state = {
    token: null,
    user: null,
    conversationId: null,
    processing: false,
    authMode: "signin", // "signin" | "signup"
    agents: [],
  };

  const AGENTS = [
    { id: "main",    name: "Main Agent",       desc: "Orchestrates the workforce and validates outputs.", status: "idle" },
    { id: "research", name: "Research Agent",   desc: "Gathers intelligence and synthesizes sources.",     status: "idle" },
    { id: "coding",  name: "Coding Agent",      desc: "Writes, reviews, and debugs code.",                 status: "idle" },
    { id: "personal", name: "Personal Assistant", desc: "Tasks, schedules, drafts, and daily planning.",    status: "idle" },
    { id: "business", name: "Business Agent",   desc: "Markets, competitors, and financial analysis.",     status: "idle" },
  ];

  // ---------- DOM refs ----------
  const $ = (id) => document.getElementById(id);
  const authScreen = $("auth-screen");
  const appScreen = $("app-screen");
  const authForm = $("auth-form");
  const authError = $("auth-error");
  const authNotice = $("auth-notice");
  const authSubmit = $("auth-submit");
  const authTitle = $("auth-title");
  const authSub = $("auth-sub");
  const authToggleText = $("auth-toggle-text");
  const authToggleBtn = $("auth-toggle-btn");
  const messages = $("messages");
  const messagesScroll = $("messages-scroll");
  const welcome = $("welcome");
  const composerInput = $("composer-input");
  const sendBtn = $("send-btn");
  const composer = $("composer");
  const statusPill = $("status-pill");
  const statusLabel = $("status-label");
  const sidebar = $("sidebar");
  const sidebarBackdrop = $("sidebar-backdrop");
  const agentsPanel = $("agents-panel");
  const agentsBackdrop = $("agents-backdrop");
  const agentList = $("agent-list");
  const toastContainer = $("toast-container");

  // ---------- Greeting ----------
  const hour = new Date().getHours();
  $("greeting").textContent =
    hour < 5 ? "Working late" : hour < 12 ? "Good morning" : hour < 18 ? "Good afternoon" : "Good evening";

  // ---------- Toast ----------
  function showToast(message, type) {
    const toast = document.createElement("div");
    toast.className = "toast " + (type === "success" ? "success" : type === "error" ? "error" : "");
    const icon = type === "success"
      ? '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>'
      : '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>';
    toast.innerHTML = icon + '<span></span>';
    toast.querySelector("span").textContent = message;
    toastContainer.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transition = "opacity .25s";
      setTimeout(() => toast.remove(), 250);
    }, 4200);
  }
  window.showToast = showToast;

  // ---------- Auth mode toggle ----------
  function setAuthMode(mode) {
    state.authMode = mode;
    if (mode === "signin") {
      authTitle.textContent = "Welcome back";
      authSub.textContent = "Sign in to your command centre";
      authSubmit.textContent = "Sign in";
      authToggleText.textContent = "Don't have an account?";
      authToggleBtn.textContent = "Sign up";
    } else {
      authTitle.textContent = "Create your account";
      authSub.textContent = "Set up your WONKIE AI command centre";
      authSubmit.textContent = "Create account";
      authToggleText.textContent = "Already have an account?";
      authToggleBtn.textContent = "Sign in";
    }
    authError.classList.remove("show");
    authNotice.classList.remove("show");
  }
  authToggleBtn.addEventListener("click", () => {
    setAuthMode(state.authMode === "signin" ? "signup" : "signin");
  });

  // ---------- Auth handlers ----------
  authForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    authError.classList.remove("show");
    authNotice.classList.remove("show");
    const email = $("email").value.trim();
    const password = $("password").value;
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
        if (data.session) {
          enterApp(data.session);
        } else {
          authNotice.textContent = "Account created. Check your email to confirm, then sign in.";
          authNotice.classList.add("show");
          setAuthMode("signin");
        }
      }
    } catch (err) {
      const msg = err && err.message ? err.message : "Something went wrong.";
      authError.textContent = msg;
      authError.classList.add("show");
    } finally {
      authSubmit.disabled = false;
      authSubmit.textContent = state.authMode === "signin" ? "Sign in" : "Create account";
    }
  });

  function enterApp(session) {
    state.token = session.access_token;
    state.user = session.user;
    const email = session.user && session.user.email ? session.user.email : "user";
    $("user-email").textContent = email;
    $("user-avatar").textContent = email.charAt(0).toUpperCase();
    authScreen.classList.remove("active");
    appScreen.classList.add("active");
    loadAgents();
    checkHealth();
    composerInput.focus();
  }

  async function handleSignOut() {
    try { await sb.auth.signOut(); } catch (e) {}
    state.token = null;
    state.user = null;
    state.conversationId = null;
    state.processing = false;
    appScreen.classList.remove("active");
    authScreen.classList.add("active");
    setAuthMode("signin");
    messages.innerHTML = "";
    welcome.classList.add("show");
    composerInput.value = "";
    autoResize(composerInput);
    sendBtn.disabled = true;
    authForm.reset();
  }
  window.handleSignOut = handleSignOut;

  // Restore session on load
  (async function restore() {
    try {
      const { data } = await sb.auth.getSession();
      if (data && data.session) enterApp(data.session);
      else authScreen.classList.add("active");
    } catch (e) {
      authScreen.classList.add("active");
    }
  })();

  // React to auth state changes (token refresh, sign-out from another tab)
  sb.auth.onAuthStateChange((event, session) => {
    if (event === "SIGNED_OUT") {
      state.token = null;
      state.user = null;
      appScreen.classList.remove("active");
      authScreen.classList.add("active");
    } else if (session && !state.token) {
      enterApp(session);
    } else if (session) {
      state.token = session.access_token;
    }
  });

  // ---------- Health check ----------
  async function checkHealth() {
    statusPill.className = "status-pill checking";
    statusLabel.textContent = "Checking…";
    try {
      const res = await fetch("/healthz", { cache: "no-store" });
      if (res.ok) {
        statusPill.className = "status-pill online";
        statusLabel.textContent = "Operational";
      } else {
        statusPill.className = "status-pill offline";
        statusLabel.textContent = "Degraded";
      }
    } catch (e) {
      statusPill.className = "status-pill offline";
      statusLabel.textContent = "Offline";
    }
  }
  setInterval(() => { if (state.token) checkHealth(); }, 60000);

  // ---------- Sidebar / agents panel toggles ----------
  function isMobile() { return window.innerWidth <= 820; }

  window.toggleSidebar = function() {
    if (isMobile()) {
      sidebar.classList.toggle("mobile-open");
      sidebarBackdrop.classList.toggle("show", sidebar.classList.contains("mobile-open"));
    } else {
      sidebar.classList.toggle("collapsed");
    }
  };
  sidebarBackdrop.addEventListener("click", () => {
    sidebar.classList.remove("mobile-open");
    sidebarBackdrop.classList.remove("show");
  });

  window.toggleAgentsPanel = function() {
    if (window.innerWidth <= 1180) {
      agentsPanel.classList.toggle("mobile-open");
      agentsBackdrop.classList.toggle("show", agentsPanel.classList.contains("mobile-open"));
    } else {
      agentsPanel.classList.toggle("hidden-desktop");
      if (agentsPanel.classList.contains("hidden-desktop")) {
        agentsPanel.style.display = "none";
      } else {
        agentsPanel.style.display = "flex";
      }
    }
  };
  window.closeAgentsPanel = function() {
    agentsPanel.classList.remove("mobile-open");
    agentsBackdrop.classList.remove("show");
  };

  // ---------- Agents ----------
  function loadAgents() {
    agentList.innerHTML = "";
    state.agents = AGENTS.map(a => ({ ...a }));
    state.agents.forEach(renderAgentCard);
  }

  function renderAgentCard(agent) {
    const card = document.createElement("div");
    card.className = "agent-card";
    card.dataset.agent = agent.id;
    card.dataset.status = agent.status;
    card.innerHTML = `
      <div class="agent-top">
        <div class="agent-icon">${agentIcon(agent.id)}</div>
        <div class="agent-name"></div>
      </div>
      <div class="agent-desc"></div>
      <div class="agent-status"><span class="dot"></span><span class="label"></span></div>
    `;
    card.querySelector(".agent-name").textContent = agent.name;
    card.querySelector(".agent-desc").textContent = agent.desc;
    card.querySelector(".agent-status .label").textContent = agent.status;
    agentList.appendChild(card);
  }

  function setAgentStatus(agentId, status) {
    const agent = state.agents.find(a => a.id === agentId);
    if (!agent) return;
    agent.status = status;
    const card = agentList.querySelector('[data-agent="' + agentId + '"]');
    if (card) {
      card.dataset.status = status;
      card.querySelector(".agent-status .label").textContent = status;
    }
  }

  function agentIcon(id) {
    const icons = {
      main: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2L3 7l9 5 9-5-9-5z"/><path d="M3 12l9 5 9-5"/><path d="M3 17l9 5 9-5"/></svg>',
      research: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>',
      coding: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg>',
      personal: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="18" rx="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/></svg>',
      business: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>',
    };
    return icons[id] || "";
  }

  // ---------- Composer ----------
  function autoResize(el) {
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 200) + "px";
    sendBtn.disabled = el.value.trim() === "" || state.processing;
  }
  window.autoResize = autoResize;

  window.composerKeydown = function(e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!sendBtn.disabled) document.getElementById("composer").requestSubmit();
    }
  };

  window.useSuggestion = function(text) {
    composerInput.value = text;
    autoResize(composerInput);
    composerInput.focus();
    // Move cursor to end
    composerInput.setSelectionRange(text.length, text.length);
  };

  window.newConversation = function() {
    if (state.processing) {
      showToast("Wait for the current response to finish.", "error");
      return;
    }
    messages.innerHTML = "";
    state.conversationId = null;
    welcome.classList.add("show");
    composerInput.value = "";
    autoResize(composerInput);
    composerInput.focus();
    setAgentStatus("main", "idle");
    if (isMobile()) {
      sidebar.classList.remove("mobile-open");
      sidebarBackdrop.classList.remove("show");
    }
  };

  // ---------- Send ----------
  window.handleSend = async function(e) {
    e.preventDefault();
    if (state.processing) return;
    const text = composerInput.value.trim();
    if (!text) return;

    // Hide welcome on first message
    welcome.classList.remove("show");

    appendMessage("user", text);
    composerInput.value = "";
    autoResize(composerInput);

    state.processing = true;
    sendBtn.disabled = true;
    composer.classList.add("processing");
    setAgentStatus("main", "working");

    const typingEl = appendTyping();

    try {
      const res = await fetch("/chat", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Authorization": "Bearer " + state.token,
        },
        body: JSON.stringify({
          message: text,
          conversation_id: state.conversationId,
        }),
      });

      if (res.status === 401) {
        throw new Error("Session expired. Please sign in again.");
      }

      const data = await res.json();

      typingEl.remove();

      if (!res.ok) {
        const detail = data && data.detail ? data.detail : "Request failed.";
        appendMessage("assistant", "**Error:** " + detail);
        showToast("Request failed", "error");
        setAgentStatus("main", "failed");
      } else {
        const reply = data.reply || "(empty response)";
        appendMessage("assistant", reply);
        if (data.conversation_id) state.conversationId = data.conversation_id;
        setAgentStatus("main", "completed");
        setTimeout(() => setAgentStatus("main", "idle"), 2000);
      }
    } catch (err) {
      typingEl.remove();
      const msg = err && err.message ? err.message : "Network error.";
      appendMessage("assistant", "**Error:** " + msg);
      showToast(msg, "error");
      setAgentStatus("main", "failed");
      if (msg.toLowerCase().includes("session expired")) {
        setTimeout(handleSignOut, 1500);
      }
    } finally {
      state.processing = false;
      composer.classList.remove("processing");
      sendBtn.disabled = composerInput.value.trim() === "";
      composerInput.focus();
    }
  };

  // ---------- Messages ----------
  function appendMessage(role, text) {
    const wrap = document.createElement("div");
    wrap.className = "msg " + role;

    const avatar = document.createElement("div");
    avatar.className = "msg-avatar";
    if (role === "user") {
      const initial = (state.user && state.user.email ? state.user.email.charAt(0) : "U").toUpperCase();
      avatar.textContent = initial;
    } else {
      avatar.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2L3 7l9 5 9-5-9-5z"/><path d="M3 12l9 5 9-5"/><path d="M3 17l9 5 9-5"/></svg>';
    }

    const body = document.createElement("div");
    body.className = "msg-body";

    const meta = document.createElement("div");
    meta.className = "msg-meta";
    const roleEl = document.createElement("div");
    roleEl.className = "msg-role";
    roleEl.textContent = role === "user" ? "You" : "WONKIE";
    const timeEl = document.createElement("div");
    timeEl.className = "msg-time";
    timeEl.textContent = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    meta.appendChild(roleEl);
    meta.appendChild(timeEl);

    const content = document.createElement("div");
    content.className = "msg-content";
    content.innerHTML = role === "user" ? escapeHtml(text).replace(/\n/g, "<br>") : renderMarkdown(text);

    body.appendChild(meta);
    body.appendChild(content);
    wrap.appendChild(avatar);
    wrap.appendChild(body);
    messages.appendChild(wrap);
    scrollToBottom();
    return wrap;
  }

  function appendTyping() {
    const wrap = document.createElement("div");
    wrap.className = "msg assistant";
    const avatar = document.createElement("div");
    avatar.className = "msg-avatar";
    avatar.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2L3 7l9 5 9-5-9-5z"/><path d="M3 12l9 5 9-5"/><path d="M3 17l9 5 9-5"/></svg>';
    const body = document.createElement("div");
    body.className = "msg-body";
    const meta = document.createElement("div");
    meta.className = "msg-meta";
    meta.innerHTML = '<div class="msg-role">WONKIE</div><div class="msg-time">working…</div>';
    const content = document.createElement("div");
    content.className = "msg-content";
    content.innerHTML = '<div class="typing"><span></span><span></span><span></span></div>';
    body.appendChild(meta);
    body.appendChild(content);
    wrap.appendChild(avatar);
    wrap.appendChild(body);
    messages.appendChild(wrap);
    scrollToBottom();
    return wrap;
  }

  function scrollToBottom() {
    messagesScroll.scrollTop = messagesScroll.scrollHeight;
  }

  // ---------- Markdown (safe) ----------
  function escapeHtml(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function renderMarkdown(text) {
    let html = escapeHtml(text);

    // Fenced code blocks
    html = html.replace(/```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g, function(_, lang, code) {
      const label = lang ? '<span style="position:absolute;top:8px;left:14px;font-size:10.5px;color:#60606f;text-transform:uppercase;letter-spacing:.06em;">' + lang + '</span>' : "";
      return '<pre>' + label + '<code>' + code.replace(/\n$/, "") + '</code><button class="copy-btn" onclick="copyCode(this)">Copy</button></pre>';
    });

    // Inline code
    html = html.replace(/`([^`\n]+)`/g, "<code>$1</code>");

    // Bold + italic
    html = html.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");

    // Headings
    html = html.replace(/^### (.+)$/gm, "<strong>$1</strong>");
    html = html.replace(/^## (.+)$/gm, "<strong>$1</strong>");
    html = html.replace(/^# (.+)$/gm, "<strong>$1</strong>");

    // Links [text](url)
    html = html.replace(/\[([^\]]+)\]\(([^)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');

    // Paragraphs / line breaks
    html = html.split(/\n{2,}/).map(function(block) {
      if (block.indexOf("<pre>") !== -1 || block.indexOf("<code>") === 0) return block;
      return "<p>" + block.replace(/\n/g, "<br>") + "</p>";
    }).join("");

    return html;
  }

  window.copyCode = function(btn) {
    const code = btn.parentElement.querySelector("code");
    if (!code) return;
    const text = code.textContent;
    if (navigator.clipboard) {
      navigator.clipboard.writeText(text).then(function() {
        const original = btn.textContent;
        btn.textContent = "Copied";
        setTimeout(function() { btn.textContent = original; }, 1400);
      });
    }
  };

  // ---------- Initial ----------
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
