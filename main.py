import ast
import logging
import os
import sympy as sp
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

logger = logging.getLogger("uvicorn.error")

app = FastAPI(title="ALEXi AI", version="2.1")
app.mount("/static", StaticFiles(directory="static"), name="static")

SYSTEM = """You are ALEXi AI, a precise science, mathematics and engineering assistant.
Be concise by default. For difficult problems, show assumptions, define symbols,
derive equations step by step, check units and verify the result. Distinguish
established facts from hypotheses. Do not invent references or claim certainty
without evidence."""

class Chat(BaseModel):
    messages: list[dict] = Field(min_length=1, max_length=8)
    mode: str = "general"

class MathRequest(BaseModel):
    expression: str = Field(min_length=1, max_length=300)
    operation: str = "simplify"
    variable: str = Field(default="x", pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,15}$")

class ImageRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=1200)
    size: str = "1024x1024"

@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response

@app.get("/")
async def home():
    return FileResponse("static/index.html")

@app.get("/health")
async def health():
    return {"status": "ok", "app": "ALEXi AI", "version": "2.1"}

@app.post("/api/chat")
async def chat(data: Chat):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise HTTPException(503, "Add GEMINI_API_KEY in the hosting dashboard.")
    messages = []
    for item in data.messages[-6:]:
        role, content = item.get("role"), item.get("content")
        if role in ("user", "assistant") and isinstance(content, str):
            messages.append({"role": role, "content": content[:3000]})
    if not messages or messages[-1]["role"] != "user":
        raise HTTPException(400, "Send a user message.")
    contents = [
        {
            "role": "user" if item["role"] == "user" else "model",
            "parts": [{"text": item["content"]}],
        }
        for item in messages
    ]
    try:
        client = genai.Client(api_key=key)
        result = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM + (" Prioritize physics, mathematics and engineering." if data.mode == "science" else ""),
                max_output_tokens=650,
            ),
        )
        return {"reply": result.text or "No response returned."}
    except Exception:
        logger.exception("Gemini API request failed")
        raise HTTPException(502, "Gemini request failed. Check Render Logs.")

_ALLOWED_AST = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod,
    ast.USub, ast.UAdd, ast.Call, ast.Load,
)

@app.post("/api/math")
async def math(data: MathRequest):
    allowed_functions = {"sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
                         "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt,
                         "asin": sp.asin, "acos": sp.acos, "atan": sp.atan}
    try:
        tree = ast.parse(data.expression, mode="eval")
        for node in ast.walk(tree):
            if not isinstance(node, _ALLOWED_AST):
                raise ValueError("Unsupported expression")
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in allowed_functions or node.keywords:
                    raise ValueError("Unsupported function")
            if isinstance(node, ast.Name):
                allowed_names = {data.variable, "pi", "E"} | set(allowed_functions)
                if node.id not in allowed_names:
                    raise ValueError("Unsupported symbol")
        local_dict = dict(allowed_functions)
        local_dict.update({"pi": sp.pi, "E": sp.E, data.variable: sp.Symbol(data.variable)})
        expr = sp.sympify(data.expression, locals=local_dict, evaluate=True)
        var = sp.Symbol(data.variable)
        operations = {
            "simplify": lambda: sp.simplify(expr),
            "factor": lambda: sp.factor(expr),
            "expand": lambda: sp.expand(expr),
            "differentiate": lambda: sp.diff(expr, var),
            "integrate": lambda: sp.integrate(expr, var),
            "solve": lambda: sp.solve(expr, var),
            "limit": lambda: sp.limit(expr, var, 0),
        }
        if data.operation not in operations:
            raise HTTPException(400, "Unsupported operation.")
        answer = operations[data.operation]()
        return {"result": sp.sstr(answer), "latex": sp.latex(answer)}
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "Invalid expression. Use x**2 for powers and * for multiplication.")

@app.post("/api/image")
async def image(data: ImageRequest):
    raise HTTPException(503, "Image generation is not configured in this Gemini text-chat version.")

@app.post("/api/video")
async def video():
    raise HTTPException(503, "Video generation is not connected. A separate video-provider API and private server key are required.")
