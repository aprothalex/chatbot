import os
import sympy as sp
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from pydantic import BaseModel, Field
app=FastAPI(title="ALEXi AI",version="2.0")
app.mount("/static",StaticFiles(directory="static"),name="static")
SYSTEM="""You are ALEXi AI. Be concise and high-information by default. Explain complex mathematics, physics and engineering step by step when needed. Define symbols, show equations, check units, state assumptions, and distinguish facts from hypotheses. Avoid filler and repetition."""
class Chat(BaseModel):
 messages:list[dict]=Field(min_length=1,max_length=16)
 mode:str="general"
class Math(BaseModel):
 expression:str=Field(min_length=1,max_length=500)
 operation:str="simplify"
 variable:str="x"
class Image(BaseModel):
 prompt:str=Field(min_length=3,max_length=1800)
 size:str="1024x1024"
@app.middleware("http")
async def headers(req,call):
 r=await call(req);r.headers["X-Content-Type-Options"]="nosniff";r.headers["X-Frame-Options"]="DENY";r.headers["Referrer-Policy"]="strict-origin-when-cross-origin";return r
@app.get("/")
async def home(): return FileResponse("static/index.html")
@app.get("/health")
async def health(): return {"status":"ok","app":"ALEXi AI","version":"2.0"}
@app.post("/api/chat")
async def chat(d:Chat):
 key=os.getenv("OPENAI_API_KEY")
 if not key: raise HTTPException(503,"Configure OPENAI_API_KEY in the hosting dashboard.")
 msgs=[{"role":m["role"],"content":m["content"][:6000]} for m in d.messages[-12:] if m.get("role") in ("user","assistant") and isinstance(m.get("content"),str)]
 if not msgs or msgs[-1]["role"]!="user": raise HTTPException(400,"Send a user message.")
 try:
  x=OpenAI(api_key=key).responses.create(model=os.getenv("OPENAI_MODEL","gpt-6-luna"),instructions=SYSTEM+(" Focus on science and engineering." if d.mode=="science" else ""),input=msgs,max_output_tokens=900)
  return {"reply":x.output_text}
 except Exception: raise HTTPException(502,"AI request failed. Check server API settings.")
@app.post("/api/math")
async def math(d:Math):
 try:
  e=sp.sympify(d.expression);v=sp.Symbol(d.variable)
  ops={"simplify":lambda:sp.simplify(e),"factor":lambda:sp.factor(e),"expand":lambda:sp.expand(e),"differentiate":lambda:sp.diff(e,v),"integrate":lambda:sp.integrate(e,v),"solve":lambda:sp.solve(e,v),"limit":lambda:sp.limit(e,v,0)}
  if d.operation not in ops: raise HTTPException(400,"Unsupported operation.")
  out=ops[d.operation]();return {"result":sp.sstr(out),"latex":sp.latex(out)}
 except HTTPException: raise
 except Exception: raise HTTPException(400,"Invalid expression. Use x**2 for powers and * for multiplication.")
@app.post("/api/image")
async def image(d:Image):
 key=os.getenv("OPENAI_API_KEY")
 if not key: raise HTTPException(503,"Configure OPENAI_API_KEY in the hosting dashboard.")
 try:
  out=OpenAI(api_key=key).images.generate(model=os.getenv("OPENAI_IMAGE_MODEL","gpt-image-2.6-sunburst"),prompt=d.prompt,size=d.size)
  return {"image":"data:image/png;base64,"+out.data[0].b64_json}
 except Exception: raise HTTPException(502,"Image generation failed. Check image model access and API billing.")
@app.post("/api/video")
async def video():
 raise HTTPException(503,"Video provider API adapter is not configured. ChatGPT-connected Higgsfield tools cannot automatically be used by a separately hosted app.")
