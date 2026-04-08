"""
╔══════════════════════════════════════════════════════════════╗
║         AncientFutureEnv — Hackathon Edition                 ║
║   Ancient Mesopotamia → Futuristic Megacity  (RL + FastAPI)  ║
╠══════════════════════════════════════════════════════════════╣
║  INSTALL:  pip install fastapi uvicorn gymnasium numpy       ║
║  RUN:      python hackathon_app.py                           ║
║  OPEN:     http://localhost:8000                             ║
╚══════════════════════════════════════════════════════════════╝
"""

import uuid
from typing import Optional, Dict
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from dataclasses import dataclass, field
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import uvicorn


# ENVIRONMENT


MAX_STEPS      = 200
GRID_SIZE      = 8
MAX_POPULATION = 10_000
MAX_RESOURCE   = 500.0


class CellType:
    EMPTY      = 0
    RUIN       = 1
    SETTLEMENT = 2
    WORKSHOP   = 3
    ARCOLOGY   = 4
    SOLAR      = 5


@dataclass
class CityState:
    step:       int   = 0
    population: float = 500.0
    food:       float = 200.0
    energy:     float = 50.0
    knowledge:  float = 10.0
    heritage:   float = 100.0
    pollution:  float = 0.0
    stability:  float = 80.0
    era:        int   = 0
    grid:       list  = field(default_factory=lambda: None)

    def __post_init__(self):
        if self.grid is None:
            g = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int32)
            centre = GRID_SIZE // 2
            for dr in range(-1, 2):
                for dc in range(-1, 2):
                    g[centre + dr, centre + dc] = CellType.RUIN
            g[0, 0] = CellType.SETTLEMENT
            g[0, 7] = CellType.SETTLEMENT
            g[7, 0] = CellType.WORKSHOP
            g[7, 7] = CellType.SETTLEMENT
            self.grid = g.tolist()

    def grid_array(self):
        return np.array(self.grid, dtype=np.int32)


class AncientFutureEnv(gym.Env):
    ERA_THRESHOLDS = [0, 50, 150, 350, 700]
    ERA_NAMES      = ["Ancient", "Classical", "Industrial", "Digital", "Post-Human"]

    def __init__(self, seed: Optional[int] = None):
        super().__init__()
        self._np_random = np.random.default_rng(seed)
        self.observation_space = spaces.Box(np.zeros(10, dtype=np.float32), np.ones(10, dtype=np.float32))
        self.action_space      = spaces.Discrete(7)
        self._city: Optional[CityState] = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._np_random = np.random.default_rng(seed)
        self._city = CityState()
        return self._observe(), self.state()

    def step(self, action: int):
        assert self._city is not None
        action_reward = self._apply_action(action)
        self._tick()
        era_bonus = self._check_era()
        reward    = self._compute_reward() + action_reward + era_bonus
        self._city.step += 1
        terminated = (
            self._city.population <= 0 or self._city.food <= 0
            or self._city.step >= MAX_STEPS or self._city.era >= 4
        )
        return self._observe(), float(reward), terminated, False, self.state()

    def state(self) -> dict:
        c = self._city
        if c is None:
            return {}
        g = c.grid_array()
        return {
            "step": c.step, "era": self.ERA_NAMES[c.era], "era_index": c.era,
            "population": round(c.population, 1), "food": round(c.food, 1),
            "energy": round(c.energy, 1), "knowledge": round(c.knowledge, 1),
            "heritage": round(c.heritage, 1), "pollution": round(c.pollution, 1),
            "stability": round(c.stability, 1), "grid": g.tolist(),
            "cell_counts": {
                "empty": int(np.sum(g == 0)), "ruins": int(np.sum(g == 1)),
                "settlement": int(np.sum(g == 2)), "workshop": int(np.sum(g == 3)),
                "arcology": int(np.sum(g == 4)), "solar": int(np.sum(g == 5)),
            },
        }

    def _observe(self):
        c = self._city
        g = c.grid_array()
        return np.clip(np.array([
            c.step / MAX_STEPS, c.population / MAX_POPULATION,
            c.food / MAX_RESOURCE, c.energy / MAX_RESOURCE,
            c.knowledge / 700.0, c.heritage / 200.0,
            c.pollution / 200.0, c.stability / 100.0,
            c.era / 4.0, float(np.sum(g == 1)) / 64,
        ], dtype=np.float32), 0.0, 1.0)

    def _find_cells(self, t=None):
        g = self._city.grid_array()
        coords = np.where(g == t) if t is not None else np.where(g >= 0)
        return [(int(r), int(c)) for r, c in zip(*coords)]

    def _set_cell(self, r, c, t):
        self._city.grid[r][c] = t

    def _apply_action(self, action):
        c = self._city
        emp = self._find_cells(0)
        bonus = 0.0
        if action == 0 and emp:
            r, col = emp[int(self._np_random.integers(0, len(emp)))]
            self._set_cell(r, col, 2); c.population = min(c.population+30, MAX_POPULATION)
            c.stability = min(c.stability+2, 100); bonus = 0.3
        elif action == 1 and emp:
            r, col = emp[int(self._np_random.integers(0, len(emp)))]
            self._set_cell(r, col, 2); c.food = min(c.food+40, MAX_RESOURCE); bonus = 0.2
        elif action == 2 and emp and c.energy >= 10:
            r, col = emp[int(self._np_random.integers(0, len(emp)))]
            self._set_cell(r, col, 3); c.knowledge += 5
            c.pollution = min(c.pollution+8, 200); c.energy -= 10; bonus = 0.1
        elif action == 3 and c.energy >= 50 and c.knowledge >= 100:
            pool = [rc for rc in self._find_cells() if self._city.grid[rc[0]][rc[1]] != 1]
            if pool:
                r, col = pool[int(self._np_random.integers(0, len(pool)))]
                self._set_cell(r, col, 4); c.energy -= 50
                c.population = min(c.population+200, MAX_POPULATION)
                c.stability = min(c.stability+5, 100); bonus = 1.0
        elif action == 4 and emp:
            r, col = emp[int(self._np_random.integers(0, len(emp)))]
            self._set_cell(r, col, 5); c.energy = min(c.energy+30, MAX_RESOURCE); bonus = 0.4
        elif action == 5 and c.energy >= 5 and self._find_cells(1):
            c.heritage = min(c.heritage+15, 200); c.energy -= 5
            c.stability = min(c.stability+3, 100); bonus = 0.5
        elif action == 6:
            ne = [rc for rc in self._find_cells() if self._city.grid[rc[0]][rc[1]] != 0]
            if ne:
                r, col = ne[int(self._np_random.integers(0, len(ne)))]
                old = self._city.grid[r][col]; self._set_cell(r, col, 0)
                if old == 1:
                    c.heritage = max(c.heritage-25, 0); c.stability = max(c.stability-5, 0); bonus = -0.5
                else:
                    bonus = -0.1
        return bonus

    def _tick(self):
        c = self._city; g = c.grid_array()
        ns = int(np.sum(g == 2)); nw = int(np.sum(g == 3))
        na = int(np.sum(g == 4)); nso = int(np.sum(g == 5))
        c.food       = float(np.clip(c.food + ns*3 - c.population*.01, 0, MAX_RESOURCE))
        c.energy     = float(np.clip(c.energy + nso*5 + na*2 - nw*1.5, 0, MAX_RESOURCE))
        c.knowledge  = float(np.clip(c.knowledge + nw*1.5 + na*3 + c.knowledge*.005, 0, 1000))
        c.pollution  = float(np.clip(c.pollution - c.pollution*.02 + nso*.5, 0, 200))
        c.population = float(np.clip(c.population + max(0,(c.food/50)-(c.pollution/100))*.5, 0, MAX_POPULATION))
        c.stability  = float(np.clip(c.stability - c.pollution*.05 + c.heritage*.02, 0, 100))
        c.heritage   = float(np.clip(c.heritage - 0.1, 0, 200))

    def _check_era(self):
        c = self._city; bonus = 0.0
        for i, t in enumerate(self.ERA_THRESHOLDS):
            if c.knowledge >= t and c.era < i:
                c.era = i; bonus += 5.0
        return bonus

    def _compute_reward(self):
        c = self._city
        return (.30*(c.population/MAX_POPULATION) + .20*(c.heritage/200)
                + .20*(c.energy/MAX_RESOURCE) + .15*(c.stability/100)
                - .15*(c.pollution/200))



# FASTAPI

app = FastAPI(title="AncientFutureEnv", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

sessions: Dict[str, AncientFutureEnv] = {}


class StepRequest(BaseModel):
    action: int

class ResetRequest(BaseModel):
    seed: Optional[int] = None


@app.post("/env/reset")
def reset(body: ResetRequest):
    sid = str(uuid.uuid4())
    env = AncientFutureEnv(seed=body.seed)
    obs, info = env.reset(seed=body.seed)
    sessions[sid] = env
    return {"session_id": sid, "observation": obs.tolist(), "info": info}

@app.post("/env/{sid}/step")
def step(sid: str, body: StepRequest):
    env = _get(sid)
    if body.action not in range(7):
        raise HTTPException(400, "action must be 0-6")
    obs, reward, terminated, truncated, info = env.step(body.action)
    if terminated:
        del sessions[sid]
    return {"observation": obs.tolist(), "reward": round(reward, 4),
            "terminated": terminated, "truncated": truncated, "info": info}

@app.get("/env/{sid}/state")
def state(sid: str):
    return _get(sid).state()

@app.delete("/env/{sid}")
def close(sid: str):
    _get(sid); del sessions[sid]; return {"closed": sid}

@app.get("/sessions")
def list_sessions():
    return {"sessions": list(sessions.keys()), "count": len(sessions)}

@app.get("/health")
def health():
    return {"status": "ok", "active_sessions": len(sessions)}

def _get(sid):
    env = sessions.get(sid)
    if not env:
        raise HTTPException(404, f"Session '{sid}' not found")
    return env



# FRONTEND  


HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AncientFutureEnv — Hackathon</title>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#f5f5f2;--surface:#fff;--border:rgba(0,0,0,.09);--border2:rgba(0,0,0,.16);
  --text:#1a1a18;--muted:#6b6b67;--hint:#aaa;
  --blue-bg:#e6f1fb;--blue-t:#0c447c;
  --green-bg:#eaf3de;--green-t:#27500a;
  --amber-bg:#faeeda;--amber-t:#633806;
  --red-bg:#fcebeb;--red-t:#791f1f;
  --r:8px;--rl:12px;--font:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;--mono:"Cascadia Code","Fira Code",monospace
}
@media(prefers-color-scheme:dark){:root{
  --bg:#141412;--surface:#1e1e1c;--border:rgba(255,255,255,.09);--border2:rgba(255,255,255,.16);
  --text:#f0f0ec;--muted:#888;--hint:#555;
  --blue-bg:#0c2a45;--blue-t:#85b7eb;
  --green-bg:#173404;--green-t:#97c459;
  --amber-bg:#412402;--amber-t:#fac775;
  --red-bg:#2d1010;--red-t:#f09595
}}
body{font-family:var(--font);background:var(--bg);color:var(--text);font-size:14px;line-height:1.6;height:100vh;display:flex;flex-direction:column}
header{padding:.75rem 1.25rem;border-bottom:.5px solid var(--border);display:flex;align-items:center;gap:10px;flex-shrink:0}
header h1{font-size:16px;font-weight:500}
.pill{font-size:11px;font-weight:500;padding:3px 10px;border-radius:20px;background:var(--blue-bg);color:var(--blue-t)}
.pill.era1{background:var(--green-bg);color:var(--green-t)}
.pill.era2{background:var(--amber-bg);color:var(--amber-t)}
.pill.era3,.pill.era4{background:var(--red-bg);color:var(--red-t)}
.step-lbl{font-size:12px;color:var(--muted);margin-left:auto}
.body{display:grid;grid-template-columns:240px 1fr;flex:1;overflow:hidden}
.sidebar{border-right:.5px solid var(--border);padding:.875rem;overflow-y:auto;display:flex;flex-direction:column;gap:10px;background:var(--surface)}
.main{padding:.875rem;overflow-y:auto;display:flex;flex-direction:column;gap:10px}
.card{background:var(--surface);border:.5px solid var(--border);border-radius:var(--rl);padding:.875rem 1rem}
.ct{font-size:10px;font-weight:500;color:var(--muted);text-transform:uppercase;letter-spacing:.06em;margin-bottom:8px}
.metrics{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.metric{background:var(--bg);border-radius:var(--r);padding:8px 10px}
.metric .lbl{font-size:10px;color:var(--muted);margin-bottom:2px}
.metric .v{font-size:19px;font-weight:500}
.br{display:flex;align-items:center;gap:7px;margin-bottom:6px}
.bl{font-size:11px;color:var(--muted);width:62px;flex-shrink:0}
.bb{flex:1;height:6px;border-radius:3px;background:var(--bg);overflow:hidden}
.bf{height:100%;border-radius:3px;transition:width .45s}
.bv{font-size:11px;font-weight:500;min-width:28px;text-align:right}
.grid{display:grid;grid-template-columns:repeat(8,1fr);gap:2px}
.cell{border-radius:3px;display:flex;align-items:center;justify-content:center;font-size:12px;border:.5px solid var(--border);aspect-ratio:1;cursor:default;transition:background .35s}
.abtn{width:100%;display:flex;align-items:center;gap:8px;padding:6px 8px;border-radius:var(--r);border:.5px solid var(--border);background:var(--surface);color:var(--text);cursor:pointer;font-size:12px;text-align:left;transition:background .1s;font-family:var(--font)}
.abtn:hover{background:var(--bg)}.abtn:active{transform:scale(.98)}
.abtn .ic{font-size:13px;width:16px;text-align:center;flex-shrink:0}
.abtn .nm{flex:1;font-weight:500}.abtn .cs{font-size:10px;color:var(--muted)}
.btn{padding:6px 12px;border-radius:var(--r);border:.5px solid var(--border2);background:var(--surface);color:var(--text);cursor:pointer;font-size:12px;font-family:var(--font);transition:background .1s}
.btn:hover{background:var(--bg)}.btn.g{background:var(--green-bg);color:var(--green-t);border-color:var(--green-t)}
.btn.b{background:var(--blue-bg);color:var(--blue-t);border-color:var(--blue-t)}
.log{font-family:var(--mono);font-size:11px;color:var(--muted);height:120px;overflow-y:auto;line-height:1.85}
.log .gd{color:var(--green-t)}.log .bd{color:var(--red-t)}.log .er{color:var(--blue-t);font-weight:500}
.rstrip{display:flex;align-items:baseline;gap:10px;padding:8px 0 0}
.rstrip .rl{font-size:11px;color:var(--muted)}.rstrip .rv{font-size:22px;font-weight:500}
.leg{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
.li{display:flex;align-items:center;gap:4px;font-size:10px;color:var(--muted)}
.ld{width:10px;height:10px;border-radius:2px;flex-shrink:0}
.row{display:flex;gap:8px}
.sid{font-size:10px;color:var(--hint);font-family:var(--mono);word-break:break-all;margin-top:auto}
.api-box{background:var(--bg);border-radius:var(--r);padding:10px 12px;font-family:var(--mono);font-size:11px;color:var(--muted);margin-bottom:6px}
.api-box .m{color:var(--blue-t);font-weight:500}.api-box .u{color:var(--text)}
.tabs{display:flex;gap:4px;border-bottom:.5px solid var(--border);margin-bottom:10px}
.tab{padding:5px 12px;font-size:12px;cursor:pointer;color:var(--muted);border-bottom:2px solid transparent;margin-bottom:-.5px}
.tab.on{color:var(--text);font-weight:500;border-bottom-color:var(--text)}
input[type=text]{flex:1;padding:5px 9px;border-radius:var(--r);border:.5px solid var(--border2);background:var(--surface);color:var(--text);font-size:12px;font-family:var(--font)}
input[type=text]:focus{outline:none;border-color:var(--blue-t)}
.dot{width:7px;height:7px;border-radius:50%;display:inline-block;margin-right:5px}
.dot.on{background:#639922}.dot.off{background:#e24b4a}
</style>
</head>
<body>
<header>
  <h1>AncientFutureEnv</h1>
  <span class="pill" id="era-pill">—</span>
  <span class="step-lbl" id="step-lbl">not started</span>
</header>
<div class="body">
  <div class="sidebar">
    <div class="card">
      <div class="ct">API</div>
      <div style="display:flex;align-items:center;gap:6px;font-size:11px;color:var(--muted);margin-bottom:8px">
        <span class="dot off" id="dot"></span><span id="cstat">not connected</span>
      </div>
      <div style="display:flex;gap:5px">
        <input type="text" id="api-url" value="http://localhost:8000">
        <button class="btn b" onclick="connect()">Connect</button>
      </div>
    </div>
    <div class="card">
      <div class="ct">Session</div>
      <div class="row" style="margin-bottom:7px">
        <button class="btn g" style="flex:1" onclick="resetEnv()">New episode</button>
        <button class="btn" id="auto-btn" onclick="autoPlay()">Auto ▶</button>
      </div>
      <div class="sid" id="sid">—</div>
    </div>
    <div class="card" style="flex:1">
      <div class="ct">Actions</div>
      <div id="actions" style="display:flex;flex-direction:column;gap:4px"></div>
    </div>
  </div>
  <div class="main">
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px">
      <div class="card">
        <div class="ct">City grid</div>
        <div class="grid" id="grid"></div>
        <div class="leg" id="leg"></div>
      </div>
      <div style="display:flex;flex-direction:column;gap:8px">
        <div class="card">
          <div class="ct">Resources</div>
          <div class="metrics" id="metrics"></div>
        </div>
        <div class="card">
          <div class="ct">City health</div>
          <div id="bars"></div>
          <div class="rstrip">
            <span class="rl">Total reward</span>
            <span class="rv" id="total-r">—</span>
            <span class="rl">last step</span>
            <span class="rv" style="font-size:16px" id="last-r">—</span>
          </div>
        </div>
      </div>
    </div>
    <div class="card" style="flex:1">
      <div class="tabs">
        <div class="tab on" onclick="tab('log',this)">Step log</div>
        <div class="tab" onclick="tab('api',this)">API explorer</div>
      </div>
      <div id="t-log"><div class="log" id="log"></div></div>
      <div id="t-api" style="display:none"><div id="api-ex"></div></div>
    </div>
  </div>
</div>
<script>
const CC=["#c8b89a","#e8a87c","#7db87d","#c97a3a","#6ea8d8","#f5c842"];
const CI=["·","𓂀","⌂","⚙","▲","☼"];
const CL=["Empty","Ruin","Settlement","Workshop","Arcology","Solar"];
const ACTS=[
  {l:"Build settlement",i:"⌂",c:"free"},
  {l:"Build farm",i:"≈",c:"free"},
  {l:"Build workshop",i:"⚙",c:"10 energy"},
  {l:"Build arcology",i:"▲",c:"50e + 100k"},
  {l:"Build solar",i:"☼",c:"free"},
  {l:"Preserve ruins",i:"𓂀",c:"5 energy"},
  {l:"Demolish",i:"✕",c:"risk"},
];
const ERAS=["Ancient","Classical","Industrial","Digital","Post-Human"];
let base="http://localhost:8000",sid=null,connected=false,totalR=0,autoT=null;

function tab(name,el){
  document.querySelectorAll(".tab").forEach(t=>t.classList.remove("on"));
  el.classList.add("on");
  document.getElementById("t-log").style.display=name==="log"?"":"none";
  document.getElementById("t-api").style.display=name==="api"?"":"none";
  if(name==="api")renderAPI();
}

async function connect(){
  base=document.getElementById("api-url").value.replace(/\/$/,"");
  try{
    const r=await fetch(`${base}/health`);
    if(r.ok){
      connected=true;
      document.getElementById("dot").className="dot on";
      document.getElementById("cstat").textContent="connected";
      log("Connected to "+base,"er");
      renderActions();renderLeg();renderEmptyGrid();
    }
  }catch(e){log("Cannot reach "+base+" — is the server running?","bd");}
}

async function resetEnv(){
  if(!connected){log("Connect first","bd");return;}
  if(autoT){clearInterval(autoT);autoT=null;document.getElementById("auto-btn").textContent="Auto ▶";}
  try{
    const r=await fetch(`${base}/env/reset`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({seed:null})});
    const d=await r.json();
    sid=d.session_id;totalR=0;
    document.getElementById("sid").textContent=sid.slice(0,8)+"...";
    document.getElementById("total-r").textContent="0.00";
    document.getElementById("last-r").textContent="—";
    document.getElementById("log").innerHTML="";
    log("Episode started","er");
    render(d.info);
  }catch(e){log("reset failed: "+e.message,"bd");}
}

async function step(action){
  if(!sid){log("Start an episode first","bd");return;}
  try{
    const r=await fetch(`${base}/env/${sid}/step`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({action})});
    if(r.status===404){log("Session ended","er");sid=null;return;}
    const d=await r.json();
    totalR+=d.reward;
    document.getElementById("total-r").textContent=totalR.toFixed(2);
    document.getElementById("last-r").textContent=(d.reward>=0?"+":"")+d.reward.toFixed(2);
    log(`[${d.info.step}] ${ACTS[action].i} ${ACTS[action].l} | r=${d.reward.toFixed(3)} | ${d.info.era}`,
        d.reward>0.6?"gd":d.reward<0?"bd":"");
    render(d.info);
    if(d.terminated){sid=null;if(autoT){clearInterval(autoT);autoT=null;document.getElementById("auto-btn").textContent="Auto ▶";}log("Episode ended — "+d.info.era,"er");}
  }catch(e){log("step failed: "+e.message,"bd");}
}

function autoPlay(){
  if(autoT){clearInterval(autoT);autoT=null;document.getElementById("auto-btn").textContent="Auto ▶";return;}
  if(!sid){resetEnv().then(()=>startAuto());return;}
  startAuto();
}
function startAuto(){
  document.getElementById("auto-btn").textContent="Stop ◼";
  autoT=setInterval(()=>{
    if(!sid){clearInterval(autoT);autoT=null;document.getElementById("auto-btn").textContent="Auto ▶";return;}
    step(Math.floor(Math.random()*7));
  },380);
}

function render(info){
  const era=ERAS[info.era_index]||info.era;
  const pill=document.getElementById("era-pill");
  pill.textContent=era;
  pill.className="pill"+(info.era_index>0?" era"+info.era_index:"");
  document.getElementById("step-lbl").textContent=`step ${info.step} / 200`;
  document.getElementById("metrics").innerHTML=[
    {l:"Population",v:Math.round(info.population).toLocaleString()},
    {l:"Food",v:Math.round(info.food)},
    {l:"Energy",v:Math.round(info.energy)},
    {l:"Knowledge",v:Math.round(info.knowledge)},
  ].map(m=>`<div class="metric"><div class="lbl">${m.l}</div><div class="v">${m.v}</div></div>`).join("");
  document.getElementById("bars").innerHTML=[
    {l:"Heritage",v:info.heritage,mx:200,col:"#e8a87c"},
    {l:"Stability",v:info.stability,mx:100,col:"#7db87d"},
    {l:"Pollution",v:info.pollution,mx:200,col:"#e07070"},
  ].map(b=>{const p=Math.min(100,Math.round(b.v/b.mx*100));
    return`<div class="br"><span class="bl">${b.l}</span><div class="bb"><div class="bf" style="width:${p}%;background:${b.col}"></div></div><span class="bv">${Math.round(b.v)}</span></div>`;
  }).join("");
  if(info.grid){
    document.getElementById("grid").innerHTML=info.grid.map(row=>
      row.map(v=>`<div class="cell" style="background:${CC[v]}" title="${CL[v]}">${CI[v]}</div>`).join("")
    ).join("");
  }
}

function renderEmptyGrid(){
  document.getElementById("grid").innerHTML=Array(64).fill(0).map(()=>`<div class="cell" style="background:${CC[0]}">${CI[0]}</div>`).join("");
}
function renderActions(){
  document.getElementById("actions").innerHTML=ACTS.map((a,i)=>
    `<button class="abtn" onclick="step(${i})"><span class="ic">${a.i}</span><span class="nm">${a.l}</span><span class="cs">${a.c}</span></button>`
  ).join("");
}
function renderLeg(){
  document.getElementById("leg").innerHTML=CL.map((l,i)=>
    `<div class="li"><div class="ld" style="background:${CC[i]}"></div>${l}</div>`
  ).join("");
}
function renderAPI(){
  const s=sid||"{session_id}";
  document.getElementById("api-ex").innerHTML=[
    {m:"POST",u:"/env/reset",b:'{"seed":null}',d:"Start new episode"},
    {m:"POST",u:`/env/${s}/step`,b:'{"action":4}',d:"Build solar (action 4)"},
    {m:"GET", u:`/env/${s}/state`,b:null,d:"Peek at state"},
    {m:"DELETE",u:`/env/${s}`,b:null,d:"Close session"},
    {m:"GET", u:"/sessions",b:null,d:"List active sessions"},
    {m:"GET", u:"/health",b:null,d:"Health check"},
  ].map(c=>`<div class="api-box"><span class="m">${c.m}</span> <span class="u">${base}${c.u}</span>
    ${c.b?`<br><span style="color:var(--hint)">body: ${c.b}</span>`:""}
    <br><span style="color:var(--hint)"># ${c.d}</span></div>`).join("");
}
function log(txt,cls=""){
  const el=document.getElementById("log");
  const d=document.createElement("div");
  if(cls)d.className=cls;
  d.textContent=txt;el.appendChild(d);el.scrollTop=el.scrollHeight;
}
log("Enter API URL and click Connect");
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def frontend():
    return HTML



# ENTRY POINT


if __name__ == "__main__":
    print("\n" + "="*60)
    print("  AncientFutureEnv — Hackathon Edition")
    print("="*60)
    print("  Frontend  →  http://localhost:8000")
    print("  API docs  →  http://localhost:8000/docs")
    print("="*60 + "\n")
    uvicorn.run("hackathon_app:app", host="0.0.0.0", port=8000, reload=False)
