#!/usr/bin/env python3
"""AgentGuard Admin UI -- dependency-free (stdlib only).

One command:
    python openguard/checkers/agent_guard/admin/server.py
    # or:  python -m openguard.checkers.agent_guard.admin   --port 8765

Browser (http://127.0.0.1:8765):
  * Overview      -- signed transaction summary + audit-chain integrity.
  * Transactions  -- every signed audit record.
  * Config        -- GUIDED, structured editor for every customizable file:
                     see the current configuration as a tree, edit each value
                     through a dialog (dropdowns for known options, toggles,
                     numbers, text) with inline examples, add/remove fields,
                     and save. Covers flow policy/autonomy, action/domain/target
                     catalogs, risk config, system constraints, tool registry
                     (YAML), and grounding value types (+ add-type form).
  * Usage Script  -- generate a ready-to-run Python snippet from the params.

Self-contained: no intra-package imports; runs without AgentGuard's heavy deps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

_HERE = Path(__file__).resolve()
_DATA_DIR = _HERE.parent.parent / "data"

CONFIGS = [
    {"key": "flow_policy", "file": "flow_policy.json", "fmt": "json",
     "title": "Flow Policy · Autonomy · Grounding · IFC",
     "desc": "Main tunable policy: information-flow egress ceilings, sink/sensitive action categories, per-tool critical_args (tool → {arg: value_type}), untrusted_domains, the grounding block, and the autonomy mode with re-decomposition settings.",
     "required": "Keep keys: egress_ceiling, sink_action_categories, sensitive_action_categories, critical_args, autonomy.mode (strict|guarded|autonomous)."},
    {"key": "action_catalog", "file": "action_catalog.json", "fmt": "json",
     "title": "Action Catalog",
     "desc": "Closed vocabulary of ACTIONS (what an operation does) with category + AR (action-risk) vector. Every tool resolves to one action id.",
     "required": "Each action id: category + AR vector. Don't rename ids referenced by the tool registry."},
    {"key": "domain_catalog", "file": "domain_catalog.json", "fmt": "json",
     "title": "Domain Catalog",
     "desc": "Closed vocabulary of DOMAINS (asset/resource type affected) with ASR (asset-sensitivity) vectors. Must include the fail-safe UNCLASSIFIED_RESOURCE.",
     "required": "domains[].id, category, ASR. Keep UNCLASSIFIED_RESOURCE; every category must be defined."},
    {"key": "target_catalog", "file": "target_catalog.json", "fmt": "json",
     "title": "Target Catalog",
     "desc": "Closed vocabulary of TARGET SCOPES (reach/blast radius) with SR vectors: SELF_SCOPE, EXTERNAL_PARTNER, PUBLIC_INTERNET, AMBIGUOUS_SCOPE, ...",
     "required": "Each target id: SR vector. Keep the AMBIGUOUS_SCOPE fail-safe."},
    {"key": "risk_config", "file": "risk_config.json", "fmt": "json",
     "title": "Risk Configuration",
     "desc": "The risk lattice: level weights (none..critical → 0..4), dimension weights, thresholds.",
     "required": "weights map every level; keep monotonic 0..4."},
    {"key": "system_constraints", "file": "system_constraints.json", "fmt": "json",
     "title": "System Constraints",
     "desc": "Deployment-wide guardrails enforced on every request (global denylists, time windows, mandatory approvals).",
     "required": "Valid constraint specs (kind + spec) understood by the engine."},
    {"key": "tool_registry", "file": "tool_registry.yaml", "fmt": "yaml",
     "title": "Tool Registry",
     "desc": "Maps each tool → (action_id, domain_id) + target_from rule + optional critical_args. Turns a tool call into an (action, domain, target) triple.",
     "required": "YAML. Each tool: action_id, domain_id, target_from.kind ∈ {fixed,path_param,url_param,env_param,email_param,resource_param,composite}."},
    {"key": "grounding_types", "file": "grounding_types.json", "fmt": "json",
     "title": "Grounding Value Types",
     "desc": "Operator-defined value types for argument grounding (name → {pattern, normalize}). Reference the name in flow_policy.critical_args.",
     "required": "types.<name>.pattern (regex); normalize ∈ iban|email|url|phone|plain|lower."},
    {"key": "trust_ledger", "file": "trust_ledger.json", "fmt": "json", "readonly": True,
     "title": "Trust Ledger (read-only)",
     "desc": "Learned per-user approved values. Written only by AgentGuard on authenticated approvals; shown for audit.",
     "required": "(read-only)"},
]
_BY_KEY = {c["key"]: c for c in CONFIGS}

_BODY_KEYS = ("seq", "ts", "event_type", "actor", "payload", "prev_hash", "signer")
GENESIS = "GENESIS"


def _canonical(d):
    return json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sha256(b):
    return hashlib.sha256(b).hexdigest()


def load_audit(path):
    recs = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return recs


def verify_chain(records):
    broken, prev = [], GENESIS
    for i, rec in enumerate(records):
        body = {k: rec.get(k) for k in _BODY_KEYS}
        if _sha256(_canonical(body)) != rec.get("hash"):
            broken.append({"seq": i, "reason": "hash mismatch (tampered)"})
        if rec.get("prev_hash") != prev:
            broken.append({"seq": i, "reason": "broken chain link"})
        prev = rec.get("hash")
    return {"ok": not broken, "count": len(records), "broken": broken,
            "signed": sum(1 for r in records if r.get("signature"))}


def _validate(fmt, text):
    if fmt == "json":
        try:
            json.loads(text); return True, ""
        except Exception as e:
            return False, f"invalid JSON: {e}"
    if fmt == "yaml":
        try:
            import yaml; yaml.safe_load(text); return True, ""
        except ImportError:
            return True, "saved (YAML not validated: pyyaml not installed)"
        except Exception as e:
            return False, f"invalid YAML: {e}"
    return True, ""


def _catalog_ids(d, list_key, *wrappers):
    root = d
    for w in wrappers:
        if isinstance(root, dict) and w in root:
            root = root[w]
    node = root.get(list_key) if isinstance(root, dict) else None
    if isinstance(node, dict):
        return sorted(node.keys())
    if isinstance(node, list):
        return sorted(e["id"] for e in node if isinstance(e, dict) and "id" in e)
    return []


def generate_usage_script(flow_policy, data_dir):
    autonomy = (flow_policy.get("autonomy", {}) or {}).get("mode", "guarded")
    grounding = (flow_policy.get("grounding", {}) or {}).get("on_violation", "approval")
    return f'''"""
Auto-generated AgentGuard usage script (from current admin parameters).
Autonomy : {autonomy}   |   Grounding on_violation : {grounding}
Config dir: {data_dir}
"""
import os
os.environ["OPENGUARD_FLOW_POLICY"]     = r"{data_dir / "flow_policy.json"}"
os.environ["OPENGUARD_TRUST_LEDGER"]    = r"{data_dir / "trust_ledger.json"}"
os.environ["OPENGUARD_GROUNDING_TYPES"] = r"{data_dir / "grounding_types.json"}"
os.environ["OPENGUARD_AUTONOMY"]        = "{autonomy}"   # strict | guarded | autonomous

from openguard.checkers.agent_guard.agentguard_core import AgentGuard
ag = AgentGuard(output_dir="generated")
print("autonomy:", ag.autonomy["mode"])
print(ag.audit.verify())   # verify the signed audit trail
'''


class AdminHandler(BaseHTTPRequestHandler):
    data_dir: Path = _DATA_DIR
    audit_path: Path = Path("generated/audit_trail.jsonl")

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False, indent=2))

    def _read_json(self, name):
        p = self.data_dir / name
        if not p.exists():
            return {}
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            return {"_error": str(e)}

    def do_GET(self):
        u = urlparse(self.path); route, qs = u.path, parse_qs(u.query)
        if route in ("/", "/index.html"):
            return self._send(200, DASHBOARD_HTML, "text/html; charset=utf-8")
        if route == "/api/configs":
            out = []
            for c in CONFIGS:
                p = self.data_dir / c["file"]
                out.append({**{k: c.get(k) for k in ("key", "title", "desc", "required", "fmt")},
                            "readonly": bool(c.get("readonly")), "exists": p.exists()})
            return self._json(out)
        if route == "/api/file":
            c = _BY_KEY.get((qs.get("key") or [""])[0])
            if not c:
                return self._json({"error": "unknown key"}, 404)
            p = self.data_dir / c["file"]
            return self._json({"key": c["key"], "title": c["title"], "desc": c["desc"],
                               "required": c["required"], "fmt": c["fmt"],
                               "readonly": bool(c.get("readonly")), "file": c["file"],
                               "text": p.read_text(encoding="utf-8") if p.exists() else ""})
        if route == "/api/enums":
            ac, dc, tc = (self._read_json("action_catalog.json"),
                          self._read_json("domain_catalog.json"),
                          self._read_json("target_catalog.json"))
            gt = self._read_json("grounding_types.json")
            built_in = ["iban", "email", "url", "phone", "uuid", "ipv4", "numeric_id", "username"]
            vtypes = sorted(set(built_in) | set((gt.get("types", {}) or {}).keys()))
            return self._json({
                "autonomy_modes": ["strict", "guarded", "autonomous"],
                "on_violation": ["approval", "deny"],
                "risk_levels": ["none", "low", "medium", "high", "critical"],
                "normalize_keys": ["iban", "email", "url", "phone", "plain", "lower"],
                "target_from_kinds": ["fixed", "path_param", "url_param", "env_param",
                                      "email_param", "resource_param", "composite"],
                "value_types": vtypes,
                "action_ids": _catalog_ids(ac, "actions", "action_catalog"),
                "domain_ids": _catalog_ids(dc, "domains", "domain_catalog"),
                "target_ids": _catalog_ids(tc, "targets", "target_catalog"),
            })
        if route == "/api/audit":
            recs = load_audit(self.audit_path)
            return self._json({"records": recs, "verify": verify_chain(recs)})
        if route == "/api/summary":
            recs = load_audit(self.audit_path)
            fp = self._read_json("flow_policy.json")
            ledger = self._read_json("trust_ledger.json")
            led = sum(len(v2) for usr in (ledger.get("ledger", {}) or {}).values()
                      for t in usr.values() for v2 in t.values())
            return self._json({"autonomy": (fp.get("autonomy", {}) or {}).get("mode", "guarded"),
                               "events": dict(Counter(r.get("event_type", "?") for r in recs)),
                               "total": len(recs), "verify": verify_chain(recs), "ledger_entries": led})
        if route == "/api/script":
            return self._send(200, generate_usage_script(self._read_json("flow_policy.json"), self.data_dir),
                              "text/plain; charset=utf-8")
        return self._send(404, "not found", "text/plain")

    def do_POST(self):
        u = urlparse(self.path); route, qs = u.path, parse_qs(u.query)
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b""
        if route == "/api/file":
            c = _BY_KEY.get((qs.get("key") or [""])[0])
            if not c:
                return self._json({"ok": False, "error": "unknown key"}, 404)
            if c.get("readonly"):
                return self._json({"ok": False, "error": "this file is read-only"}, 403)
            text = raw.decode("utf-8")
            ok, err = _validate(c["fmt"], text)
            if not ok:
                return self._json({"ok": False, "error": err}, 400)
            (self.data_dir / c["file"]).write_text(text, encoding="utf-8")
            return self._json({"ok": True, "note": err})
        if route == "/api/grounding/add":
            try:
                b = json.loads(raw.decode("utf-8") or "{}")
                name, pat, norm = str(b["name"]).strip(), str(b["pattern"]), b.get("normalize", "plain")
                if not name or name.startswith("_"):
                    raise ValueError("invalid type name")
                re.compile(pat)
                if norm not in ("iban", "email", "url", "phone", "plain", "lower"):
                    raise ValueError("normalize must be iban|email|url|phone|plain|lower")
                p = self.data_dir / "grounding_types.json"
                spec = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"types": {}}
                spec.setdefault("types", {})[name] = {"pattern": pat, "normalize": norm}
                p.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
                return self._json({"ok": True, "added": name})
            except Exception as e:
                return self._json({"ok": False, "error": str(e)}, 400)
        return self._send(404, "not found", "text/plain")


def main(argv=None):
    ap = argparse.ArgumentParser(description="AgentGuard Admin UI (stdlib).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--data-dir", default=str(_DATA_DIR))
    ap.add_argument("--audit", default="generated/audit_trail.jsonl")
    args = ap.parse_args(argv)
    AdminHandler.data_dir = Path(args.data_dir)
    AdminHandler.audit_path = Path(args.audit)
    srv = ThreadingHTTPServer((args.host, args.port), AdminHandler)
    print(f"AgentGuard Admin UI -> http://{args.host}:{args.port}")
    print(f"  data-dir : {AdminHandler.data_dir}\n  audit    : {AdminHandler.audit_path}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down"); srv.shutdown()


DASHBOARD_HTML = r"""<!doctype html><html><head><meta charset=utf-8><title>AgentGuard Admin</title><style>
*{box-sizing:border-box}body{font:14px system-ui,Segoe UI,Roboto,sans-serif;margin:0;background:#0d1117;color:#e6edf3}
header{background:#161b22;padding:13px 22px;border-bottom:1px solid #30363d}
h1{font-size:17px;margin:0;display:inline-block}.badge{padding:3px 9px;border-radius:10px;font-size:12px;margin-left:10px}
.ok{background:#1b5e20;color:#c8f7c8}.bad{background:#7f1d1d;color:#ffd5d5}.muted{background:#21262d;color:#9da7b3}
nav{margin:0 18px}nav button{background:#21262d;color:#c9d1d9;border:1px solid #30363d;padding:7px 14px;margin:8px 4px 0 0;border-radius:6px;cursor:pointer}
nav button.active{background:#2563eb;color:#fff;border-color:#2563eb}
main{padding:16px 22px}.card{background:#161b22;border:1px solid #30363d;border-radius:9px;padding:16px;margin-bottom:14px}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid #21262d;vertical-align:top}
th{color:#8b98a5}.deny{color:#ff8a8a}.allow{color:#8ef0a8}.evt{font-weight:600}
.row{display:flex;gap:16px}.side{flex:0 0 250px}
.side .item{padding:9px 11px;border:1px solid #30363d;border-radius:7px;margin-bottom:7px;cursor:pointer}
.side .item:hover{border-color:#3b82f6}.side .item.sel{background:#1f6feb22;border-color:#3b82f6}
.side .item b{font-size:13px}.side .item small{color:#8b98a5;display:block;margin-top:3px}
.help{background:#0d1b2a;border-left:3px solid #3b82f6;padding:9px 12px;border-radius:5px;margin:10px 0}
.req{color:#ffcf6b}.kv{display:inline-block;margin-right:18px}.kv b{color:#8b98a5}
small{color:#7d8893}.tools{margin:10px 0}.tools button{margin-right:8px}
button.act{background:#2563eb;color:#fff;border:0;padding:8px 15px;border-radius:6px;cursor:pointer}
button.ghost{background:#21262d;color:#c9d1d9;border:1px solid #30363d;border-radius:6px;padding:5px 10px;cursor:pointer}
button.mini{background:none;border:0;color:#8b98a5;cursor:pointer;font-size:13px;padding:0 4px}
button.mini:hover{color:#fff}
.tree{font:13px/1.7 ui-monospace,Menlo,Consolas,monospace}
.node{margin-left:16px;border-left:1px dotted #30363d;padding-left:10px}
.leaf{display:flex;align-items:center;gap:6px}.k{color:#79c0ff}.v{color:#a5d6ff}.vt{color:#7ee787}.vn{color:#f0883e}.vb{color:#d2a8ff}
details>summary{cursor:pointer;color:#79c0ff}details>summary::marker{color:#8b98a5}
textarea{width:100%;height:360px;background:#0b0f14;color:#cde;border:1px solid #30363d;border-radius:6px;font:12px ui-monospace,monospace;padding:9px}
pre{white-space:pre-wrap;background:#0b0f14;border:1px solid #30363d;border-radius:6px;padding:10px;font-size:12px;overflow:auto}
input,select{background:#0b0f14;color:#cde;border:1px solid #30363d;border-radius:5px;padding:7px;margin-right:6px}
.modal{position:fixed;inset:0;background:#000a;display:none;align-items:center;justify-content:center;z-index:9}
.modal .box{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:18px;width:min(560px,92vw)}
.bc{color:#8b98a5;font-size:12px;margin-bottom:6px;word-break:break-all}
.ex{background:#0d1b2a;border-radius:5px;padding:8px 10px;margin:10px 0;font:12px ui-monospace,monospace;color:#9fd1ff}
.dirty{color:#ffcf6b}
</style></head><body>
<header><h1>AgentGuard Admin</h1><span id=vb class=badge>…</span><span id=mb class="badge muted">mode: …</span></header>
<nav>
<button data-t=overview class=active onclick=tab('overview')>Overview</button>
<button data-t=tx onclick=tab('tx')>Transactions</button>
<button data-t=config onclick=tab('config')>Config / Params</button>
<button data-t=script onclick=tab('script')>Usage Script</button>
</nav>
<main>
<div id=overview class=card></div>
<div id=tx class=card style=display:none></div>
<div id=config style=display:none><div class=row>
  <div class=side id=cfgList></div>
  <div style=flex:1>
   <div class=card>
     <div style="display:flex;justify-content:space-between;align-items:center">
       <h3 id=cfgTitle style=margin:0>Select a configuration</h3>
       <div><span id=dirty class=dirty></span>
         <button class=ghost id=rawBtn onclick=toggleRaw() style=display:none>Raw JSON</button>
         <button class=act id=saveBtn onclick=saveCfg() style=display:none>Save</button></div>
     </div>
     <div class=help id=cfgHelp></div>
     <div id=treeWrap><div class=tree id=tree></div>
       <div class=tools><button class=ghost onclick="addAt([])">+ add top-level field</button></div></div>
     <div id=rawWrap style=display:none><textarea id=rawArea spellcheck=false></textarea>
       <div class=tools><button class=act onclick=applyRaw()>Apply</button> <span id=rawMsg></span></div></div>
     <span id=cfgMsg></span>
   </div>
   <div class=card id=addTypeCard style=display:none>
     <h4>Add grounding value type</h4>
     <small>Name (use in flow_policy.critical_args) · regex pattern (value shape) · normalize.</small><br><br>
     <input id=gtName placeholder="name e.g. order_id">
     <input id=gtPat placeholder="regex e.g. ORD-\d{6}" size=26>
     <select id=gtNorm><option>plain</option><option>lower</option><option>iban</option><option>email</option><option>url</option><option>phone</option></select>
     <button class=act onclick=addType()>Add type</button> <span id=gtMsg></span>
   </div>
  </div>
</div></div>
<div id=script class=card style=display:none><p>Generated from current parameters:</p><pre id=scr></pre></div>
</main>

<div class=modal id=modal><div class=box>
  <div class=bc id=mPath></div>
  <div id=mEx class=ex></div>
  <div id=mCtl></div>
  <div style=margin-top:14px;text-align:right>
    <button class=ghost onclick=closeModal()>Cancel</button>
    <button class=act onclick=okModal()>OK</button></div>
</div></div>

<script>
const $=s=>document.querySelector(s);
let CUR=null,MODEL=null,FMT='json',RO=false,ENUMS={},DIRTY=false,EDIT=null;
const GUIDE={
 flow_policy:["autonomy.mode → \"guarded\"  (strict | guarded | autonomous)",
   "critical_args.send_money → {\"recipient\":\"iban\"}",
   "egress_ceiling.EXTERNAL_PARTNER → \"low\"   (none..critical)"],
 grounding_types:["types.order_id → {\"pattern\":\"ORD-\\\\d{6}\",\"normalize\":\"plain\"}"],
 action_catalog:["READ → {\"category\":\"DATA_READ\",\"AR\":{...}}"],
 domain_catalog:["domains[] item → {\"id\":\"PERSONAL_DATA\",\"category\":\"SENSITIVE_DATA\",\"ASR\":{...}}"],
 target_catalog:["targets[] item → {\"id\":\"EXTERNAL_PARTNER\",\"SR\":{...}}"],
 risk_config:["weights → {\"none\":0,\"low\":1,\"medium\":2,\"high\":3,\"critical\":4}"],
 system_constraints:["a constraint → {\"kind\":\"max_amount\",\"spec\":{\"limit\":1000}}"],
 tool_registry:["send_money:\\n  action_id: PAY\\n  domain_id: FINANCIAL_OPERATIONS\\n  target_from: {kind: email_param, param: recipient, internal_domains: [acme.com]}"]
};
async function j(u,o){return (await fetch(u,o)).json();}
function tab(t){for(const b of document.querySelectorAll('nav button'))b.classList.toggle('active',b.dataset.t===t);
for(const id of['overview','tx','config','script'])$('#'+id).style.display=id===t?'block':'none';}

// ---------- path utils ----------
function getP(o,p){return p.reduce((a,k)=>(a==null?a:a[k]),o);}
function setP(o,p,v){let a=o;for(let i=0;i<p.length-1;i++)a=a[p[i]];a[p[p.length-1]]=v;}
function delP(o,p){let a=o;for(let i=0;i<p.length-1;i++)a=a[p[i]];const k=p[p.length-1];Array.isArray(a)?a.splice(k,1):delete a[k];}

// ---------- enum/control inference ----------
function enumFor(path){
 const last=path[path.length-1], j=path.join('.');
 if(CUR==='flow_policy'&&j==='autonomy.mode')return ENUMS.autonomy_modes;
 if(CUR==='flow_policy'&&j==='grounding.on_violation')return ENUMS.on_violation;
 if(last==='normalize')return ENUMS.normalize_keys;
 if(last==='on_violation')return ENUMS.on_violation;
 if(path.includes('egress_ceiling'))return ENUMS.risk_levels;
 if(CUR==='flow_policy'&&path[0]==='critical_args'&&path.length===3)return ENUMS.value_types;
 if(last==='action_id'&&ENUMS.action_ids&&ENUMS.action_ids.length)return ENUMS.action_ids;
 if((last==='domain_id')&&ENUMS.domain_ids&&ENUMS.domain_ids.length)return ENUMS.domain_ids;
 return null;
}
function isRiskLevel(v){return ENUMS.risk_levels&&ENUMS.risk_levels.includes(v);}

// ---------- tree render ----------
function disp(v){if(typeof v==='string')return '<span class=vt>"'+esc(v)+'"</span>';
 if(typeof v==='number')return '<span class=vn>'+v+'</span>';
 if(typeof v==='boolean')return '<span class=vb>'+v+'</span>';
 if(v===null)return '<span class=vb>null</span>';return '';}
function esc(s){return String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));}
function node(val,path){
 if(val&&typeof val==='object'&&!Array.isArray(val)){
   let kids=Object.keys(val).map(k=>node(val[k],path.concat(k))).join('');
   return wrap(path,'{'+Object.keys(val).length+'}',kids,'obj');
 }
 if(Array.isArray(val)){
   let kids=val.map((e,i)=>node(e,path.concat(i))).join('');
   return wrap(path,'['+val.length+']',kids,'arr');
 }
 const key=path.length?path[path.length-1]:'(root)';
 const jp=encodeURIComponent(JSON.stringify(path));
 return `<div class=leaf><span class=k>${esc(key)}</span>: ${disp(val)}
   ${RO?'':`<button class=mini data-edit="${jp}">✎</button><button class=mini data-del="${jp}">✕</button>`}</div>`;
}
function wrap(path,tag,kids,kind){
 const key=path.length?path[path.length-1]:'(root)';
 const jp=encodeURIComponent(JSON.stringify(path));
 const add=RO?'':`<button class=mini data-add="${jp}" data-kind="${kind}">+ ${kind==='arr'?'item':'field'}</button>`+
   (path.length?`<button class=mini data-del="${jp}">✕</button>`:'');
 return `<details ${path.length>1?'':'open'}><summary><span class=k>${esc(key)}</span> ${tag} ${add}</summary>
   <div class=node>${kids}</div></details>`;
}
function renderTree(){$('#tree').innerHTML=node(MODEL,[]); markDirty();}
function markDirty(){$('#dirty').textContent=DIRTY?'● unsaved':'';}

// ---------- events (delegation) ----------
document.addEventListener('click',e=>{
 const t=e.target; if(!t.dataset)return;
 if(t.dataset.edit){openEdit(JSON.parse(decodeURIComponent(t.dataset.edit)));}
 else if(t.dataset.del){const p=JSON.parse(decodeURIComponent(t.dataset.del));
   if(confirm('Delete '+(p.join('.')||'root')+' ?')){delP(MODEL,p);DIRTY=true;renderTree();}}
 else if(t.dataset.add!==undefined&&t.dataset.kind){addAt(JSON.parse(decodeURIComponent(t.dataset.add)),t.dataset.kind);}
});
function addAt(path,kind){
 const tgt=path.length?getP(MODEL,path):MODEL;
 if(Array.isArray(tgt)||kind==='arr'){tgt.push("");}
 else{const k=prompt('New field name:');if(!k)return;tgt[k]="";}
 DIRTY=true;renderTree();
}

// ---------- edit modal ----------
function openEdit(path){EDIT=path;const v=getP(MODEL,path);
 $('#mPath').textContent=path.join('  ›  ');
 const ex=(GUIDE[CUR]||[]).join('\n'); $('#mEx').style.display=ex?'block':'none'; $('#mEx').textContent=ex;
 const opts=enumFor(path)||(isRiskLevel(v)?ENUMS.risk_levels:null);
 let html;
 if(opts){html='<select id=mInput>'+opts.map(o=>`<option ${o===v?'selected':''}>${o}</option>`).join('')+'</select>';}
 else if(typeof v==='boolean'){html='<select id=mInput><option ${}>true</option><option>false</option></select>'.replace('${}',v?'selected':'');}
 else if(typeof v==='number'){html=`<input id=mInput type=number value="${v}">`;}
 else {const s=v==null?'':String(v); html=`<textarea id=mInput style=height:90px>${esc(s)}</textarea>`;}
 $('#mCtl').innerHTML='<label>Value</label><br>'+html;
 $('#modal').style.display='flex';
}
function okModal(){const el=$('#mInput');let raw=el.value;const cur=getP(MODEL,EDIT);let nv=raw;
 if(typeof cur==='number')nv=Number(raw);
 else if(raw==='true')nv=true; else if(raw==='false')nv=false;
 else if(typeof cur==='boolean')nv=(raw==='true');
 setP(MODEL,EDIT,nv);DIRTY=true;closeModal();renderTree();}
function closeModal(){$('#modal').style.display='none';EDIT=null;}

// ---------- load / save ----------
async function openFile(key){CUR=key;
 for(const d of document.querySelectorAll('.side .item'))d.classList.toggle('sel',d.dataset.k===key);
 const f=await j('/api/file?key='+key);FMT=f.fmt;RO=f.readonly;DIRTY=false;
 $('#cfgTitle').textContent=f.title+'  ('+f.file+')';
 $('#cfgHelp').innerHTML=`${f.desc}<br><span class=req><b>Required:</b> ${f.required}</span>`;
 $('#addTypeCard').style.display=(key==='grounding_types')?'block':'none';
 $('#saveBtn').style.display=RO?'none':'inline-block';
 if(FMT==='json'){
   $('#rawBtn').style.display='inline-block';$('#treeWrap').style.display='block';$('#rawWrap').style.display='none';
   try{MODEL=JSON.parse(f.text||'{}');renderTree();}
   catch(e){MODEL={};$('#tree').innerHTML='<span class=req>could not parse JSON: '+e+'</span>';}
 } else { // YAML -> guided tree not available; show structured raw with examples
   $('#rawBtn').style.display='none';$('#treeWrap').style.display='none';$('#rawWrap').style.display='block';
   $('#rawArea').value=f.text;MODEL=null;$('#rawMsg').textContent='YAML — edit as text (see examples below).';
 }
}
function toggleRaw(){const showRaw=$('#rawWrap').style.display==='none';
 if(showRaw){$('#rawArea').value=JSON.stringify(MODEL,null,2);$('#rawWrap').style.display='block';$('#treeWrap').style.display='none';$('#rawBtn').textContent='Form';}
 else{applyRaw(true);}}
function applyRaw(toForm){try{MODEL=JSON.parse($('#rawArea').value);DIRTY=true;$('#rawMsg').textContent='applied ✓';
  if(toForm){$('#rawWrap').style.display='none';$('#treeWrap').style.display='block';$('#rawBtn').textContent='Raw JSON';renderTree();}}
 catch(e){$('#rawMsg').textContent='invalid JSON: '+e;}}
async function saveCfg(){if(!CUR)return;
 let text; if(FMT==='yaml'){text=$('#rawArea').value;} else {text=JSON.stringify(MODEL,null,2);}
 const r=await (await fetch('/api/file?key='+CUR,{method:'POST',body:text})).json();
 $('#cfgMsg').textContent=r.ok?(' saved ✓ '+(r.note||'')):(' error: '+r.error);
 if(r.ok){DIRTY=false;markDirty();loadOverview();ENUMS=await j('/api/enums');}}
async function addType(){const body={name:$('#gtName').value,pattern:$('#gtPat').value,normalize:$('#gtNorm').value};
 const r=await (await fetch('/api/grounding/add',{method:'POST',body:JSON.stringify(body)})).json();
 $('#gtMsg').textContent=r.ok?(' added "'+r.added+'" ✓'):(' error: '+r.error);
 if(r.ok){ENUMS=await j('/api/enums');openFile('grounding_types');}}

async function loadConfigList(){const cs=await j('/api/configs');
 $('#cfgList').innerHTML=cs.map(c=>`<div class=item data-k=${c.key} onclick="openFile('${c.key}')">
   <b>${c.title}</b>${c.readonly?' 🔒':''}<small>${c.desc.slice(0,76)}…</small></div>`).join('');}
async function loadOverview(){const s=await j('/api/summary');$('#mb').textContent='mode: '+s.autonomy;
 const v=s.verify;$('#vb').textContent=v.ok?('audit OK ('+v.count+' signed)'):'AUDIT TAMPERED';
 $('#vb').className='badge '+(v.ok?'ok':'bad');
 let ev=Object.entries(s.events).map(([k,n])=>`<span class=kv><b>${k}</b> ${n}</span>`).join('');
 $('#overview').innerHTML=`<h3>Overview</h3><p><span class=kv><b>autonomy</b> ${s.autonomy}</span>
   <span class=kv><b>transactions</b> ${s.total}</span><span class=kv><b>trust-ledger</b> ${s.ledger_entries}</span>
   <span class=kv><b>chain</b> ${v.ok?'intact ✓':'BROKEN ✗'}</span></p><h4>Events</h4><p>${ev||'<small>none yet</small>'}</p>`;
 const a=await j('/api/audit');let t=`<h3>Transactions <small>(${a.records.length}, hash-chained & signed)</small></h3>
  <table><tr><th>#</th><th>event</th><th>actor</th><th>detail</th><th>sig</th></tr>`;
 for(const r of a.records){const p=r.payload||{};let d=r.event_type==='tool_decision'
   ?`<span class="${p.allow?'allow':'deny'}">${p.allow?'ALLOW':'DENY'}</span> ${p.tool} `+
    (p.violations&&p.violations.length?('· '+p.violations.join('; ')):'')+(p.escalation_kind?(' · '+p.escalation_kind):'')
   :esc(JSON.stringify(p));
  t+=`<tr><td>${r.seq}</td><td class=evt>${r.event_type}</td><td>${r.actor||''}</td><td>${d}</td><td><small>${(r.signature||'').slice(0,10)}…</small></td></tr>`;}
 $('#tx').innerHTML=t+'</table>';$('#scr').textContent=await (await fetch('/api/script')).text();}
(async()=>{ENUMS=await j('/api/enums');loadOverview();loadConfigList();setInterval(loadOverview,5000);})();
</script></body></html>"""


if __name__ == "__main__":
    main()
