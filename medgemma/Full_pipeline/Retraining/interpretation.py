
import os, re, math, json, argparse
from typing import List, Dict, Any, Optional, Tuple
import pandas as pd


PRED_CSV   = "/path/to/batch_outputs.csv"     # your offline run CSV with medgemma_output
LABELS_CSV = "/path/to/labels.csv"            # data!
SIZE_TOL   = 2.0
BERT_MODEL = "bert-base-uncased"              # will add in later


NUM_RE   = re.compile(r"[-+]?\d*\.?\d+")
PIPE_SPLIT = re.compile(r"[│|]")
TERMS = [
    "hydronephrosis","hydroureteronephrosis","collecting system","ureter","renal pelvis",
    "calyx","calyces","superior pole","upper pole","mid pole","lower pole","uvj",
    "ureterovesical junction","renal stone","renal calculus","nephrolithiasis",
    "urolithiasis","obstruction","nonobstructing","obstructing"
]

def _s(x): 
    return "" if (x is None or (isinstance(x, float) and math.isnan(x))) else str(x)

def load_preds(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "study_id" not in df.columns or "medgemma_output" not in df.columns:
        raise ValueError("pred CSV must contain 'study_id' and 'medgemma_output'")
    return df

def load_labels(path: str) -> pd.DataFrame:
    if path.lower().endswith(".xlsx"): 
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    if "study_id_prefix" not in df.columns or "Groundtruth" not in df.columns:
        raise ValueError("labels must contain 'study_id_prefix' and 'Groundtruth'")
    return df

def split_fields(gt: str) -> Dict[str,str]:
    if not gt: return {}
    parts = [p.strip() for p in PIPE_SPLIT.split(gt) if p.strip()]
    out = {}
    for p in parts:
        if ":" in p:
            k,v = p.split(":",1)
            out[k.strip().lower()] = v.strip()
    return out

def parse_bool(s: str) -> Optional[bool]:
    if not s: return None
    t = s.strip().lower()
    if t in ["yes","y","true","1"]: return True
    if t in ["no","n","false","0"]: return False
    if t in ["unknown","","n/a","na","none"]: return None
    return None

def parse_gt(gt_raw: str) -> Dict[str, Any]:
    f = split_fields(_s(gt_raw))
    stone = parse_bool(f.get("stone detected"))
    loc   = f.get("location","")
    if (loc or "").strip().lower() in ["","none","non","null","n/a","na"]: loc = ""
    size_txt = f.get("size","") or f.get("size (mm)","")
    nums = [float(x) for x in NUM_RE.findall(size_txt)] if size_txt else []
    size_y = nums[1] if len(nums)>=2 else None
    hydro_txt = f.get("associated conditions (hydroureteronephrosis or hydronephrosis)","") or f.get("hydronephrosis","")
    hydro = parse_bool(hydro_txt)
    return {"stone": stone, "loc": loc.strip().lower(), "size_y": size_y, "hydro": hydro}

def extract_section(text: str, header: str) -> str:
    if not text: return ""
    pat = re.compile(rf"{re.escape(header)}\s*:?(.+)$", re.I | re.S)
    m = pat.search(text)
    return m.group(1).strip() if m else ""

def extract_fields_from_pred(text: str) -> Dict[str, Any]:
    sizey = None; stone = None; loc = None; hydro = None
    m = re.search(r"\bSizeY\s*\(mm\)\s*:\s*([0-9]+)", text, re.I)
    if m: sizey = int(m.group(1))
    m = re.search(r"\bStone\s+detected\s*:\s*(yes|no)\b", text, re.I)
    if m: stone = (m.group(1).lower()=="yes")
    m = re.search(r"\bStone\s+location\s*:\s*([^\n\r]+)", text, re.I)
    if m:
        loc = m.group(1).strip().lower()
        if loc in ["none","non","n/a","na",""]: loc = ""
    m = re.search(r"\bHydronephrosis\s*:\s*(yes|no)\b", text, re.I)
    if m: hydro = (m.group(1).lower()=="yes")
    return {"stone": stone, "loc": loc, "size_y": sizey, "hydro": hydro}

def norm_tok(s: str) -> List[str]:
    s = s.lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return [t for t in s.split() if t]

def lcs(a: List[str], b: List[str]) -> int:
    n,m=len(a),len(b)
    dp=[[0]*(m+1) for _ in range(n+1)]
    for i in range(1,n+1):
        ai=a[i-1]
        row=dp[i]
        prev=row[0]
        for j in range(1,m+1):
            if ai==b[j-1]:
                row[j]=dp[i-1][j-1]+1
            else:
                row[j]=max(dp[i-1][j], row[j-1])
    return dp[n][m]

def rouge_l_f1(pred: str, ref: str) -> float:
    P=norm_tok(pred); R=norm_tok(ref)
    if not P or not R: return 0.0
    L=lcs(P,R)
    prec=L/len(P); rec=L/len(R)
    if prec+rec==0: return 0.0
    return 2*prec*rec/(prec+rec)

def ngrams(tokens: List[str], n: int):
    return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]

def bleu4(pred: str, ref: str) -> float:
    hyp=norm_tok(pred); ref_t=norm_tok(ref)
    if not hyp or not ref_t: return 0.0
    precisions=[]
    for n in range(1,5):
        hyp_ngr=ngrams(hyp,n)
        ref_ngr=ngrams(ref_t,n)
        if not hyp_ngr or not ref_ngr:
            precisions.append(1e-9); continue
        ref_counts={}
        for g in ref_ngr:
            ref_counts[g]=ref_counts.get(g,0)+1
        match=0; counts={}
        for g in hyp_ngr:
            counts[g]=counts.get(g,0)+1
        for g,c in counts.items():
            match += min(c, ref_counts.get(g,0))
        precisions.append((match+1e-9)/(len(hyp_ngr)+1e-9))
    bp=1.0
    if len(hyp)<len(ref_t):
        bp=math.exp(1 - len(ref_t)/max(1,len(hyp)))
    score=bp*math.exp(sum(math.log(p) for p in precisions)/4)
    return float(score)

def bertscore_many(preds: List[str], refs: List[str], model_name: str) -> Optional[List[float]]:
    try:
        from bert_score import score as bert_score
    except Exception:
        return None
    P,R,F1 = bert_score(preds, refs, lang="en", model_type=model_name, verbose=False, rescale_with_baseline=True)
    return [float(f) for f in F1]

def term_score(text: str) -> float:
    t = text.lower()
    hits = sum(1 for w in TERMS if w in t)
    return hits/len(TERMS)

def build_ref_impression(gt: Dict[str,Any]) -> str:
    parts=[]
    if gt["stone"] is not None:
        parts.append(f"Stone detected: {'Yes' if gt['stone'] else 'No'}.")
    if gt["loc"]:
        parts.append(f"Location: {gt['loc']}.")
    if gt["size_y"] is not None:
        parts.append(f"SizeY: {int(round(gt['size_y']))} mm.")
    if gt["hydro"] is not None:
        parts.append(f"Hydronephrosis: {'yes' if gt['hydro'] else 'no'}.")
    if not parts:
        parts.append("No key renal findings.")
    return " ".join(parts)

def main(pred_csv: str, labels_csv: str, size_tol: float, bert_model: Optional[str]):
    preds = load_preds(pred_csv)
    labels = load_labels(labels_csv)

    preds["join_id"]  = preds["study_id"].astype(str).str.strip().str.lower()
    labels["join_id"] = labels["study_id_prefix"].astype(str).str.strip().str.lower()

    df = pd.merge(preds, labels[["join_id","Groundtruth"]], on="join_id", how="inner")
    if df.empty:
        raise RuntimeError("No overlapping study ids between pred CSV and labels CSV")

    pred_impr = df["medgemma_output"].apply(lambda s: extract_section(_s(s), "Impression"))
    gt_struct = df["Groundtruth"].apply(parse_gt)
    ref_impr  = gt_struct.apply(build_ref_impression)

    rougeL = [rouge_l_f1(p, r) for p,r in zip(pred_impr, ref_impr)]
    bleu   = [bleu4(p, r) for p,r in zip(pred_impr, ref_impr)]
    bert   = bertscore_many(list(pred_impr), list(ref_impr), bert_model) if bert_model else None

    rule_scores = []
    for ptxt, gt in zip(df["medgemma_output"], gt_struct):
        pf = extract_fields_from_pred(_s(ptxt))
        sc = {}
        sc["stone"] = (pf["stone"] == gt["stone"]) if gt["stone"] is not None else None
        if gt["loc"]:
            sc["loc"] = False if pf["loc"] is None else ((gt["loc"] in pf["loc"]) or (pf["loc"] in gt["loc"]))
        else:
            sc["loc"] = None
        sc["hydro"] = (pf["hydro"] == gt["hydro"]) if gt["hydro"] is not None else None
        if (gt["size_y"] is not None) and (pf["size_y"] is not None):
            sc["size_y_within_tol"] = abs(int(round(gt["size_y"])) - int(pf["size_y"])) <= size_tol
            sc["size_y_abs_error"]  = abs(int(round(gt["size_y"])) - int(pf["size_y"]))
        else:
            sc["size_y_within_tol"] = None
            sc["size_y_abs_error"]  = None
        rule_scores.append(sc)

    terms = [term_score(_s(t)) for t in df["medgemma_output"]]
    out_rows = []
    for i,(idx,row) in enumerate(df.iterrows()):
        r = {
            "study_id": row["study_id"],
            "rougeL_f1": rougeL[i],
            "bleu4": bleu[i],
            "bertscore_f1": (bert[i] if bert is not None else None),
            "stone_correct": rule_scores[i]["stone"],
            "loc_correct": rule_scores[i]["loc"],
            "hydro_correct": rule_scores[i]["hydro"],
            "sizeY_within_tol": rule_scores[i]["size_y_within_tol"],
            "sizeY_abs_error": rule_scores[i]["size_y_abs_error"],
            "terminology_score": terms[i],
            "pred_impression": pred_impr.iloc[i],
            "ref_impression": ref_impr.iloc[i],
        }
        out_rows.append(r)
    res = pd.DataFrame(out_rows)

    def agg_bool(col):
        vals = [v for v in res[col].tolist() if v is not None]
        return float(sum(1 for v in vals if v)/len(vals)) if vals else float("nan")

    summary = {
        "count": int(len(res)),
        "rougeL_f1_mean": float(res["rougeL_f1"].mean()),
        "bleu4_mean": float(res["bleu4"].mean()),
        "bertscore_f1_mean": (float(res["bertscore_f1"].mean()) if bert is not None else None),
        "stone_acc": agg_bool("stone_correct"),
        "loc_acc": agg_bool("loc_correct"),
        "hydro_acc": agg_bool("hydro_correct"),
        "sizeY_within_tol_acc": agg_bool("sizeY_within_tol"),
        "terminology_score_mean": float(res["terminology_score"].mean()),
    }

    os.makedirs("eval_out", exist_ok=True)
    res.to_csv("eval_out/per_row_metrics.csv", index=False)
    with open("eval_out/summary.json","w") as f: json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_csv", default=PRED_CSV)
    ap.add_argument("--labels_csv", default=LABELS_CSV)
    ap.add_argument("--size_tol", type=float, default=SIZE_TOL)
    ap.add_argument("--bertscore_model", default=BERT_MODEL)
    args = ap.parse_args()
    bm = args.bertscore_model if (args.bertscore_model and args.bertscore_model.lower()!="none") else None
    main(args.pred_csv, args.labels_csv, args.size_tol, bm)
