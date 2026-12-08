"""Structured labels from MRI reports (and bone age from hand X-ray reports) with a local LLM (Qwen2.5-7B-Instruct).

Runs fully offline; no report text leaves the machine.
Output: ../data/report_labels.csv (one row per report: PATIENT_ID, STUDY_DTTM_1 + fields below).
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LIST = Path(__file__).resolve().parent.parent / "data" / "report_list.xlsx"  # local export of the report texts (not shared)
OUT = Path(__file__).resolve().parent.parent / "data" / "report_labels.csv"
MODEL = "Qwen/Qwen2.5-7B-Instruct"
N = int(sys.argv[1]) if len(sys.argv) > 1 else None

FIELDS = {
    "pituitary_size": "enlarged | small | normal | not_mentioned  (size of the pituitary gland as described)",
    "pubertal_change": "yes | no | not_mentioned  (report attributes gland size/shape to puberty or physiological hypertrophy)",
    "morphology": "convex | flat | concave | not_mentioned  (shape of the superior margin of the gland)",
    "posterior_bright_spot": "present | absent | ectopic | not_mentioned",
    "stalk": "normal | thickened | interrupted_or_absent | deviated | not_mentioned",
    "empty_sella": "yes | partial | no | not_mentioned",
    "pituitary_lesion": "none | rathke_cleft_cyst | adenoma_or_microadenoma | cyst_other | other_lesion | not_mentioned  (lesion IN or AROUND the pituitary/sella only; ignore pineal cysts, sinusitis, brain parenchyma)",
    "lesion_certainty": "definite | suspected | not_applicable",
    "lesion_size_mm": "number in mm if a pituitary/sellar lesion size is given, else null",
    "gland_size_numbers_given": "yes | no  (report states numeric pituitary gland dimensions)",
    "pituitary_overall": "normal | abnormal  (overall impression about the pituitary gland only)",
}
SYSTEM = ("You extract structured findings from pediatric pituitary MRI reports. Answer with one JSON object only, "
          "using exactly these keys and allowed values:\n" + "\n".join(f'- "{k}": {v}' for k, v in FIELDS.items()) +
          "\nAll values except lesion_size_mm must be JSON strings in double quotes. If a finding is negated (e.g. 'no mass'), do not report it as present. Use not_mentioned when the report is silent.")


def regex_bone_age(t):
    t = str(t)
    m = re.search(r"[Bb]one\s*age\s*[:;]?\s*([\d.]+)\s*(months|month|M\b|\uc138|years|yrs|Y\b)?", t)
    if not m:
        return None
    v = float(m.group(1)); u = (m.group(2) or "").lower()
    if u.startswith("m"):
        return v
    if u in ("\uc138", "years", "yrs", "y") or v < 25:
        return v * 12
    return v


def main():
    v = pd.read_excel(LIST)
    v = v[["PATIENT_ID", "STUDY_DTTM_1", "MR_REPORT_TEXT_LOB", "XR_STUDY_DTTM_1", "XR_REPORT_TEXT_LOB_1"]].copy()
    if N:
        v = v.head(N)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.bfloat16).to("cuda").eval()
    prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                        {"role": "user", "content": f"Report:\n{str(t)[:4000]}"}], tokenize=False, add_generation_prompt=True)
               for t in v.MR_REPORT_TEXT_LOB]
    outs = []
    B = 16
    for i in range(0, len(prompts), B):
        enc = tok(prompts[i:i + B], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=260, do_sample=False, temperature=None, top_p=None, top_k=None)
        outs += tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        print(i + B, "/", len(prompts), flush=True)
    rows = []
    for o in outs:
        m = re.search(r"\{.*\}", o, re.S)
        try:
            js = re.sub(r':\s*(?!null\b|true\b|false\b)([A-Za-z_]+)\s*([,}\n])', r': "\1"\2', m.group(0)) if m else "{}"
            d = json.loads(js)
            d["parse_ok"] = True
        except json.JSONDecodeError:
            d = {"parse_ok": False}
        d["raw"] = o.strip()[:600]
        rows.append(d)
    r = pd.concat([v[["PATIENT_ID", "STUDY_DTTM_1", "XR_STUDY_DTTM_1"]].reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    r["bone_age_months"] = v.XR_REPORT_TEXT_LOB_1.map(regex_bone_age).values
    r.to_csv(OUT, index=False)
    print(OUT, "parse ok", r.parse_ok.mean())
    for k in FIELDS:
        if k in r and k != "lesion_size_mm":
            print(k, r[k].value_counts(dropna=False).to_dict())
    print("bone age parsed", r.bone_age_months.notna().sum())


if __name__ == "__main__":
    main()
