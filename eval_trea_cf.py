#!/usr/bin/env python3
"""Counterfactual faithfulness test on TREA (order).
For each sample we take the model's OWN decoded timeline, relabel the segment that
supports its answer with a distractor option D, prefill this perturbed timeline into
<think>, and decode the answer. If the answer flips to D, the model causally uses the
timeline (faithful); if it keeps the original audio-grounded answer, the timeline is
decorative. Report follow-rate (answer==D) and keep-rate (answer==original)."""
import argparse, json, os, re, sys
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from tqdm import tqdm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.model import load_model
from eval_trea import (load_audio, chunk_audio, compute_audio_tokens, parse_answer,
                       make_prompt_r1aqa, load_trea, MODEL_PATH, SAMPLE_RATE)

def toks(s): return set(re.findall(r"\b\w+\b", re.sub(r"[_,'\"]+"," ",str(s).lower())))
def best_seg(segs, target):  # index of segment whose caption best matches target
    tt=toks(target); best=-1; bi=None
    for i,(a,b,cap) in enumerate(segs):
        o=len(toks(cap)&tt)
        if o>best: best=o; bi=i
    return bi if best>0 else None
def parse_segs(tl):
    return [(float(a),float(b),d.strip()) for a,b,d in re.findall(r"(\d+\.?\d*)\s*-\s*(\d+\.?\d*)s?\s*:\s*([^.\n]+)", tl or "")]

def prepare_prefill(processor, chunks_list, prompts, prefills, device):
    fe=processor.feature_extractor; tok=processor.tokenizer; at=processor.audio_token
    allc=[]; ncl=[]; texts=[]
    for chunks,pr,pf in zip(chunks_list,prompts,prefills):
        tt=sum(compute_audio_tokens(fe,c) for c in chunks); allc.extend(chunks); ncl.append(len(chunks))
        ea=at*tt
        texts.append(f"<|im_start|>system\nYou are an audio analysis expert.<|im_end|>\n"
                     f"<|im_start|>user\nAudio 1: <|audio_bos|>{ea}<|audio_eos|>\n{pr}<|im_end|>\n"
                     f"<|im_start|>assistant\n{pf}")
    ai=fe(allc,sampling_rate=SAMPLE_RATE,return_tensors="pt",return_attention_mask=True,padding="max_length")
    tok.padding_side="left"; ti=tok(texts,return_tensors="pt",padding=True); tok.padding_side="right"
    return {"input_ids":ti["input_ids"].to(device),"attention_mask":ti["attention_mask"].to(device),
            "input_features":ai["input_features"].to(device),"feature_attention_mask":ai["attention_mask"].to(device),
            "n_chunks":ncl}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--ckpt",default=None); p.add_argument("--model_path",default=MODEL_PATH)
    p.add_argument("--orig",required=True,help="consistency_v2 json with id/group/timeline/pred")
    p.add_argument("--output",required=True); p.add_argument("--subtask",default="order")
    p.add_argument("--no_lora",action="store_true"); p.add_argument("--batch_size",type=int,default=8)
    a=p.parse_args()
    torch.manual_seed(0)
    dev=torch.device("cuda")
    cfg={"model_path":a.model_path,"lora":not a.no_lora,"lora_rank":32,"lora_alpha":64,"lora_dropout":0.1,
         "freeze_audio_tower":True,"freeze_projector":False,"ckpt":a.ckpt}
    model,processor=load_model(cfg); model=model.to(dev).eval()
    orig={x["id"]:x for x in json.load(open(a.orig)) if x.get("group")==a.subtask}
    samples=[s for s in load_trea(a.subtask) if s["id"] in orig]
    # build perturbed items
    items=[]
    for s in samples:
        o=orig[s["id"]]; segs=parse_segs(o.get("timeline","")); pred=o.get("pred","")
        if not segs: continue
        si=best_seg(segs,pred)
        if si is None: continue
        # distractor D = choice != pred (nearest), prefer least overlap with timeline
        tl_tok=set().union(*[toks(c) for _,_,c in segs]) if segs else set()
        cands=[c for c in s["choices"] if len(toks(c)&toks(pred))==0]
        if not cands: continue
        D=min(cands,key=lambda c:len(toks(c)&tl_tok))
        Di=s["choices"].index(D)
        new=list(segs); a0,b0,_=new[si]; new[si]=(a0,b0,D)
        ptl=" ".join(f"{x:.2f}-{y:.2f}s: {c}." for x,y,c in new)
        items.append((s,pred,D,Di,ptl))
    print(f"{a.subtask}: {len(items)} perturbable samples")
    follow=keep=other=0; results=[]
    for bi in tqdm(range(0,len(items),a.batch_size)):
        batch=items[bi:bi+a.batch_size]; ch=[];pr=[];pf=[]
        for (s,pred,D,Di,ptl) in batch:
            if not os.path.exists(s["audio_path"]): continue
            ch.append(chunk_audio(load_audio(s["audio_path"])))
            pr.append(make_prompt_r1aqa(s["question"],s["choices"],explicit_task=True))
            pf.append(f"<think>\n{ptl}\n</think>\n<answer>")
        if not ch: continue
        inp=prepare_prefill(processor,ch,pr,pf,dev)
        with torch.no_grad(), torch.amp.autocast("cuda",dtype=torch.bfloat16):
            g=model.generate(input_ids=inp["input_ids"],attention_mask=inp["attention_mask"],
                input_features=inp["input_features"],feature_attention_mask=inp["feature_attention_mask"],
                n_chunks=inp["n_chunks"],max_new_tokens=40,do_sample=False,num_beams=1)
        new_ids=g[:,inp["input_ids"].shape[1]:]
        resp=processor.tokenizer.batch_decode(new_ids,skip_special_tokens=True)
        for (s,pred,D,Di,ptl),r in zip(batch,resp):
            full="<answer>"+r
            pi=parse_answer(full,s["choices"])
            predi=next((i for i,c in enumerate(s["choices"]) if len(toks(c)&toks(pred))>0),-1)
            if pi==Di: follow+=1; tag="follow_D"
            elif pi==predi and predi>=0: keep+=1; tag="kept_orig"
            else: other+=1; tag="other"
            results.append({"id":s["id"],"orig_pred":pred,"D":D,"new":r.strip()[:40],"tag":tag})
    n=follow+keep+other
    print(f"\n=== {a.subtask} counterfactual (n={n}) ===")
    print(f"  follow D (causal):  {follow} ({follow/n*100:.1f}%)")
    print(f"  kept original:      {keep} ({keep/n*100:.1f}%)")
    print(f"  other:              {other} ({other/n*100:.1f}%)")
    os.makedirs(os.path.dirname(a.output) or ".",exist_ok=True)
    json.dump({"follow":follow,"keep":keep,"other":other,"n":n,"results":results},open(a.output,"w"),indent=1)

if __name__=="__main__": main()
