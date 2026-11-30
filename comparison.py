"""Evidence-grounded product comparison using cleaned Digikala data + QBC API.

Example:
 python comparison.py --products data/clean/products_clean.parquet --comments data/clean/comments_clean.parquet --ids 123 456
 python comparison.py ... --titles "عنوان محصول اول" "عنوان محصول دوم"
"""
from __future__ import annotations
import argparse, json, os, re
from pathlib import Path
from typing import Iterable
import pandas as pd

STATUS_ORDER = ["recommended", "no_idea", "not_recommended"]

def load_clean_data(products_path, comments_path):
    products = pd.read_parquet(products_path)
    comments = pd.read_parquet(comments_path)
    reqp = {"product_id", "title", "price", "rate", "rate_count", "category", "listing_group"}
    reqc = {"comment_id", "product_id", "title", "body", "pros", "cons", "recommendation_status", "is_buyer", "likes"}
    if reqp-set(products.columns) or reqc-set(comments.columns):
        raise ValueError(f"Schema mismatch: products missing {reqp-set(products.columns)}; comments missing {reqc-set(comments.columns)}")
    return products, comments

def find_products(products, query, limit=12):
    q = str(query).strip()
    if not q: return products.iloc[:0]
    exact = products[products.title.fillna("").astype(str).str.casefold() == q.casefold()]
    if not exact.empty: return exact.head(limit)
    hits = products[products.title.fillna("").astype(str).str.contains(q, regex=False, case=False, na=False)]
    if "rate_count" in hits: hits = hits.sort_values("rate_count", ascending=False)
    return hits.head(limit)

def _listval(v):
    if isinstance(v, (list, tuple)): return [str(x).strip() for x in v if pd.notna(x) and str(x).strip()]
    if isinstance(v, str) and v.strip(): return [v.strip()]
    return []

def _top_items(s, limit=8):
    vals = s.map(_listval).explode().dropna()
    if vals.empty: return []
    return [{"item": str(k), "count": int(n)} for k,n in vals.value_counts().head(limit).items()]

def _stats(c):
    labelled = c[c.recommendation_status.isin(STATUS_ORDER)]
    counts = labelled.recommendation_status.value_counts().reindex(STATUS_ORDER, fill_value=0)
    total=int(counts.sum())
    return {k:{"count":int(counts[k]),"percent":round(100*int(counts[k])/total,2) if total else None} for k in STATUS_ORDER}

def _comment_text(c):
    return (c.title.fillna("").astype(str)+" "+c.body.fillna("").astype(str)).str.strip()

def _select_evidence(c, query=None, max_evidence=12, embeddings=None):
    c=c.copy(); c["_text"]=_comment_text(c); c=c[c._text.str.len()>0]
    if c.empty: return []
    c["_wc"]=c._text.str.split().str.len()
    c["likes_num"]=pd.to_numeric(c.likes,errors="coerce").fillna(0).clip(upper=100)
    c["buyer"] = c.is_buyer.fillna(False).astype(bool)
    c["_base"] = c._wc.clip(upper=120)+c.likes_num*0.3+c.buyer.astype(int)*15
    # For product comparison, rank by relevance to the comparison question when embeddings are available.
    if embeddings is not None:
        c["_relevance"] = embeddings
        c["_score"] = c._base + c._relevance.clip(0,1)*80
    else: c["_score"] = c._base
    chosen=[]
    labelled=c[c.recommendation_status.isin(STATUS_ORDER)]
    per=max(1,max_evidence//3)
    for st in STATUS_ORDER:
        part=labelled[labelled.recommendation_status==st].sort_values("_score",ascending=False).head(per)
        chosen.append(part)
    picked=pd.concat(chosen) if chosen else c.iloc[:0]
    if len(picked)<max_evidence:
        extra=c.drop(index=picked.index,errors="ignore").sort_values("_score",ascending=False).head(max_evidence-len(picked))
        picked=pd.concat([picked,extra])
    picked=picked.drop_duplicates("comment_id").head(max_evidence)
    fields=[x for x in ["comment_id","recommendation_status","rate","is_buyer","likes","dislikes","title","body","pros","cons"] if x in picked.columns]
    return picked[fields].to_dict(orient="records")

def _embedding_relevance(client, query, texts, model):
    """Cosine similarity to query embedding; returns normalized relevance scores or None."""
    if not texts: return None
    try:
        qvec=client.embeddings.create(model=model,input=[query]).data[0].embedding
        # Batch inputs, keep below reasonable API request size.
        vectors=[]
        for i in range(0,len(texts),64):
            response=client.embeddings.create(model=model,input=texts[i:i+64])
            vectors.extend(x.embedding for x in response.data)
        import numpy as np
        q=np.asarray(qvec,dtype=float); qnorm=np.linalg.norm(q) or 1
        scores=[]
        for v in vectors:
            a=np.asarray(v,dtype=float); denom=(np.linalg.norm(a)*qnorm) or 1
            scores.append(float(np.dot(a,q)/denom))
        return scores
    except Exception as e:
        print(f"[warning] Embedding retrieval failed; falling back to score-based evidence: {e}")
        return None

def compare_products(products, comments, product_ids: Iterable, max_evidence=12, client=None, embedding_model=None, retrieval_query=None):
    ids=list(dict.fromkeys(product_ids))
    if len(ids)<2: raise ValueError("At least two product IDs are required.")
    selected=products[products.product_id.isin(ids)].copy()
    found=set(selected.product_id); missing=[x for x in ids if x not in found]
    if missing: raise ValueError(f"Product IDs not found: {missing}")
    # preserve input order
    selected=selected.set_index("product_id").loc[ids].reset_index()
    comparison=[]
    for _,p in selected.iterrows():
        pc=comments[comments.product_id==p.product_id].copy()
        pc["recommendation_status"] = pc.recommendation_status.fillna("").astype(str).str.strip().str.lower()
        query=retrieval_query or f"مقایسه و ارزیابی محصول {p.title}؛ نقاط قوت، ضعف، کیفیت، کاربرد و تجربه خریداران"
        relevance=None
        if client and embedding_model and not pc.empty:
            # Bound API cost: shortlist at most 800 candidate comments before semantic ranking.
            pc["_pre_text"] = _comment_text(pc)
            pc["_pre_len"] = pc._pre_text.str.len()
            pc["_pre_likes"] = pd.to_numeric(pc.likes, errors="coerce").fillna(0).clip(upper=100)
            pc["_pre_buyer"] = pc.is_buyer.fillna(False).astype(bool)
            pc["_pre_score"] = pc._pre_len.clip(upper=1500) + pc._pre_likes * 2 + pc._pre_buyer.astype(int) * 150
            pool = pc[pc._pre_text.str.strip().str.len()>0].sort_values("_pre_score",ascending=False).head(800).copy()
            txt=pool._pre_text.fillna("").tolist()
            relevance=_embedding_relevance(client,query,txt,embedding_model)
            if relevance is not None:
                pc = pool
        evidence=_select_evidence(pc,max_evidence=max_evidence,embeddings=relevance)
        labelled=pc[pc.recommendation_status.isin(STATUS_ORDER)]
        comparison.append({
          "product_id":p.product_id,"title":p.title,"category":p.get("category"),"category1":p.get("category1"),"category2":p.get("category2"),"sub_category":p.get("sub_category"),"brand":p.get("brand"),
          "price_toman":p.get("price"),"min_price_last_month_toman":p.get("min_price_last_month"),"rate_5":p.get("rate"),"rate_count":p.get("rate_count"),"is_fake_flag":p.get("is_fake"),"price_outlier_flag":p.get("price_outlier"),"listing_group":p.get("listing_group"),
          "comment_count_total":int(len(pc)),"comment_count_labeled":int(len(labelled)),"recommendation_status_distribution":_stats(pc),"top_pros":_top_items(pc.pros),"top_cons":_top_items(pc.cons),"evidence_comments":evidence})
    return {"comparison":comparison,"notes":{"price_unit":"Toman (as recorded in preprocessing)","recommendation_percentages":"Denominator: comments with one of the three recognized recommendation_status values.","evidence_selection":"Evidence selection favors relevance (embedding cosine similarity if API available), text length, buyer status and likes; tries to include all recommendation classes.","limitations":"Likes are not proof; evidence subset is not a random sample; comparison is limited to fields and reviews in the cleaned dataset."}}

def make_llm_report(payload, client, model):
    from prompts import COMPARISON_SYSTEM_PROMPT, COMPARISON_USER_TEMPLATE
    raw=json.dumps(payload,ensure_ascii=False,default=str)
    response=client.chat.completions.create(model=model,temperature=0.2,messages=[{"role":"system","content":COMPARISON_SYSTEM_PROMPT},{"role":"user","content":COMPARISON_USER_TEMPLATE.format(comparison_json=raw)}])
    return response.choices[0].message.content, {"model":model,"usage":getattr(response,"usage",None)}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--products",required=True); ap.add_argument("--comments",required=True)
    ap.add_argument("--ids",nargs="+"); ap.add_argument("--titles",nargs="+")
    ap.add_argument("--evidence",type=int,default=12); ap.add_argument("--no-llm",action="store_true")
    ap.add_argument("--model",default="openai/gpt-4.1-mini"); ap.add_argument("--embedding-model",default="openai/text-embedding-3-small")
    ap.add_argument("--output",default="comparison_result.json")
    args=ap.parse_args()
    if not args.ids and not args.titles: ap.error("Pass --ids or --titles")
    products,comments=load_clean_data(args.products,args.comments)
    ids=args.ids
    if args.titles:
        ids=[]
        for title in args.titles:
            found=find_products(products,title)
            if len(found)!=1:
                print(json.dumps({"query":title,"candidates":found[["product_id","title","price","brand","rate"]].to_dict(orient="records")},ensure_ascii=False,default=str,indent=2)); return
            ids.append(found.iloc[0].product_id)
    client=None
    if not args.no_llm:
        from openai import OpenAI
        key=os.getenv("QBC13_API_KEY")
        if not key: raise EnvironmentError("Set QBC13_API_KEY environment variable first")
        client=OpenAI(api_key=key,base_url="https://193.93.169.12/v1")
    payload=compare_products(products,comments,ids,args.evidence,client,args.embedding_model if client else None)
    report=None; metadata=None
    if client:
        report,metadata=make_llm_report(payload,client,args.model)
    output={"structured_data":payload,"report_fa":report,"llm_metadata":metadata}
    with open(args.output,"w",encoding="utf-8") as f: json.dump(output,f,ensure_ascii=False,indent=2,default=str)
    if report: print(report)
    else: print(json.dumps(payload,ensure_ascii=False,indent=2,default=str))
    print(f"\nSaved: {args.output}")
if __name__=="__main__": main()
