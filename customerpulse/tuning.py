"""Validation-only hyperparameter search with fixed, predeclared candidate spaces."""
from copy import deepcopy
from dataclasses import asdict
from itertools import product
from pathlib import Path
import time

from .annotations import dataset_identity, fingerprint
from .classifier import TrainingConfig, train_model, predict_probabilities, save_model
from .schemas import CATEGORIES, BUSINESS_CATEGORIES
from .workbench import new_id, replace_json


def email_probabilities(emails, rows, probabilities):
    """Max pooling is exactly equivalent to unioning thresholded sentence labels."""
    import numpy as np
    index={email.email_id:i for i,email in enumerate(emails)}
    pooled=np.zeros((len(emails),len(CATEGORIES)))
    for row,probs in zip(rows,probabilities):
        i=index[row[0].email_id]
        pooled[i]=np.maximum(pooled[i],probs)
    return pooled


def normalize_predictions(probabilities, thresholds):
    import numpy as np
    predicted=probabilities >= np.array([thresholds[c] for c in CATEGORIES])
    # Match extraction.normalize_findings: business > junk > regular.
    business=predicted[:,[CATEGORIES.index(c) for c in BUSINESS_CATEGORIES]].any(axis=1)
    predicted[business,CATEGORIES.index('junk')]=False
    predicted[business,CATEGORIES.index('regular')]=False
    junk=predicted[:,CATEGORIES.index('junk')].copy()
    predicted[junk,:]=False
    predicted[junk,CATEGORIES.index('junk')]=True
    return predicted


def matrix_metrics(expected, predicted):
    import numpy as np
    tp=(expected & predicted).sum(axis=0)
    fp=(~expected & predicted).sum(axis=0)
    fn=(expected & ~predicted).sum(axis=0)
    f1=np.divide(2*tp,2*tp+fp+fn,out=np.zeros(len(CATEGORIES),dtype=float),where=(2*tp+fp+fn)>0)
    t,p,n=int(tp.sum()),int(fp.sum()),int(fn.sum())
    return dict(macro_f1=float(f1.mean()),micro_f1=2*t/(2*t+p+n) if 2*t+p+n else 0.,
                micro_precision=t/(t+p) if t+p else 0.,micro_recall=t/(t+n) if t+n else 0.,
                exact_match_accuracy=float((expected==predicted).all(axis=1).mean()))


def select_thresholds(probabilities, expected, *, initial=None, fine=False):
    import numpy as np
    grid=np.arange(.05,.951,.05).round(2).tolist()
    starts=[{c:t for c in CATEGORIES} for t in (.2,.35,.5)]
    if initial is not None:starts.insert(0,deepcopy(initial))
    best=None;evaluations=0
    for thresholds in starts:
        metric=matrix_metrics(expected,normalize_predictions(probabilities,thresholds))
        rank=(metric['macro_f1'],metric['micro_f1'])
        for sweep in range(3):
            changed=False
            for category in CATEGORIES:
                candidates=grid
                if fine:
                    center=thresholds[category]
                    candidates=sorted(set(grid + np.arange(max(.01,center-.06),min(.99,center+.06)+.001,.01).round(2).tolist()))
                selected=thresholds
                for value in candidates:
                    candidate=dict(thresholds,**{category:value})
                    m=matrix_metrics(expected,normalize_predictions(probabilities,candidate));evaluations+=1
                    r=(m['macro_f1'],m['micro_f1'])
                    if r>rank:
                        selected,rank,metric=candidate,r,m;changed=True
                thresholds=selected
            if not changed:break
        if best is None or rank>best[0]:best=rank,thresholds,metric
    return best[1],best[2],evaluations


def broad_configs():
    for word,chars,frequency,weight,c in product((1,2),((2,4),(3,5)),(1,3),('balanced',None),(1.,3.,10.,30.)):
        yield asdict(TrainingConfig(C=c,word_max_ngram=word,char_min_ngram=chars[0],char_max_ngram=chars[1],min_df=frequency,class_weight=weight))


def run_search(workspace, *, output=None, progress=None, configs=None):
    """Search without changing the active settings; caller explicitly applies the winner."""
    import numpy as np
    started=time.perf_counter()
    settings=workspace.settings()
    train,validation=workspace.select('train'),workspace.select('validation')
    # The optimizer receives no test records.
    records={e.email_id:workspace.records[e.email_id] for e in train+validation}
    expected=np.array([[c in records[e.email_id]['labels'] for c in CATEGORIES] for e in validation])
    baseline_model=workspace.model(settings)
    rows,probs=predict_probabilities(validation,baseline_model)
    pooled=email_probabilities(validation,rows,probs)
    baseline=matrix_metrics(expected,normalize_predictions(pooled,settings['tfidf']['thresholds']))
    baseline['brier_score']=float(np.mean((pooled-expected)**2))
    best_rank=(baseline['macro_f1'],baseline['micro_f1'])
    best_model=baseline_model
    best_thresholds=deepcopy(settings['tfidf']['thresholds'])
    best_config=asdict(TrainingConfig(**settings['tfidf']['training']))
    best_metric=baseline
    trials=[];seen=set();total_threshold_evaluations=0
    output=Path(output or workspace.store/'searches'/new_id());output.mkdir(parents=True,exist_ok=False)
    def evaluate(config,stage):
        nonlocal best_rank,best_model,best_thresholds,best_config,best_metric,total_threshold_evaluations
        key=fingerprint(config)
        if key in seen:return
        seen.add(key)
        model=train_model(train,validation,records,manifest=workspace.manifest,rules=settings['rules'],config=config)
        rows,probs=predict_probabilities(validation,model)
        pooled=email_probabilities(validation,rows,probs)
        thresholds,metric,count=select_thresholds(pooled,expected)
        metric['brier_score']=float(np.mean((pooled-expected)**2))
        total_threshold_evaluations+=count
        trial=dict(stage=stage,training=config,thresholds=thresholds,metrics=metric,training_seconds=model['metadata']['training_seconds'],feature_count=model['metadata']['feature_count'])
        trials.append(trial)
        rank=(metric['macro_f1'],metric['micro_f1'])
        if rank>best_rank:
            best_rank,best_model,best_thresholds,best_config,best_metric=rank,model,thresholds,config,metric
            save_model(model,output/'best-model.joblib')
        if progress and (len(trials)%20==0 or rank==best_rank):
            progress(dict(trials=len(trials),best=best_metric,seconds=round(time.perf_counter()-started,2),stage=stage))
        if len(trials)%20==0:replace_json(output/'trials.json',trials)
    for config in (broad_configs() if configs is None else configs):evaluate(config,'broad')
    if configs is None:
        leaders=sorted(trials,key=lambda t:(t['metrics']['macro_f1'],t['metrics']['micro_f1']),reverse=True)[:4]
        for leader in leaders:
            for char_weight,cap in product((.5,1.,2.),((3000,8000),(10000,20000),(20000,30000))):
                config=dict(leader['training'],char_weight=char_weight,word_max_features=cap[0],char_max_features=cap[1])
                evaluate(config,'feature-weight-and-capacity')
        for c in (best_config['C']/2,best_config['C']*2):
            evaluate(dict(best_config,C=c),'regularization-refinement')
    rows,probs=predict_probabilities(validation,best_model)
    best_thresholds,best_metric,count=select_thresholds(email_probabilities(validation,rows,probs),expected,initial=best_thresholds,fine=True)
    best_metric['brier_score']=float(np.mean((email_probabilities(validation,rows,probs)-expected)**2))
    total_threshold_evaluations+=count
    best_model['threshold']=best_thresholds
    best_model['metadata']['inference_thresholds']=best_thresholds
    best_model['metadata']['threshold_selection']='Validation-only coordinate search; multi-start coarse grid followed by 0.01 refinement.'
    save_model(best_model,output/'best-model.joblib')
    report=dict(dataset=dataset_identity(workspace.manifest),train_ids=[e.email_id for e in train],validation_ids=[e.email_id for e in validation],
                selection='Validation macro-F1, then micro-F1; retain the incumbent on ties. Brier score is diagnostic only. No test metric computed.',baseline=baseline,best=best_metric,
                training=best_config,thresholds=best_thresholds,model_candidates=len(trials),threshold_evaluations=total_threshold_evaluations,
                elapsed_seconds=round(time.perf_counter()-started,3),trials=trials,
                limitation='Many trials on one synthetic validation set can overfit it. Best among tried configurations; not proof of a global optimum or unseen-data performance.')
    replace_json(output/'search-report.json',report)
    return best_model,report,output
