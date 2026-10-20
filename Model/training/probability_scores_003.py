"""Numpy-only detached predicted-score class likelihoods and diagnostics.

These are probabilities of the supplied dataset image-class labels conditional
on model-predicted scores. They are not causal probabilities, physical severity
calibration, or probabilities calibrated on an independent clinical population.
No images, mask models, checkpoints, or ground-truth scores are modified here.
"""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import numpy as np

FACTORS = ('C', 'F', 'G', 'D')
DESIGN_WEIGHTS = {'C':5.3907350237794,'F':2.3103150101911716,
                  'G':2.3103150101911716,'D':0.7701050033970571}
HEAD_NAMES = ('C_score_conditional','F_score_conditional','G_score_conditional',
              'D_score_conditional','weighted_sum','joint_linear','joint_quadratic')
SCHEMA = 'eafd.detached_predicted_score_class_likelihoods.v1'
PROBABILITY_SEMANTICS = 'P(dataset image_class=1 | model-predicted score features)'


def _canonical_sha(value):
    raw=json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,
                   allow_nan=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def _source_ref():
    p=Path(__file__).resolve();raw=p.read_bytes()
    return {'path':str(p),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}


def _weights(weights):
    if not isinstance(weights,dict) or set(weights)!=set(FACTORS):
        raise ValueError('Exact CFGD design factor_weights dict is required')
    if any(isinstance(weights[f],(bool,np.bool_)) or not isinstance(weights[f],(int,float,np.integer,np.floating))
           or float(weights[f])!=DESIGN_WEIGHTS[f] for f in FACTORS):
        raise ValueError('Fixed designed factor weights cannot be refit or changed')
    return {f:float(weights[f]) for f in FACTORS}


def _reference(value,name):
    if not isinstance(value,dict) or not isinstance(value.get('path'),str) or not value['path']:
        raise ValueError(name+' must contain an actual artifact path')
    digest=value.get('sha256');size=value.get('bytes')
    if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError(name+' must contain a raw SHA256')
    if type(size) is not int or size<=0:
        raise ValueError(name+' must contain a positive raw byte count')
    return {k:value[k] for k in ('path','sha256','bytes')}


def _scores(values):
    if hasattr(values,'detach'):
        raise TypeError('Pass detached CPU numpy predicted scores; no tensor graph is accepted')
    if np.asarray(values).dtype.kind=='b':
        raise ValueError('Predicted reference scores must be numeric regression outputs, not booleans')
    a=np.asarray(values,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=4 or len(a)==0 or not np.all(np.isfinite(a)):
        raise ValueError('Nonempty finite predicted_scores[N,4] required')
    if np.any((a<0)|(a>1)):
        raise ValueError('Predicted CFGD reference indices must be in0..1')
    return a


def _labels(values,n):
    a=np.asarray(values)
    if a.shape!=(n,) or a.dtype.kind not in 'iu' or a.dtype.kind=='b' or not np.all((a==0)|(a==1)):
        raise ValueError('Integer image_class[N] values0/1 required')
    return a.astype(np.float64)


def _membership(sample_ids,ancestor_groups,n):
    ids=list(sample_ids);groups=list(ancestor_groups)
    if len(ids)!=n or any(not isinstance(x,str) or not x for x in ids) or len(set(ids))!=n:
        raise ValueError('Unique nonempty actual sample IDs required')
    if len(groups)!=n:
        raise ValueError('Per-sample source ancestor groups required')
    result=[]
    for row in groups:
        if isinstance(row,str):
            raise ValueError('Each ancestor row must be a group sequence, not a string')
        gs=list(row)
        if not gs or any(not isinstance(g,str) or not g for g in gs) or len(set(gs))!=len(gs):
            raise ValueError('Unique nonempty per-row ancestor groups required')
        result.append(sorted(gs))
    return ids,result


def _split(values,n,wanted):
    a=[values]*n if isinstance(values,str) else list(values)
    if len(a)!=n or any(v!=wanted for v in a):
        raise ValueError('Only the declared '+wanted+' split can be used here')
    return a


def _sigmoid(z):
    z=np.clip(np.asarray(z,dtype=np.float64),-700.,700.);out=np.empty_like(z);pos=z>=0
    out[pos]=1/(1+np.exp(-z[pos]));e=np.exp(z[~pos]);out[~pos]=e/(1+e)
    return out


def _raw_features(name,scores,weights):
    if name in HEAD_NAMES[:4]:
        x=scores[:,HEAD_NAMES.index(name)]
        return np.column_stack((x,x*x,x*x*x))
    if name=='weighted_sum':
        w=np.asarray([weights[f] for f in FACTORS]);x=np.sum(scores*w[None,:],axis=1)/math.fsum(weights.values())
        return np.column_stack((x,x*x,x*x*x))
    if name=='joint_linear':
        return scores.copy()
    if name=='joint_quadratic':
        # Four linear + four square + six pairwise terms; no redundant sum feature.
        return np.column_stack([scores]+[scores[:,i]**2 for i in range(4)]+
                               [scores[:,i]*scores[:,j] for i in range(4) for j in range(i+1,4)])
    raise ValueError('Unknown likelihood head '+str(name))


def _objective(x,y,beta,l2):
    z=np.einsum('ij,j->i',x,beta,optimize=False)
    return float(np.mean(np.logaddexp(0,z)-y*z)+.5*l2*np.dot(beta[1:],beta[1:]))


def _fit_logistic(raw,y,l2,max_steps,tolerance):
    mean=raw.mean(axis=0);std=raw.std(axis=0);constant=std<=1e-12
    scale=np.where(constant,1.,std);x=np.column_stack((np.ones(len(raw)),(raw-mean)/scale))
    beta=np.zeros(x.shape[1]);prior=float(y.mean());beta[0]=math.log(prior/(1-prior))
    penalty=np.ones(len(beta))*l2;penalty[0]=0.;loss=_objective(x,y,beta,l2)
    converged=False;reason='max_steps';steps=0;backtracks=0;gradient_inf=None
    for step in range(max_steps):
        p=_sigmoid(np.einsum('ij,j->i',x,beta,optimize=False));grad=np.einsum('ij,i->j',x,p-y,optimize=False)/len(y)+penalty*beta
        gradient_inf=float(np.max(np.abs(grad)))
        if gradient_inf<tolerance:
            converged=True;reason='gradient_tolerance';break
        curvature=p*(1-p)
        hessian=np.einsum('ni,nj,n->ij',x,x,curvature,optimize=False)/len(y)+np.diag(penalty)
        # Numerical solve jitter is not an objective/intercept penalty.
        direction=np.linalg.solve(hessian+np.eye(len(beta))*1e-10,grad)
        if not np.all(np.isfinite(direction)):
            raise FloatingPointError('Nonfinite Newton update')
        rate=1.;accepted=False;descent=float(np.sum(grad*direction))
        for _ in range(40):
            candidate=beta-rate*direction;candidate_loss=_objective(x,y,candidate,l2)
            if math.isfinite(candidate_loss) and candidate_loss<=loss-1e-4*rate*descent+1e-14:
                accepted=True;break
            rate*=.5;backtracks+=1
        if not accepted:
            reason='line_search_stopped';break
        change=float(np.max(np.abs(candidate-beta)));improvement=loss-candidate_loss
        beta=candidate;loss=candidate_loss;steps=step+1
        if change<tolerance and improvement<tolerance:
            converged=True;reason='step_tolerance';break
    final_gradient=np.einsum('ij,i->j',x,_sigmoid(np.einsum('ij,j->i',x,beta,optimize=False))-y,optimize=False)/len(y)+penalty*beta
    gradient_inf=float(np.max(np.abs(final_gradient)))
    if gradient_inf<tolerance:
        converged=True;reason='gradient_tolerance'
    if not np.all(np.isfinite(beta)) or not math.isfinite(loss):
        raise FloatingPointError('Nonfinite fitted likelihood coefficients')
    return {'coefficients_intercept_first':beta.tolist(),'feature_mean':mean.tolist(),
            'feature_scale':scale.tolist(),'constant_feature_columns':np.flatnonzero(constant).tolist(),
            'objective':'mean binary logistic NLL +0.5*l2*sum(nonintercept coefficients squared)',
            'l2':float(l2),'intercept_penalized':False,'optimizer':'damped Newton with Armijo backtracking',
            'max_steps':int(max_steps),'gradient_and_step_tolerance':float(tolerance),'steps':steps,'converged':converged,'stop_reason':reason,
            'gradient_infinity_norm':gradient_inf,'final_mean_objective':loss,
            'backtracking_steps':backtracks,'class_balancing_or_resampling':False}


def _row_weights(groups):
    counts={}
    for gs in groups:
        for g in gs:counts[g]=counts.get(g,0)+1
    # Multi-parent rows receive averaged inverse frequency, a descriptive reweighting.
    # This does not turn connected composites into independent physical specimens.
    return np.asarray([sum(1/counts[g] for g in gs)/len(gs) for gs in groups],dtype=np.float64)


def _weighted_quantiles(v,w,quantiles):
    order=np.argsort(v,kind='mergesort');v=v[order];w=w[order];c=np.cumsum(w)
    return [float(v[min(int(np.searchsorted(c,q*c[-1],side='left')),len(v)-1)]) for q in quantiles]


def _distribution(v,w,edges):
    if len(v)==0:
        return {'n':0,'available':False,'mean':None,'variance_population':None,'quantiles':None,
                'histogram_counts':[0]*(len(edges)-1),'histogram_edges':edges.tolist()}
    w=w/w.sum();mean=float(np.sum(w*v));delta=v-mean;var=float(np.sum(w*(delta*delta)));std=math.sqrt(max(var,0))
    bins=np.minimum(np.searchsorted(edges,v,side='right')-1,len(edges)-2)
    bins=np.clip(bins,0,len(edges)-2)
    mass=np.bincount(bins,weights=w,minlength=len(edges)-1)
    return {'n':int(len(v)),'available':True,'min':float(v.min()),'max':float(v.max()),
            'mean':mean,'variance_population':var,'std_population':std,
            'skewness':float(np.sum(w*(delta**3))/(std**3)) if std>1e-12 else None,
            'excess_kurtosis':float(np.sum(w*(delta**4))/(var*var)-3) if var>1e-24 else None,
            'constant':bool(np.all(v==v[0])),'zero_count':int((v==0).sum()),'one_count':int((v==1).sum()),
            'quantile_levels':[0,.05,.25,.5,.75,.95,1],
            'quantiles':np.quantile(v,[0,.05,.25,.5,.75,.95,1]).tolist(),
            'weighted_step_quantiles':_weighted_quantiles(v,w,[0,.05,.25,.5,.75,.95,1]),
            'histogram_edges':edges.tolist(),'histogram_counts':np.bincount(bins,minlength=len(edges)-1).astype(int).tolist(),
            'histogram_weighted_mass':mass.tolist()}


def summarize_score_distributions(scores,image_class,available=None,*,field_names=FACTORS,
                                  field_ranges=None,ancestor_groups=None,group_weighted=False):
    """Descriptive distributions; null GT must have an explicit false availability mask.

    Pass GT and predictions in separate calls. This function never learns a
    probability from GT factor scores, nor imputes unobserved negative C to0.
    """
    a=np.asarray(scores,dtype=np.float64)
    if a.ndim!=2 or len(a)==0 or a.shape[1]!=len(field_names):
        raise ValueError('Nonempty score matrix and exact field_names required')
    y=_labels(image_class,len(a));names=list(field_names)
    if len(set(names))!=len(names):raise ValueError('Unique field names required')
    mask=np.ones(a.shape,dtype=bool) if available is None else np.asarray(available)
    if mask.shape!=a.shape or mask.dtype.kind!='b':raise ValueError('Boolean availability matrix required')
    if not np.all(np.isfinite(a[mask])):raise ValueError('Observed scores must be finite; null must be unobserved')
    if group_weighted and ancestor_groups is None:raise ValueError('Ancestor groups required for grouped statistics')
    if ancestor_groups is not None:
        _,gs=_membership([str(i) for i in range(len(a))],ancestor_groups,len(a))
    weights=_row_weights(gs) if group_weighted else np.ones(len(a))
    ranges=field_ranges or {name:(0.,1.) for name in names};out={}
    for c in (0,1):
        sel=y==c;stats={}
        for j,name in enumerate(names):
            low,high=map(float,ranges[name])
            if not math.isfinite(low) or not math.isfinite(high) or high<=low:raise ValueError('Finite increasing field range required')
            valid=sel&mask[:,j];v=a[valid,j]
            if np.any((v<low)|(v>high)):raise ValueError('Observed score outside declared range for '+name)
            stats[name]=_distribution(v,weights[valid],np.linspace(low,high,11))
            stats[name]['unobserved_count']=int((sel&~mask[:,j]).sum())
        out[str(c)]={'rows':int(sel.sum()),'fields':stats,
                     'unique_ancestor_groups':len({g for i in np.flatnonzero(sel) for g in gs[i]}) if ancestor_groups is not None else None}
    return {'schema':'eafd.descriptive_score_distributions.v1','class_stats':out,'group_weighted':bool(group_weighted),
            'weighting':'mean inverse ancestor sample frequency' if group_weighted else 'one sample one vote',
            'probability_fit_performed':False,'GT_and_predictions_must_be_reported_separately':True,
            'independent_source_sample_count_or_calibration_proof_claimed':False}


def fit_probability_bundle(predicted_scores,image_class,sample_ids,ancestor_groups,*,split,
                           factor_weights,dataset_label_ref,regressor_ref,seed=0,l2=1e-3,
                           max_steps=500,tolerance=1e-8):
    """Fit all heads only on detached model predictions from declared training IDs.

    Caller must bind all90000 actual train records to the frozen selected score
    regressor. Validation affects neither these fits nor probability selection.
    """
    a=_scores(predicted_scores);y=_labels(image_class,len(a));ids,gs=_membership(sample_ids,ancestor_groups,len(a));_split(split,len(a),'train')
    w=_weights(factor_weights);n0=int((y==0).sum());n1=int((y==1).sum())
    if not n0 or not n1:raise ValueError('Both image classes are required to fit likelihood heads')
    if isinstance(l2,(bool,np.bool_)) or isinstance(tolerance,(bool,np.bool_)) or not math.isfinite(l2) or l2<=0 or type(max_steps) is not int or not 1<=max_steps<=500 or not math.isfinite(tolerance) or tolerance<=0:
        raise ValueError('Positive finite l2/tolerance and1..500 Newton steps required')
    if type(seed) is not int:raise ValueError('Integer seed metadata required')
    label_ref=_reference(dataset_label_ref,'dataset_label_ref');model_ref=_reference(regressor_ref,'regressor_ref')
    heads={name:_fit_logistic(_raw_features(name,a,w),y,float(l2),max_steps,float(tolerance)) for name in HEAD_NAMES}
    members=sorted([[ids[i],int(y[i]),gs[i]] for i in range(len(a))],key=lambda r:r[0])
    return {'schema':SCHEMA,'created_at_utc':datetime.now(timezone.utc).isoformat(),
            'primary_head':'joint_quadratic','prediction_keys':list(HEAD_NAMES)+['primary_probability'],
            'factor_order':list(FACTORS),'factor_weights':w,'weighted_sum_range':[0,math.fsum(w.values())],
            'weighted_sum_feature_normalized_by':math.fsum(w.values()),
            'probability_semantics':PROBABILITY_SEMANTICS,'fitting_status':'FIT_ON_TRAIN_NOT_YET_EVALUATED_ON_SOURCE_HELDOUT',
            'source_heldout_evaluation_performed':False,
            'evaluation_status':'DEVELOPMENT_VALIDATION_NOT_INDEPENDENT_TEST',
            'independent_probability_calibration_claimed':False,'causal_probabilities_claimed':False,
            'negative_C_GT_observed_or_imputed':False,'all_factor_features_are_model_predictions':True,
            'negative_C_conditional_probability_caveat':'C predictions are usable as model evidence on class0 images; class0 C intensity GT is unobserved, so this is not probability conditional on verified true C intensity.',
            'reference_prior':n1/len(a),'reference_prior_definition':'Unweighted actual training dataset image-class mixture; deployment prevalence unknown.',
            'train_counts':{'total':len(a),'class0':n0,'class1':n1},
            'train_sample_ids':[r[0] for r in members],
            'train_ancestor_groups':sorted({g for row in gs for g in row}),
            'train_membership_class_and_ancestors':members,'train_membership_canonical_sha256':_canonical_sha(members),
            'train_prediction_and_label_canonical_sha256':_canonical_sha([[ids[i],a[i].tolist(),int(y[i])] for i in np.argsort(np.asarray(ids))]),
            'dataset_label_ref':label_ref,'frozen_selected_score_regressor_ref':model_ref,
            'artifact_reference_bytes_verified_by_this_module':False,'caller_raw_reference_verification_required':True,
            'score_regressor_gradient_updated':False,'validation_fit_or_selection_performed':False,
            'seed_metadata':seed,'fit_is_deterministic_given_predictions_and_membership':True,'numeric_contractions':'explicit numpy einsum/sum; no BLAS matmul','sigmoid_logit_clip_range':[-700,700],'heads':heads,
            'training_predicted_score_distribution':summarize_score_distributions(a,y.astype(int),ancestor_groups=gs),
            'code_ref':_source_ref()}


def predict_probability_bundle(bundle,predicted_scores):
    a=_scores(predicted_scores)
    if bundle.get('schema')!=SCHEMA or bundle.get('factor_order')!=list(FACTORS) or bundle.get('primary_head')!='joint_quadratic':
        raise ValueError('Unsupported probability bundle contract')
    w=_weights(bundle['factor_weights'])
    if set(bundle['heads'])!=set(HEAD_NAMES):raise ValueError('Exact seven likelihood heads required')
    out={}
    for name in HEAD_NAMES:
        head=bundle['heads'][name];raw=_raw_features(name,a,w);mean=np.asarray(head['feature_mean'],dtype=float);scale=np.asarray(head['feature_scale'],dtype=float);beta=np.asarray(head['coefficients_intercept_first'],dtype=float)
        if mean.shape!=(raw.shape[1],) or scale.shape!=mean.shape or beta.shape!=(raw.shape[1]+1,) or not np.all(np.isfinite(mean)) or not np.all(np.isfinite(scale)) or np.any(scale<=0) or not np.all(np.isfinite(beta)):
            raise ValueError('Invalid finite fitted head dimensions/scaling')
        out[name]=_sigmoid(beta[0]+np.einsum('ij,j->i',(raw-mean)/scale,beta[1:],optimize=False))
    out['primary_probability']=out['joint_quadratic'].copy()
    return out


def _binary_metrics(prob,y,weights,threshold):
    w=np.asarray(weights,dtype=float)
    if w.shape!=y.shape or not np.all(np.isfinite(w)) or np.any(w<=0):raise ValueError('Positive finite metric weights required')
    if np.any(~np.isfinite(prob)) or np.any((prob<0)|(prob>1)):raise ValueError('Finite0..1 class probabilities required')
    total=float(w.sum());pos=float(np.sum(w*(y==1)));neg=total-pos;pred=prob>=threshold
    tp=float(np.sum(w*((y==1)&pred)));fp=float(np.sum(w*((y==0)&pred)));tn=float(np.sum(w*((y==0)&~pred)));fn=float(np.sum(w*((y==1)&~pred)))
    clip=np.clip(prob,1e-12,1-1e-12);brier=float(np.sum(w*((prob-y)**2))/total);logloss=float(-np.sum(w*(y*np.log(clip)+(1-y)*np.log1p(-clip)))/total)
    # Exact tied-score pair ranking; all equal probabilities produce AUROC0.5.
    order=np.argsort(prob,kind='mergesort');p=prob[order];yy=y[order];ww=w[order];starts=np.r_[0,np.flatnonzero(np.diff(p)!=0)+1]
    pw=np.add.reduceat(ww*(yy==1),starts);nw=np.add.reduceat(ww*(yy==0),starts)
    auc=float(np.sum(pw*(np.cumsum(nw)-nw+.5*nw))/(pos*neg)) if pos>0 and neg>0 else None
    def ap_for(cls):
        scores=prob if cls==1 else 1-prob;target=y==cls;positive=float(np.sum(w*target))
        if positive<=0:return None
        order=np.argsort(-scores,kind='mergesort');sc=scores[order];tw=w[order];t=target[order];st=np.r_[0,np.flatnonzero(np.diff(sc)!=0)+1]
        hits=np.add.reduceat(tw*t,st);allw=np.add.reduceat(tw,st);cumhit=np.cumsum(hits);precision=cumhit/np.cumsum(allw)
        return float(np.sum((hits/positive)*precision))
    bins=np.minimum((prob*10).astype(int),9);reliability=[];ece=0.;mce=0.
    for b in range(10):
        select=bins==b;mass=float(w[select].sum())
        mp=float(np.sum(w[select]*prob[select])/mass) if mass else None;rate=float(np.sum(w[select]*y[select])/mass) if mass else None
        gap=abs(mp-rate) if mass else None
        if mass:ece+=mass/total*gap;mce=max(mce,gap)
        reliability.append({'bin':b,'lower':b/10,'upper':(b+1)/10,'right_endpoint_inclusive':b==9,
                            'count':int(select.sum()),'weight':mass,'mean_probability':mp,'observed_class1_fraction':rate,'absolute_gap':gap})
    recall1=tp/pos if pos else None;recall0=tn/neg if neg else None
    return {'n':len(y),'weighted_class1_fraction':pos/total,'brier':brier,'logloss':logloss,'AUROC':auc,
            'AUPRC_definition':'Average precision with score ties grouped; stepwise precision-recall integral',
            'AUPRC_class1':ap_for(1),'AUPRC_class0':ap_for(0),'accuracy':(tp+tn)/total,
            'balanced_accuracy':.5*(recall1+recall0) if recall1 is not None and recall0 is not None else None,
            'precision_class1':tp/(tp+fp) if tp+fp else None,'recall_class1':recall1,
            'precision_class0':tn/(tn+fn) if tn+fn else None,'recall_class0':recall0,
            'confusion_weighted':{'TP':tp,'FP':fp,'TN':tn,'FN':fn},
            'confusion_counts':{'TP':int(((y==1)&pred).sum()),'FP':int(((y==0)&pred).sum()),'TN':int(((y==0)&~pred).sum()),'FN':int(((y==1)&~pred).sum())},
            'threshold':float(threshold),'threshold_is_clinical_or_validation_fitted':False,
            'ECE_10_fixed_bins':ece,'MCE_10_fixed_bins':mce,'reliability_10_fixed_bins':reliability,
            'degenerate_class_counts':{'class0':int((y==0).sum()),'class1':int((y==1).sum()),'both_classes_present':bool(pos>0 and neg>0)},
            'sigmoid_logit_clip_range':[-700,700],'logloss_clip_epsilon':1e-12,'nonfinite_metrics_emitted':False}


def evaluate_probability_bundle(bundle,predicted_scores,image_class,sample_ids,ancestor_groups,*,
                                split='validation',threshold=.5,group_weighted=False):
    """Evaluate frozen train-only likelihoods without any calibration/selection fit."""
    a=_scores(predicted_scores);y=_labels(image_class,len(a));ids,gs=_membership(sample_ids,ancestor_groups,len(a));_split(split,len(a),'validation')
    if not math.isfinite(threshold) or threshold!=.5:raise ValueError('Fixed0.5 reference threshold required; no validation threshold selection')
    ids_overlap=set(ids)&set(bundle['train_sample_ids']);groups=sorted({g for row in gs for g in row});group_overlap=set(groups)&set(bundle['train_ancestor_groups'])
    if ids_overlap or group_overlap:raise ValueError('Training/validation sample or source ancestors overlap')
    probabilities=predict_probability_bundle(bundle,a);ones=np.ones(len(a));metrics={name:_binary_metrics(p,y,ones,threshold) for name,p in probabilities.items()}
    prior=float(bundle['reference_prior']);baseline=_binary_metrics(np.full(len(a),prior),y,ones,threshold)
    perclass_groups={str(c):len({g for i in np.flatnonzero(y==c) for g in gs[i]}) for c in (0,1)}
    result={'schema':'eafd.predicted_score_likelihood_development_validation.v1',
            'status':'DEVELOPMENT_SOURCE_HELDOUT_VALIDATION_ONLY',
            'fit_evaluation_scope':'FIT_ON_TRAIN_VALIDATED_ON_SOURCE_HELDOUT_DEVELOPMENT_ONLY',
            'source_heldout_evaluation_performed':True,'counts':{'total':len(a),'class0':int((y==0).sum()),'class1':int((y==1).sum())},
            'primary_head':bundle['primary_head'],'probability_semantics':PROBABILITY_SEMANTICS,
            'natural_train_reference_prior':prior,'head_metrics':metrics,'constant_train_prior_baseline':baseline,
            'AP_random_ranking_reference':{'class1':float(y.mean()),'class0':float(1-y.mean())},
            'validation_sample_ids':sorted(ids),'validation_ancestor_groups':groups,'unique_ancestor_groups_by_class':perclass_groups,
            'validation_membership_canonical_sha256':_canonical_sha(sorted([[ids[i],int(y[i]),gs[i]] for i in range(len(a))],key=lambda r:r[0])),
            'training_sample_or_ancestor_overlap_count':0,'validation_refit_or_parameter_selection_performed':False,
            'independent_probability_calibration_or_independent_test_claimed':False,
            'score_checkpoint_selected_using_this_development_validation_may_have_selection_bias':True,
            'small_group_caveat':'Actual released validation class0 contains only3 physical specimen groups;500 augmentation rows are not500 independent specimen outcomes.',
            'source_render_and_native_resolution_shortcuts_not_excluded_by_this_evaluation':True,
            'validation_predicted_score_distribution':summarize_score_distributions(a,y.astype(int),ancestor_groups=gs),
            'code_ref':_source_ref()}
    if group_weighted:
        wg=_row_weights(gs)
        result['ancestor_frequency_reweighted_diagnostic_only']={name:_binary_metrics(p,y,wg,threshold) for name,p in probabilities.items()}
        result['reweighting_caveat']='Averaged inverse ancestor-frequency weights alter the sample mixture; do not imply source independence or a deployment prevalence.'
    return result
