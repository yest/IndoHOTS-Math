"""Verify a completed grouped benchmark and recompute every reported quantity."""
import argparse,csv,hashlib,io,itertools,json,re,unicodedata,zipfile
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix

MODELS=['NB','SVM','LR','IndoBERT','IndoLEM'];SEEDS=[42,43,44]
PAIRS=[(a,b) for a in ['IndoBERT','IndoLEM'] for b in ['NB','SVM','LR']]+[('IndoLEM','IndoBERT')]
def norm(t):return ' '.join(unicodedata.normalize('NFKC',t).casefold().split())
def numeric(t):return re.sub(r'\d+(?:[.,]\d+)*','<num>',norm(t))
def scores(gold,pred):
    p,r,f,_=precision_recall_fscore_support(gold,pred,average='macro',labels=[0,1,2],zero_division=0)
    return dict(Accuracy=float(accuracy_score(gold,pred)),Precision=float(p),Recall=float(r),F1=float(f))

def sign_flip_exact(differences):
    """Inclusive two-sided exact distribution of a sum under whole-family swaps."""
    values=[int(d) for d in differences if d!=0];threshold=abs(sum(values))
    distribution={0:1}
    for d in values:
        next_counts=defaultdict(int)
        for value,count in distribution.items():next_counts[value+d]+=count;next_counts[value-d]+=count
        distribution=dict(next_counts)
    numerator=sum(count for value,count in distribution.items() if abs(value)>=threshold)
    denominator=1<<len(values)
    assert sum(distribution.values())==denominator
    return numerator/denominator,len(values)

def holm(values):
    order=np.argsort(values,kind='stable');out=np.empty(len(values));running=0.
    for rank,index in enumerate(order):
        running=max(running,(len(values)-rank)*values[index]);out[index]=min(1.,running)
    return out

def analyze(path,outdir,prepared=None):
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True);checks=[]
    def check(condition,label):
        if not bool(condition):raise AssertionError(label)
        checks.append(label)
    with zipfile.ZipFile(path) as z:
        check(len(z.namelist())==len(set(z.namelist())),'No duplicate ZIP members');check(z.testzip() is None,'ZIP CRC checks')
        def load(n):return pd.read_csv(io.BytesIO(z.read(n)),keep_default_na=False)
        protocol=json.loads(z.read('protocol.json'));prep=json.loads(z.read('prepared_inputs/metadata/preparation_summary.json'))
        dataset=load('dataset_normalized.csv');enriched=load('prepared_inputs/data/dataset_with_groups.csv')
        check(dataset.sort_index(axis=1).equals(enriched.sort_index(axis=1)),'Normalized data equal prepared grouped snapshot')
        check(len(dataset)==1778 and dataset._row_id.is_unique,'1778 unique record IDs')
        check(dataset.Soal.map(norm).is_unique,'No normalized duplicate questions')
        check(hashlib.sha256(z.read('prepared_inputs/data/IndoHOTS_Math_clean.csv')).hexdigest()==protocol['dataset_sha256'],'Dataset checksum matches protocol')
        if prepared:
            p=Path(prepared)
            for n in z.namelist():
                if n.startswith('prepared_inputs/'):
                    relative=n.removeprefix('prepared_inputs/');check((p/relative).read_bytes()==z.read(n),f'Frozen input unchanged: {relative}')
            check((p/'code/IndoHOTS_Comment6_Grouped.ipynb').read_bytes()==z.read('experiment_notebook.ipynb'),'Notebook equals final prepared version')
        byid=dataset.set_index('_row_id');manifests={};partition_rows=[];overlap=[]
        excluded=load('prepared_inputs/splits/cross_grade_excluded.csv');excluded_ids=set(excluded._row_id)
        check(len(excluded_ids)==1,'Exactly one cross-grade development exclusion')
        for scenario,suffix in [('global',''),('cross_grade','_cross')]:
            manifests[scenario]={}
            for part in ['train','val','test']:
                name=f'df_{part}{suffix}_ids.csv';m=load(name);original=load('prepared_inputs/splits/'+name)
                check(m.equals(original),f'Manifest unchanged: {name}');check(m._row_id.is_unique,f'Unique manifest IDs: {name}')
                selected=byid.loc[m._row_id].reset_index()
                check(selected[m.columns].equals(m),f'Manifest fields match data: {name}')
                manifests[scenario][part]=selected
                partition_rows.append(dict(Scenario=scenario,Partition=part,N=len(m),Families=m.Group_ID.nunique()))
            parts=manifests[scenario]
            union=set.union(*(set(f._row_id) for f in parts.values()))
            check(union==set(dataset._row_id)-(excluded_ids if suffix else set()),f'Scenario coverage: {scenario}')
            for a,b in itertools.combinations(parts,2):
                item=set(parts[a]._row_id)&set(parts[b]._row_id);family=set(parts[a].Group_ID)&set(parts[b].Group_ID)
                normalized=set(parts[a].Soal.map(norm))&set(parts[b].Soal.map(norm));numerical=set(parts[a].Soal.map(numeric))&set(parts[b].Soal.map(numeric))
                check(not item and not family and not normalized and not numerical,f'Partition independence for detected keys: {scenario} {a}/{b}')
                overlap.append(dict(Scenario=scenario,Partition_A=a,Partition_B=b,ID_overlap=len(item),Family_overlap=len(family),Normalized_text_overlap=len(normalized),Numeric_template_overlap=len(numerical)))
        check(manifests['cross_grade']['test'].Kelas.eq(6).all(),'Grade-6-only cross-grade test')
        check(all(~manifests['cross_grade'][p].Kelas.eq(6).any() for p in ['train','val']),'No Grade 6 in development')
        runs=[];perlevel=[];pergrade=[];predictions={};errors=[]
        reported=load('hasil_semua_seed.csv')
        check(len(reported)==30 and not reported.duplicated(['Model','Scenario','Seed']).any(),'All 30 unique benchmark runs')
        for scenario in manifests:
            target=manifests[scenario]['test'].sort_values('_row_id').reset_index(drop=True)
            for model,seed in itertools.product(MODELS,SEEDS):
                name=f'prediksi_{scenario}_{model}_seed{seed}.csv';pred=load(name).sort_values('_row_id').reset_index(drop=True)
                check(pred._row_id.is_unique and len(pred)==len(target),f'Prediction coverage: {name}')
                for col in ['_row_id','Group_ID','Soal','HOTS','Kelas','_label_id']:
                    check(pred[col].tolist()==target[col].tolist(),f'Prediction field {col}: {name}')
                check(set(pred.pred_label_id)<=set([0,1,2]),f'Valid predictions: {name}')
                check(pred.pred_HOTS.tolist()==pred.pred_label_id.map({0:'C4',1:'C5',2:'C6'}).tolist(),f'Predicted label mapping: {name}')
                correct=(pred._label_id==pred.pred_label_id)
                check(pred.correct.astype(str).str.lower().tolist()==correct.astype(str).str.lower().tolist(),f'Correctness flags: {name}')
                score=scores(pred._label_id,pred.pred_label_id);r=dict(Scenario=scenario,Model=model,Seed=seed,N_test=len(pred),**score);runs.append(r)
                original=reported[(reported.Model==model)&(reported.Scenario==scenario)&(reported.Seed==seed)].iloc[0]
                check(all(np.isclose(score[k],original[v],atol=1e-12,rtol=0) for k,v in [('Accuracy','Akurasi'),('Precision','Presisi'),('Recall','Recall'),('F1','F1')]),f'All metrics reproduced: {name}')
                cm=confusion_matrix(pred._label_id,pred.pred_label_id,labels=[0,1,2]);saved_cm=pd.read_csv(io.BytesIO(z.read(f'confusion_{scenario}_{model}_seed{seed}.csv')),index_col=0)
                check(np.array_equal(cm,saved_cm.to_numpy()),f'Confusion matrix reproduced: {name}')
                predictions[(scenario,model,seed)]=pred
                p,r,f,support=precision_recall_fscore_support(pred._label_id,pred.pred_label_id,labels=[0,1,2],zero_division=0)
                for i,label in enumerate(['C4','C5','C6']):perlevel.append(dict(Scenario=scenario,Model=model,Seed=seed,HOTS=label,Precision=p[i],Recall=r[i],F1=f[i],Support=int(support[i])))
                for grade,group in pred.groupby('Kelas'):pergrade.append(dict(Scenario=scenario,Model=model,Seed=seed,Kelas=int(grade),N=len(group),**scores(group._label_id,group.pred_label_id)))
                if scenario=='global' and seed==42:
                    wrong=pred[~correct];counts=wrong.groupby('HOTS').size()
                    errors.append(dict(Model=model,C4=int(counts.get('C4',0)),C5=int(counts.get('C5',0)),C6=int(counts.get('C6',0)),Total=len(wrong),Accuracy=score['Accuracy'],Adjacent_errors=int((abs(wrong._label_id-wrong.pred_label_id)==1).sum()),Two_level_errors=int((abs(wrong._label_id-wrong.pred_label_id)==2).sum())))
        selection=load('checkpoint_selection.csv');check(len(selection)==12,'12 transformer selection records')
        for _,record in selection.iterrows():
            key=(record.Scenario,record.Model,int(record.Seed));h=load(f'validation_history_{record.Model}_{record.Scenario}_seed{record.Seed}.csv')
            evals=h[pd.to_numeric(h.get('eval_f1',pd.Series()),errors='coerce').notna()].copy();evals['eval_f1']=evals.eval_f1.astype(float)
            step=int(record.BestCheckpoint.rsplit('-',1)[1]);selected=evals[evals.step.astype(int)==step]
            check(len(selected)==1,f'Selected checkpoint log: {key}')
            check(np.isclose(float(record.BestValidationF1),evals.eval_f1.max(),atol=1e-12),f'Checkpoint maximizes validation F1: {key}')
            check(np.isclose(selected.eval_f1.iloc[0],float(record.BestValidationF1),atol=1e-12),f'Chosen checkpoint metric: {key}')
            check(np.isclose(float(selected.epoch.iloc[0]),float(record.SelectedEpoch)),f'Chosen checkpoint epoch: {key}')
            check(str(record.CheckpointVerified).lower()=='true',f'Run reports selected-weight verification: {key}')
            check(record.SelectionMetric=='validation_macro_f1',f'Validation-only criterion: {key}')
        all_runs=pd.DataFrame(runs)
        agg=all_runs.groupby(['Scenario','Model']).agg(N_runs=('Seed','size'),N_test=('N_test','first'),**{f'{k}_{stat}':(k,stat) for k in ['Accuracy','Precision','Recall','F1'] for stat in ['mean','std']}).reset_index()
        provided=load('ringkasan_multi_seed.csv')
        for _,row in agg.iterrows():
            saved=provided[(provided.Scenario==row.Scenario)&(provided.Model==row.Model)].iloc[0]
            check(all(np.isclose(row[f'{k}_{s}'],saved[f'{k}_{"sd" if s=="std" else s}'],atol=1e-12,rtol=0) for k in ['Accuracy','Precision','Recall','F1'] for s in ['mean','std']),f'Mean/sample SD reproduced: {row.Scenario}/{row.Model}')
        paired=[]
        for scenario,seed,(a,b) in itertools.product(manifests,SEEDS,PAIRS):
            A=predictions[(scenario,a,seed)];B=predictions[(scenario,b,seed)]
            difference=(A._label_id.eq(A.pred_label_id).astype(int)-B._label_id.eq(B.pred_label_id).astype(int))
            d=difference.groupby(A.Group_ID).sum()
            rawp,n_active=sign_flip_exact(d)
            paired.append(dict(Scenario=scenario,Seed=seed,Model_A=a,Model_B=b,N=len(A),Test_families=len(d),Nonzero_family_differences=n_active,Accuracy_A=float(A._label_id.eq(A.pred_label_id).mean()),Accuracy_B=float(B._label_id.eq(B.pred_label_id).mean()),Accuracy_Difference_A_minus_B=float(difference.mean()),P_raw=rawp))
        paired=pd.DataFrame(paired);check(len(paired)==42,'42 family-level sign-flip comparisons')
        paired['P_Holm_42']=holm(paired.P_raw.to_numpy());paired['Reject_Holm_0_05']=paired.P_Holm_42<.05
        all_runs.to_csv(out/'recomputed_all_runs.csv',index=False);agg.to_csv(out/'recomputed_summary.csv',index=False)
        pd.DataFrame(perlevel).to_csv(out/'per_label_all_runs.csv',index=False)
        pl=pd.DataFrame(perlevel).groupby(['Scenario','Model','HOTS']).agg(F1_mean=('F1','mean'),F1_sd=('F1','std'),Support=('Support','first')).reset_index();pl.to_csv(out/'per_label_summary.csv',index=False)
        pg=pd.DataFrame(pergrade).groupby(['Scenario','Model','Kelas']).agg(Accuracy_mean=('Accuracy','mean'),Accuracy_sd=('Accuracy','std'),N=('N','first')).reset_index();pg.to_csv(out/'per_grade_summary.csv',index=False)
        pd.DataFrame(errors).to_csv(out/'seed42_global_errors.csv',index=False)
        pd.DataFrame(partition_rows).to_csv(out/'partition_sizes_and_families.csv',index=False);pd.DataFrame(overlap).to_csv(out/'overlap_checks.csv',index=False)
        paired.to_csv(out/'paired_family_sign_flip_42.csv',index=False)
        group=dataset.assign(Characters=dataset.Soal.str.len(),Words=dataset.Soal.map(lambda t:len(t.split())))
        lengths=group.groupby('HOTS').agg(N=('Soal','size'),Mean_characters=('Characters','mean'),Mean_words=('Words','mean')).reset_index()
        lengths=pd.concat([lengths,pd.DataFrame([dict(HOTS='All',N=len(group),Mean_characters=group.Characters.mean(),Mean_words=group.Words.mean())])],ignore_index=True);lengths.to_csv(out/'dataset_lengths.csv',index=False)
        dataset.groupby(['Kelas','HOTS']).size().unstack(fill_value=0).to_csv(out/'grade_label_composition.csv')
        error_common=set.intersection(*(set(predictions[('global',m,42)].loc[lambda r:r._label_id!=r.pred_label_id,'_row_id']) for m in ['SVM','IndoBERT','IndoLEM']))
        report=dict(status='PASS',source_archive=Path(path).name,archive_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),checks_passed=len(checks),checks=checks,N_items=len(dataset),label_counts=dataset.HOTS.value_counts().to_dict(),grade_counts=dataset.Kelas.value_counts().sort_index().to_dict(),selection_epoch_range=[float(selection.SelectedEpoch.min()),float(selection.SelectedEpoch.max())],training_last_epoch_range=[float(selection.LastEpoch.min()),float(selection.LastEpoch.max())],all_three_seed42_common_errors=sorted(error_common),group_tests='Exact two-sided whole-family sign-flip of summed correctness differences; DP enumerates exact integer null distribution; all 42 Holm-adjusted as one family; conditional on independent detected families and within-family exchangeability of model assignments; no macro-F1 or across-seed-mean significance claim.',weights_independently_reverified=False,weights_note='Weight files are not in the archive; reported CheckpointVerified flags and validation histories were checked, not model weight bytes.',environment=json.loads(z.read('environment.json')))
        (out/'verification_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='checks'},indent=2,ensure_ascii=False))
        print(agg[['Scenario','Model','F1_mean','F1_std']].to_string(index=False));print('\nGROUP TESTS');print(paired[['Scenario','Seed','Model_A','Model_B','P_Holm_42','Reject_Holm_0_05']].to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('outdir');p.add_argument('--prepared');a=p.parse_args();analyze(a.archive,a.outdir,a.prepared)
