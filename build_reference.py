"""Rebuild aggregate offline benchmarks from user-provided archives.
No full spectra or models are copied into published app. Results are not SpectraStar calibrations.
Usage: python build_reference.py /path/to/archives
"""
import sys, json, zipfile, re
from pathlib import Path
from io import BytesIO
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

SRC=Path(sys.argv[1])
OUT=Path(__file__).parent/'data'/'reference.json'
def stats(y,p):
    return {'accuracy':float(accuracy_score(y,p)), 'balanced_accuracy':float(balanced_accuracy_score(y,p)), 'f1_macro':float(f1_score(y,p,average='macro')), 'confusion':confusion_matrix(y,p,labels=np.unique(y)).tolist(),'classes':list(map(int,np.unique(y)))}
results={}
for name in ['Spect','ds_34']:
    with zipfile.ZipFile(SRC/(name+'.zip')) as z:
        def read(split,kind): return pd.read_csv(z.open(f'{name}_{kind}_{split}.csv'),index_col=0)
        X=read('train','x'); y=read('train','y').iloc[:,0]; V=read('test','x'); v=read('test','y').iloc[:,0]
        assert X.index.equals(y.index) and V.index.equals(v.index) and not set(X.index)&set(V.index)
        model=RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=2,min_samples_leaf=1).fit(X,y)
        res=stats(v,model.predict(V))
        res.update(train=len(X),test=len(V),features=len(X.columns), feature_names=list(X.columns),
                   class_counts=[int((pd.concat([y,v])==i).sum()) for i in sorted(y.unique())],
                   importance=sorted([{'name':k,'value':float(n)} for k,n in zip(X.columns,model.feature_importances_)],key=lambda o:-o['value']),
                   evaluation='Предоставленное авторами случайное разбиение 70/30 после SMOTE. Не независимая проверка по плодам.',
                   source='10.15125/BATH-01459')
        if name=='Spect':
            waves=[int(re.search(r'\d+',c).group()) for c in X.columns]
            res['wavelengths']=waves; res['class_means']=[X.loc[y==i].mean(0).tolist() for i in sorted(y.unique())]
        results[name]=res
with zipfile.ZipFile(SRC/'f7tmmjsc3y-2.zip') as z:
    d=pd.read_excel(BytesIO(z.read('ALL SAMPLES.xlsx')),sheet_name='OTHER FEATURES')
    cols=['ALL BANDS',1069.21,'TEXTURE HSI 1069.21','TEXTURE RGB']
    d=d.dropna(subset=cols+['BANANA CODE','RIPENESS'])
    x=d[cols].to_numpy(); y=d.RIPENESS.astype(int).to_numpy(); g=d['BANANA CODE'].to_numpy()
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
    model=RandomForestClassifier(n_estimators=150,random_state=42,n_jobs=2)
    p=cross_val_predict(model,x,y,groups=g,cv=cv)
    res=stats(y,p)
    res.update(samples=len(d),groups=int(d['BANANA CODE'].nunique()),features=4,feature_names=list(map(str,cols)),class_counts=[int((y==i).sum()) for i in sorted(set(y))],
               evaluation='5-fold StratifiedGroupKFold по BANANA CODE; метки RIPENESS как в файле; признаки RGB и агрегаты HSI, не полный спектр.',
               source='10.17632/f7tmmjsc3y.2')
    results['Mesa']=res
with zipfile.ZipFile(SRC/'sensAIfood_CRAW.zip') as z:
    members=[]
    for n in z.namelist():
        if n.endswith('.csv'):
            with z.open(n) as f: hdr=f.readline().decode('utf-8-sig',errors='replace').strip()
            members.append({'file':n.split('/')[-1],'folder':n.split('/')[0]})
    results['cereals']={'files':members,'source':'10.5281/zenodo.16108496'}
results['sugars']={'source':'10.1255/jnirs.260','instrument':'NIRSystems 6500','range_nm':[1100,2500],'preparation':'Очищенные образцы, диффузное отражение','calibration':63,'validation':22,'metrics':[{'target':'Сахароза','r2':.97,'sep':.78,'n':21},{'target':'Глюкоза','r2':.96,'sep':.21,'n':21},{'target':'Фруктоза','r2':.95,'sep':.16,'n':20},{'target':'Сумма сахаров','r2':.98,'sep':.80,'n':20}]}
OUT.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
for k in ['Spect','ds_34','Mesa']: print(k, {a:results[k][a] for a in ('accuracy','balanced_accuracy','f1_macro')})
