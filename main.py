from pathlib import Path
from interpretation import analyze_interpretation, rms, labels
from io import BytesIO, StringIO
import re, json, zipfile
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR, SVC
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

ROOT=Path(__file__).parent
app=FastAPI(title="SmartFresh Banana NIR", version="0.3.0")
app.mount("/static",StaticFiles(directory=ROOT/"static"),name="static")
MAX_BYTES=15*1024*1024
MAX_SAMPLES=2000
MAX_COLS=2500
RANGE=(1100.,2200.)

@app.get("/")
def index(): return FileResponse(ROOT/"static"/"index.html")
@app.get("/health")
def health(): return {"status":"ok"}

def number(s):
    try:
        v=float(str(s).strip().lower().replace("nm","").replace("нм","").replace(",","."))
        return v if np.isfinite(v) else None
    except (ValueError,TypeError): return None

def read_table(blob,name):
    if not blob or len(blob)>MAX_BYTES: raise ValueError("Файл пуст или превышает 15 МБ.")
    if name.lower().endswith(".xlsx"):
        with zipfile.ZipFile(BytesIO(blob)) as z:
            if sum(i.file_size for i in z.infolist())>100*1024*1024: raise ValueError("Слишком большой распакованный XLSX.")
        df=pd.read_excel(BytesIO(blob),engine="openpyxl")
    elif name.lower().endswith((".csv",".txt",".tsv")):
        for enc in ("utf-8-sig","cp1251","utf-16"):
            try: raw=blob.decode(enc); break
            except UnicodeError: continue
        else: raise ValueError("Не удалось распознать кодировку.")
        df=pd.read_csv(StringIO(raw),sep=None,engine="python",dtype=str)
    else: raise ValueError("Поддерживаются CSV, TSV, TXT и XLSX.")
    if df.empty: raise ValueError("В таблице нет данных.")
    if df.shape[0]>5000 or df.shape[1]>MAX_COLS: raise ValueError("Таблица слишком велика для MVP.")
    df.columns=[str(c).strip() for c in df.columns]
    return df

def convert_numeric(df):
    return df.apply(lambda s: pd.to_numeric(s.astype(str).str.strip().str.replace(",",".",regex=False),errors="coerce")).to_numpy(dtype=float)

def matrix(df):
    # Wide: one row per spectrum and numeric wavelength headings.
    cols=[(number(c),c) for c in df.columns if number(c) is not None and 650<=number(c)<=2700]
    if len(cols)>=8:
        cols=sorted(cols); w=np.asarray([a for a,b in cols]); x=convert_numeric(df[[b for a,b in cols]])
        meta=df.drop(columns=[b for a,b in cols]).reset_index(drop=True)
    else:
        # Vertical export: wavelength column + one or more sample columns.
        first=df.columns[0]
        wc=convert_numeric(df[[first]]).ravel()
        if len(wc)<8 or not np.isfinite(wc).all() or np.any((wc<650)|(wc>2700)):
            raise ValueError("Не найдены длины волн (нм). Используйте шаблон CSV: строки образцов, столбцы 1100, 1106, ... либо длины волн в первом столбце.")
        other=list(df.columns[1:])
        if not other: raise ValueError("Нет столбцов спектрального сигнала.")
        order=np.argsort(wc); w=wc[order]; x=convert_numeric(df[other]).T[:,order]
        meta=pd.DataFrame({"sample_id":other})
    if len(x)>MAX_SAMPLES: raise ValueError("Допустимо не более 2000 спектров.")
    if len(w)!=len(np.unique(w)): raise ValueError("Повторяющиеся длины волн.")
    if not np.isfinite(x).all(): raise ValueError("Спектры содержат пропуски или нечисловые значения.")
    return w,x,meta

def select_range(w,x,lo,hi):
    if not (RANGE[0]<=lo<hi<=RANGE[1]): raise ValueError("Для SpectraStar 2200 выберите диапазон внутри 1100–2200 нм.")
    mask=(w>=lo)&(w<=hi)
    if mask.sum()<8: raise ValueError("В выбранном диапазоне меньше 8 спектральных точек.")
    return w[mask],x[:,mask]

def signal(x,kind):
    if kind=="raw" or kind=="absorbance": return x.copy()
    if kind not in ("reflectance","percent"): raise ValueError("Неизвестная единица сигнала.")
    a=x/(100 if kind=="percent" else 1)
    if np.any(a<=0) or np.any(a>1.05): raise ValueError("Для перевода отражения в A требуется положительный R, укажите верные единицы.")
    return -np.log10(a)

class Prep(BaseEstimator,TransformerMixin):
    def __init__(self,method="raw",step=1.):
        self.method=method; self.step=step
    def fit(self,X,y=None):
        self.ref_=np.mean(X,axis=0)
        return self
    def transform(self,X):
        z=np.asarray(X,dtype=float).copy()
        if self.method not in ("raw","SNV","MSC","SG","D1","D2","SNV+D1"): raise ValueError("Неизвестный метод обработки.")
        if self.method.startswith("SNV"):
            sd=z.std(axis=1,keepdims=True)
            if np.any(sd<1e-12): raise ValueError("SNV: обнаружен постоянный спектр.")
            z=(z-z.mean(axis=1,keepdims=True))/sd
        if self.method=="MSC":
            ref=self.ref_; rc=ref-ref.mean(); denom=np.dot(rc,rc)
            if denom<1e-24: raise ValueError("MSC: постоянный эталон.")
            slope=(z-z.mean(axis=1,keepdims=True))@rc/denom
            if np.any(np.abs(slope)<1e-12): raise ValueError("MSC: нулевой наклон.")
            z=(z-(z.mean(1)-slope*ref.mean())[:,None])/slope[:,None]
        if self.method in ("SG","D1","D2","SNV+D1"):
            win=min(11,z.shape[1] if z.shape[1]%2 else z.shape[1]-1)
            z=savgol_filter(z,win,2,deriv=2 if self.method=="D2" else 1 if "D1" in self.method else 0,delta=self.step,axis=1)
        return z

def uniform_grid(w,x,method):
    if method not in ("SG","D1","D2","SNV+D1"): return w,x
    step=float(np.median(np.diff(w)))
    if np.max(np.diff(w))>3*step: raise ValueError("Для SG спектр имеет большие разрывы сетки. Выберите непрерывный диапазон.")
    grid=np.linspace(w[0],w[-1],len(w))
    return grid,np.array([np.interp(grid,w,row) for row in x])

def samples(meta,n):
    for k in ("sample_id","Sample","sample","ID","id","Образец"):
        if k in meta: return meta[k].fillna("").astype(str).tolist()
    return [f"Спектр {i+1}" for i in range(n)]

def fnum(v): return float(v) if np.isfinite(v) else None

def clean_error(e): raise HTTPException(422,detail=str(e))
async def upload(f): return await f.read(MAX_BYTES+1)

@app.post("/api/inspect")
async def inspect(file:UploadFile=File(...)):
    try:
        df=read_table(await upload(file),file.filename); w,x,meta=matrix(df)
        units=set(str(v).strip().upper() for v in meta["signal_units"].dropna()) if "signal_units" in meta else set()
        auto_kind="absorbance" if units=={"ABSORBANCE"} and meta["signal_units"].notna().all() else None
        return {"samples":len(x),"points":len(w),"range":[float(w[0]),float(w[-1])],"metadata":list(meta.columns),"signal_kind":auto_kind}
    except Exception as e: clean_error(e)

def analyzed_arrays(blob,name,method,kind,lo,hi):
    w,x,m=matrix(read_table(blob,name)); w,x=select_range(w,x,lo,hi); x=signal(x,kind)
    w,x=uniform_grid(w,x,method)
    z=Prep(method,float(np.median(np.diff(w)))).fit_transform(x)
    return w,x,z,m

def analyze_data(blob,name,method,kind,lo,hi):
    w,x,z,m=analyzed_arrays(blob,name,method,kind,lo,hi)
    names=samples(m,len(x)); ids=np.linspace(0,len(x)-1,min(len(x),30),dtype=int)
    raw=x[ids]; pro=z[ids]; pca=None
    if len(x)>=3 and np.any(np.std(z,axis=0)>1e-12):
        pc=PCA(n_components=2); sc=pc.fit_transform(z)
        pca={"scores":sc.tolist(),"labels":names,"explained":[fnum(v*100) for v in pc.explained_variance_ratio_],"loadings":pc.components_.tolist()}
    interpretation=analyze_interpretation(w,x,z,m,names,pca,kind,method)
    return {"interpretation":interpretation,"wavelengths":w.tolist(),"names":[names[i] for i in ids],"raw":raw.tolist(),"processed":pro.tolist(),"mean":z.mean(0).tolist(),"sd":z.std(0,ddof=1).tolist() if len(z)>1 else None,"pca":pca,"count":len(x),"points":len(w),"metadata":list(m.columns),"range":[float(w[0]),float(w[-1])],"shown":len(ids)}

@app.post("/api/analyze")
async def analyze(file:UploadFile=File(...),method:str=Form("SNV"),kind:str=Form("raw"),lo:float=Form(1100),hi:float=Form(2200)):
    try: return await run_in_threadpool(analyze_data,await upload(file),file.filename,method,kind,lo,hi)
    except Exception as e: clean_error(e)

def export_analysis(blob,name,method,kind,lo,hi):
    w,x,z,m=analyzed_arrays(blob,name,method,kind,lo,hi)
    names=samples(m,len(x))
    # Export all spectra, not just displayed subset. Wide matrix with numeric wavelength headers.
    records=pd.concat([pd.DataFrame({"sample_id":names,"signal_type":"original"}),pd.DataFrame(x,columns=w)],
                      axis=1)
    proc=pd.concat([pd.DataFrame({"sample_id":names,"signal_type":"processed"}),pd.DataFrame(z,columns=w)],axis=1)
    return pd.concat([records,proc],ignore_index=True).to_csv(index=False)

@app.post("/api/export")
async def export_all(file:UploadFile=File(...),method:str=Form("SNV"),kind:str=Form("raw"),lo:float=Form(1100),hi:float=Form(2200)):
    try:
        result=await run_in_threadpool(export_analysis,await upload(file),file.filename,method,kind,lo,hi)
        return Response(result,media_type="text/csv",headers={"Content-Disposition":"attachment; filename=all_spectra.csv"})
    except Exception as e: clean_error(e)

def compare_data(blob,name,refblob,refname,method,kind,refkind,lo,hi,confirm):
    if not confirm: raise ValueError("Подтвердите совпадение типа продукта, пробоподготовки и геометрии измерения.")
    if kind=="raw" or refkind=="raw": raise ValueError("Для сравнения необходимо указать известные единицы обоих сигналов.")
    w,x,m=matrix(read_table(blob,name)); w,x=select_range(w,x,lo,hi)
    v,y,n=matrix(read_table(refblob,refname)); v,y=select_range(v,y,lo,hi)
    low=max(w[0],v[0]); high=min(w[-1],v[-1]); step=max(float(np.median(np.diff(w))),float(np.median(np.diff(v))))
    if high-low<=0 or (high-low)/step<7: raise ValueError("Нет достаточного общего спектрального диапазона. Не выполняется экстраполяция.")
    if (high-low)<0.95*(w[-1]-w[0]): raise ValueError("Эталон не покрывает выбранный диапазон. Уточните границы анализа внутри общего диапазона.")
    if np.max(np.diff(w))>3*step or np.max(np.diff(v))>3*step: raise ValueError("Большие пробелы в спектральной сетке: интерполяция ненадёжна.")
    grid=np.linspace(low,high,int(np.floor((high-low)/step))+1)
    if len(grid)<8: raise ValueError("Меньше 8 общих спектральных точек.")
    x=np.array([np.interp(grid,w,a) for a in signal(x,kind)])
    y=np.array([np.interp(grid,v,a) for a in signal(y,refkind)])
    pre=Prep(method,float(np.median(np.diff(grid)))).fit(y)
    x=pre.transform(x); y=pre.transform(y)
    gs=labels(n,"series")
    if not any(gs): gs=["Внешний эталон"]*len(y)
    else: gs=[g or "Без серии" for g in gs]
    centers={g:y[np.asarray(gs)==g].mean(0) for g in sorted(set(gs))}
    if len(centers)>100: raise ValueError("Слишком много эталонных серий (максимум 100).")
    results=[]
    for nm,row in zip(samples(m,len(x)),x):
        rank=sorted((rms(row,center),g) for g,center in centers.items())
        results.append({"sample":nm,"nearest":rank[0][1],"rms":rank[0][0],"second":rank[1][1] if len(rank)>1 else None,"second_rms":rank[1][0] if len(rank)>1 else None})
    return {"range":[float(grid[0]),float(grid[-1])],"points":len(grid),"reference_count":len(y),"results":results,
            "note":"Ближайшая группа по RMS обработанного сигнала. Это сходство формы/уровня согласно выбранной предобработке, не вероятность зрелости и не подтверждённый перенос калибровки."}

@app.post("/api/compare")
async def compare(file:UploadFile=File(...),reference:UploadFile=File(...),method:str=Form("SNV"),kind:str=Form("raw"),refkind:str=Form("raw"),lo:float=Form(1100),hi:float=Form(2200),confirm:bool=Form(False)):
    try: return await run_in_threadpool(compare_data,await upload(file),file.filename,await upload(reference),reference.filename,method,kind,refkind,lo,hi,confirm)
    except Exception as e: clean_error(e)

def train_data(blob,name,method,kind,lo,hi,target,group,task,algorithm,predblob,predname,confirm):
    w,x,m=matrix(read_table(blob,name)); w,x=select_range(w,x,lo,hi); x=signal(x,kind); w,x=uniform_grid(w,x,method)
    if target not in m or group not in m or target==group: raise ValueError("Выберите отдельные столбцы целевого показателя и ID независимого плода/партии.")
    if m[[target,group]].isna().any().any() or (m[group].astype(str).str.strip()=="").any(): raise ValueError("В разметке есть пустые значения.")
    g=m[group].astype(str).to_numpy(); groups=len(np.unique(g))
    if groups<5: raise ValueError("Требуется не менее пяти независимых групп. Повторные сканы одного плода не являются независимыми.")
    classify=task=="classification"
    if task not in ("classification","regression"): raise ValueError("Выберите тип задачи.")
    if classify:
        y=m[target].astype(str).str.strip().to_numpy()
        if len(np.unique(y))<2 or any(len(np.unique(g[y==v]))<3 for v in np.unique(y)): raise ValueError("Нужно минимум две категории и три независимые группы для каждой категории.")
        nfold=min(5,min(len(np.unique(g[y==v])) for v in np.unique(y)))
        split=StratifiedGroupKFold(n_splits=nfold,shuffle=True,random_state=42).split(x,y,g)
    else:
        y=convert_numeric(m[[target]]).ravel()
        if not np.isfinite(y).all() or np.std(y)<1e-12: raise ValueError("Регрессионная цель должна быть числовой и непостоянной.")
        nfold=min(5,groups)
        split=GroupKFold(n_splits=nfold).split(x,y,g)
    splits=list(split)
    if classify and any(set(np.unique(y[tr]))!=set(np.unique(y)) for tr,te in splits): raise ValueError("В одном из обучающих фолдов отсутствует класс. Добавьте независимые образцы.")
    components=min(5,min(len(tr)-1 for tr,te in splits),x.shape[1])
    if algorithm=="PLS" and not classify: estimator=PLSRegression(n_components=components,scale=False)
    elif algorithm=="SVM": estimator=SVC(C=3) if classify else SVR(C=10)
    elif algorithm=="RF": estimator=RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=1) if classify else RandomForestRegressor(n_estimators=100,random_state=42,n_jobs=1)
    else: raise ValueError("PLS в текущей версии только для регрессии. Для классов выберите SVM или RF.")
    def pipe(): return Pipeline([("prep",Prep(method,float(np.median(np.diff(w))))),("scale",StandardScaler()),("model",estimator)])
    oof=np.empty(len(y),dtype=object if classify else float)
    baseline=np.empty(len(y),dtype=object if classify else float)
    for tr,te in splits:
        model=pipe(); model.fit(x[tr],y[tr]); oof[te]=model.predict(x[te]).ravel()
        baseline[te]=pd.Series(y[tr]).mode().iloc[0] if classify else np.mean(y[tr])
    if classify:
        oof=oof.astype(str); baseline=baseline.astype(str); classes=np.unique(y)
        metrics={"Accuracy":accuracy_score(y,oof),"Balanced accuracy":balanced_accuracy_score(y,oof),"F1 macro":f1_score(y,oof,average="macro"),"Baseline accuracy":accuracy_score(y,baseline)}
        cm=confusion_matrix(y,oof,labels=classes).tolist(); classes=classes.tolist()
    else:
        rmse=np.sqrt(mean_squared_error(y,oof)); metrics={"R²":r2_score(y,oof),"RMSE":rmse,"MAE":mean_absolute_error(y,oof),"RPD":np.std(y,ddof=1)/rmse if rmse>0 else None,"Baseline RMSE":np.sqrt(mean_squared_error(y,baseline))}
        classes=None; cm=None
    metrics={k:fnum(v) if v is not None else None for k,v in metrics.items()}
    predictions=[]
    if predblob:
        if not confirm: raise ValueError("Подтвердите совпадение типа сигнала и условий измерения для внешних спектров.")
        pw,px,pm=matrix(read_table(predblob,predname)); px=signal(px,kind)
        if pw[0]>w[0] or pw[-1]<w[-1]: raise ValueError("Новый спектр не покрывает диапазон обучающих данных. Экстраполяция запрещена.")
        if np.max(np.diff(pw)[(pw[:-1]<w[-1])&(pw[1:]>w[0])])>3*np.median(np.diff(w)): raise ValueError("Сетка новых спектров слишком грубая или имеет разрывы.")
        px=np.array([np.interp(w,pw,row) for row in px])
        model=pipe(); model.fit(x,y); yp=model.predict(px).ravel()
        pz=model.named_steps["prep"].transform(px); tz=model.named_steps["prep"].transform(x)
        outside=np.mean((pz<tz.min(0))|(pz>tz.max(0)),axis=1)
        predictions=[{"sample":s,"prediction":str(v) if classify else fnum(v),"outside_fraction":float(a),"warning":"Проверить совместимость" if a>0.1 else "Не валидировано на приборе"} for s,v,a in zip(samples(pm,len(px)),yp,outside)]
    return {"metrics":metrics,"folds":nfold,"groups":groups,"samples":len(x),"points":len(w),"range":[float(w[0]),float(w[-1])],"classes":classes,"confusion":cm,"observed":y.tolist(),"cv_prediction":oof.tolist(),"sample_names":samples(m,len(x)),"predictions":predictions,"target":target,"algorithm":algorithm,"method":method,"task":task}

@app.post("/api/train")
async def train(file:UploadFile=File(...),prediction:UploadFile|None=File(None),method:str=Form("SNV"),kind:str=Form("raw"),lo:float=Form(1100),hi:float=Form(2200),target:str=Form(...),group:str=Form(...),task:str=Form("regression"),algorithm:str=Form("PLS"),confirm:bool=Form(False)):
    try:
        pb=await upload(prediction) if prediction else None
        return await run_in_threadpool(train_data,await upload(file),file.filename,method,kind,lo,hi,target,group,task,algorithm,pb,prediction.filename if prediction else "",confirm)
    except Exception as e: clean_error(e)

@app.get("/api/demo")
def demo():
    rng=np.random.default_rng(42); w=np.arange(1100,2201,6)
    rows=[]
    for i in range(24):
        t=i/23
        for rep in range(2):
            z=.15+.00005*(w-1100)+(.45-.12*t)*np.exp(-((w-1450)/65)**2)+(.7-.26*t)*np.exp(-((w-1940)/85)**2)+(.13+.12*t)*np.exp(-((w-1720)/65)**2)+rng.normal(0,.004,len(w))
            rows.append([f"S{i+1}-{rep+1}",f"F{i+1}",round(8+13*t,2),str(1+i//6),*z])
    d=pd.DataFrame(rows,columns=["sample_id","fruit_id","synthetic_brix","synthetic_stage",*map(str,w)])
    return Response(d.to_csv(index=False),media_type="text/csv",headers={"Content-Disposition":"attachment; filename=synthetic_demo.csv"})

@app.get("/api/reference")
def reference():
    return FileResponse(ROOT/"data"/"reference.json",media_type="application/json")
