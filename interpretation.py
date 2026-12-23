"""Descriptive spectral interpretation, separate from validated predictions."""
import re
from collections import defaultdict
from datetime import date
from itertools import combinations
import numpy as np
from scipy.signal import find_peaks

def rms(a,b):
    return float(np.sqrt(np.mean((a-b)**2)))

def labels(meta,name):
    if name not in meta: return ['']*len(meta)
    return meta[name].fillna('').astype(str).str.strip().tolist()

def date_key(s):
    # Experiment descriptors are dd.mm or dd.mm.yyyy; never infer missing years.
    m=re.fullmatch(r'(\d{1,2})\.(\d{1,2})(?:\.(\d{4}))?',s)
    if not m: return None
    d,mo,y=m.groups()
    try:
        dt=date(int(y or '2000'),int(mo),int(d))
        return ('year' if y else 'no_year',dt)
    except ValueError: return None

def analyze_interpretation(w,x,z,m,names,pca,kind,method):
    groups=labels(m,'series')
    if not any(groups): groups=labels(m,'series_id')
    dates=labels(m,'date'); positions=labels(m,'position')
    product=labels(m,'product_status')
    findings=[f'Обработано {len(x)} спектров на {len(w)} длинах волн ({w[0]:g}–{w[-1]:g} нм). Метод: {method}.']
    cautions=['Спектральные различия не доказывают различия химического состава, зрелости или срока хранения. Нужны парные лабораторные референсы и независимая валидация.',
              'Сравнения рассчитаны по спектрам, а не по числу независимых плодов. Повторные сканы могут влиять на средние и разброс.']
    n_unconfirmed=sum(v=='banana_series_unconfirmed' for v in product)
    if n_unconfirmed: cautions.append(f'Принадлежность {n_unconfirmed} спектров к бананам помечена как неподтверждённая. Проверьте лабораторный журнал.')
    if kind=='raw': cautions.append('Единицы сигнала не подтверждены. Химическое назначение максимумов не выполняется; выберите A / log(1/R), если это поглощение.')
    mean=x.mean(0)
    span=float(np.ptp(mean))
    idx,props=find_peaks(mean,prominence=max(span*0.02,1e-10)) if span>0 else ([],{'prominences':[]})
    peaks=[]
    for i,p in sorted(zip(idx,props['prominences']),key=lambda t:-t[1])[:8]:
        wl=float(w[i]); note='Локальный максимум; химически неспецифичен.'
        if kind!='raw' and (1400<=wl<=1500 or 1880<=wl<=1980):
            note='Область полос O–H, чувствительная к гидратации и воде; возможны перекрытия. Не количественная оценка влажности.'
        if kind=='raw': note='Максимум исходного сигнала; физическая природа не установлена.'
        peaks.append(dict(wavelength=wl,value=float(mean[i]),prominence=float(p),interpretation=note))
    if peaks: findings.append('На среднем исходном спектре обнаружены выраженные локальные максимумы около '+', '.join(f"{r['wavelength']:g}" for r in peaks[:3])+' нм.')
    if len(x)>1:
        sd=z.std(0,ddof=1)
        # Identify contiguous fixed 25 nm window with greatest mean SD; not single noisy point.
        windows=[(lo,min(lo+25,float(w[-1]))) for lo in np.arange(w[0],w[-1],25)]
        vals=[]
        for lo,hi in windows:
            mask=(w>=lo)&(w<=hi)
            if mask.sum()>=3: vals.append((float(sd[mask].mean()),lo,hi))
        if vals:
            v,lo,hi=max(vals);findings.append(f'Наибольшая средняя вариабельность обработанного сигнала в 25-нм окне: {lo:g}–{hi:g} нм (среднее SD {v:.4g}). Причину нужно проверить по серии, пробоподготовке и прибору.')
    if pca:
        ev=sum(pca['explained'])
        findings.append(f'PC1 и PC2 описывают {ev:.1f}% дисперсии обработанных спектров. PCA отражает спектральное сходство, не шкалу зрелости.')
    ids=defaultdict(list)
    for i,g in enumerate(groups):
        if g: ids[g].append(i)
    if len(ids)>100:
        cautions.append('Более 100 серий: для сводки показаны 100 наиболее многочисленных.')
        ids=dict(sorted(ids.items(),key=lambda t:-len(t[1]))[:100])
    means={g:z[v].mean(0) for g,v in ids.items()}
    series=[];flags=[]
    for g,v in sorted(ids.items()):
        a=z[v];center=means[g]
        spread=float(np.sqrt(np.mean(np.var(a,axis=0,ddof=1)))) if len(v)>1 else None
        series.append(dict(series=g,count=len(v),spread=spread,mean=center.tolist()))
        if len(v)>=5:
            # Distances to leave-one-out centroid, robust within-series exploratory flag.
            dist=np.sqrt(np.mean((a-center)**2,axis=1))*len(v)/(len(v)-1)
            med=float(np.median(dist));mad=float(np.median(abs(dist-med)))
            if mad>1e-12:
                for j in np.flatnonzero(dist>med+3*1.4826*mad):
                    flags.append(dict(sample=names[v[j]],series=g,distance=float(dist[j]),threshold=med+3*1.4826*mad))
    pairs=[dict(first=a,second=b,distance=rms(means[a],means[b])) for a,b in combinations(sorted(means),2)]
    pairs.sort(key=lambda t:t['distance'],reverse=True)
    spreads=[s for s in series if s['spread'] is not None]
    if spreads:
        most=max(spreads,key=lambda t:t['spread']); least=min(spreads,key=lambda t:t['spread'])
        findings.append(f"По RMS стандартного отклонения внутри серии наибольшая неоднородность у {most['series']} ({most['spread']:.4g}), наименьшая у {least['series']} ({least['spread']:.4g}). Это описательная статистика, не оценка качества.")
    if pairs:
        far=pairs[0]; near=pairs[-1]
        findings.append(f"Наибольшее расстояние между средними обработанными профилями: {far['first']} / {far['second']} (RMS {far['distance']:.4g}); наименьшее: {near['first']} / {near['second']} (RMS {near['distance']:.4g}).")
    elif not ids: cautions.append('Столбец series отсутствует или пуст. Серии не определялись автоматически по произвольным названиям.')
    if flags: findings.append(f'Внутри серий обнаружено {len(flags)} разведочных отклонений (медиана + 3 нормированных MAD). Проверьте повторные измерения; автоматическое исключение не выполнялось.')
    # Compare earliest/latest observed dates per series AND position, not a paired longitudinal claim.
    tmp=defaultdict(lambda:defaultdict(list))
    for i,(g,p,d) in enumerate(zip(groups,positions,dates)):
        dk=date_key(d)
        if g and dk: tmp[(g,p or 'не указана',dk[0])][dk[1]].append(i)
    temporal=[]
    for (g,p,precision),dt in sorted(tmp.items()):
        if len(dt)<2: continue
        keys=sorted(dt); a,b=keys[0],keys[-1]
        # Avoid accidental interpretation across New Year when year is absent.
        if precision=='no_year' and (b-a).days>183: continue
        ia,ib=dt[a],dt[b]; fmt='%d.%m.%Y' if precision=='year' else '%d.%m'
        temporal.append(dict(series=g,position=p,first=a.strftime(fmt),last=b.strftime(fmt),n_first=len(ia),n_last=len(ib),distance=rms(z[ia].mean(0),z[ib].mean(0))))
    temporal.sort(key=lambda t:-t['distance'])
    if temporal:
        t=temporal[0];findings.append(f"Максимальный сдвиг средних спектров между первой и последней указанными датами (в одной серии и позиции): {t['series']}, {t['position']}, {t['first']} → {t['last']} (RMS {t['distance']:.4g}). Не доказано, что измерялись те же плоды.")
        cautions.append('Даты из названия без года упорядочены только внутри календарного периода. Пропущенные даты не восстанавливались.')
    positional=[]
    for g,v in sorted(ids.items()):
        a=[i for i in v if positions[i]=='start'];b=[i for i in v if positions[i]=='end']
        if a and b: positional.append(dict(series=g,n_start=len(a),n_end=len(b),distance=rms(z[a].mean(0),z[b].mean(0))))
    positional.sort(key=lambda t:-t['distance'])
    if positional:
        t=positional[0];findings.append(f"Наибольшее различие средних профилей начала и конца у серии {t['series']} (RMS {t['distance']:.4g}). Непарное сравнение; возможна неодинаковая представленность дат и плодов.")
    return dict(findings=findings,cautions=cautions,peaks=peaks,series=series,pairs=pairs[:30],temporal=temporal,positional=positional,flags=flags,groups=groups,
                sources=[{'name':'Tarkosova & Copikova, 2000: перекрывающиеся полосы и PLS по референсу ВЭЖХ','url':'https://doi.org/10.1255/jnirs.260'},{'name':'Nicolaï et al., 2007: влияние воды, рассеяния и перенос калибровок','url':'https://www.sciencedirect.com/science/article/abs/pii/S0925521407002293'},{'name':'Nondestructive Assessment of Citrus Fruit Quality and Ripening: обзор полос 1450 и 1940 нм','url':'https://www.intechopen.com/chapters/75090'}])
