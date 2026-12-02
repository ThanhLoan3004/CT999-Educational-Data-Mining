# Python Script: 1 input table, 3 output table ports.
import knime.scripting.io as knio
"""CT999 experiment kernel, extracted from the report's verified implementation.
Results are retrospective; scenario-based inputs are not validated forecasts.
"""
import argparse,json,unicodedata,sys
from pathlib import Path
import numpy as np,pandas as pd,sklearn,imblearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,OrdinalEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix,accuracy_score,precision_score,recall_score,f1_score,balanced_accuracy_score,average_precision_score
from imblearn.over_sampling import SMOTENC
from collections import Counter

TASKS = {'BT1': {'features': ['Diem_TB_HK1', 'RL'], 'numeric': ['Diem_TB_HK1'], 'categorical': ['RL'], 'target': 'Nhan_Dat_ChuaDat', 'positive_label': 'ChuaDat', 'negative_label': 'Dat', 'file': 'BT1_K10K11.csv'}, 'BT2': {'features': ['Diem_TB_HK1', 'Diem_KiemTra_DauVao', 'TyLe_ChuyenCan', 'So_Lan_Nop_Bai', 'Muc_Do_TuongTac', 'Diem_ThiThu_Toan', 'Diem_ThiThu_Van', 'XuHuong_Diem_ThiThu', 'Diem_TB_MonTuChon_DangChon', 'Diem_UuTien_KhuyenKhich'], 'numeric': ['Diem_TB_HK1', 'Diem_KiemTra_DauVao', 'TyLe_ChuyenCan', 'So_Lan_Nop_Bai', 'Diem_ThiThu_Toan', 'Diem_ThiThu_Van', 'Diem_TB_MonTuChon_DangChon', 'Diem_UuTien_KhuyenKhich'], 'categorical': ['Muc_Do_TuongTac', 'XuHuong_Diem_ThiThu'], 'target': 'Nhan_Tot_Nghiep', 'positive_label': 'Hong', 'negative_label': 'Dau', 'file': 'BT2_K12.csv'}, 'BT3': {'features': ['Diem_TB_HK1', 'Diem_KiemTra_DauVao', 'TyLe_ChuyenCan', 'So_Lan_Nop_Bai', 'Muc_Do_TuongTac', 'Diem_TB_MonTuChon_DangChon', 'Diem_TB_MonTuChon_Khac', 'ChenhLech_Diem_MonChon', 'XuHuong_Diem_ThiThu', 'Doi_NguyenVong_XH', 'PhuHop_Nganh_MucTieu', 'ApLuc_Mon_DangChon'], 'numeric': ['Diem_TB_HK1', 'Diem_KiemTra_DauVao', 'TyLe_ChuyenCan', 'So_Lan_Nop_Bai', 'Diem_TB_MonTuChon_DangChon', 'Diem_TB_MonTuChon_Khac', 'ChenhLech_Diem_MonChon'], 'categorical': ['Muc_Do_TuongTac', 'XuHuong_Diem_ThiThu', 'Doi_NguyenVong_XH', 'PhuHop_Nganh_MucTieu', 'ApLuc_Mon_DangChon'], 'target': 'Nhan_Doi_Mon', 'positive_label': 'DoiMon', 'negative_label': 'GiuNguyen', 'file': 'BT3_K12.csv'}}

def evaluate(df, name):
    spec=TASKS[name]
    cols=spec['features']; target=spec['target']; pos=spec['positive_label']
    df=df.copy()
    if set(df[target].dropna().unique()) != {pos,spec['negative_label']} or df[target].isna().any():
        raise ValueError('Unexpected or missing target labels')
    for c in spec['numeric']:
        df[c]=pd.to_numeric(df[c],errors='raise')
    for c in spec['categorical']:
        df[c]=df[c].astype(object).where(df[c].notna(),np.nan)
    if df[target].value_counts().min()<8:
        raise ValueError('Not enough minority samples for the fixed 5-fold, k=5 experiment')
    X=df[cols].reset_index(drop=True);y=(df[target].reset_index(drop=True)==pos).astype(int).to_numpy();assert set(y)=={0,1}
    num=X.select_dtypes(include='number').columns.tolist(); cat=[c for c in cols if c not in num]; n=len(num)
    task={'n':len(y),'positive':int(y.sum()),'features':cols,'numeric':num,'categorical':cat,'folds':[],'models':{}}
    preds={m:np.zeros(len(y)) for m in ['tree','weighted','smotenc']}
    for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(X,y),1):
        # Reproduce original controls: no scaling, same one-hot encoding.
        pre=ColumnTransformer([('num',SimpleImputer(strategy='median'),num),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),cat)])
        U=pre.fit_transform(X.iloc[tr]); V=pre.transform(X.iloc[te]); yt=y[tr]
        for mode in ['tree','weighted']:
            clf=DecisionTreeClassifier(max_depth=3,min_samples_leaf=5,criterion='gini',random_state=42,class_weight='balanced' if mode=='weighted' else None).fit(U,yt)
            preds[mode][te]=clf.predict_proba(V)[:,1]
        # Scale numerical features for neighbour search, encode nominal variables without interpolating them.
        prep=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('ordinal',OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1))]),cat)])
        A=prep.fit_transform(X.iloc[tr]);B=prep.transform(X.iloc[te]); inds=list(range(n,n+len(cat)))
        sampler=SMOTENC(categorical_features=inds,sampling_strategy=1.0,k_neighbors=5,random_state=42)
        Ar,yr=sampler.fit_resample(A,yt)
        assert len(yr)==2*int((yt==0).sum()) and Counter(yr)[0]==Counter(yr)[1]
        for i in inds: assert set(Ar[:,i]).issubset(set(A[:,i]))
        # Inverse scale to original units; preserve integer counts and the exact gap identity.
        scale=prep.named_transformers_['num'].named_steps['scale']; Ar[:,:n]=scale.inverse_transform(Ar[:,:n]); B[:,:n]=scale.inverse_transform(B[:,:n])
        if 'So_Lan_Nop_Bai' in num: Ar[:,num.index('So_Lan_Nop_Bai')]=np.rint(Ar[:,num.index('So_Lan_Nop_Bai')])
        if 'ChenhLech_Diem_MonChon' in num: Ar[:,num.index('ChenhLech_Diem_MonChon')]=Ar[:,num.index('Diem_TB_MonTuChon_DangChon')]-Ar[:,num.index('Diem_TB_MonTuChon_Khac')]
        # Encode categories in the same nominal order as the control, with train-only vocabulary.
        enc=ColumnTransformer([('num','passthrough',list(range(n))),('cat',OneHotEncoder(handle_unknown='ignore'),inds)])
        Ur=enc.fit_transform(Ar);Vr=enc.transform(B)
        clf=DecisionTreeClassifier(max_depth=3,min_samples_leaf=5,criterion='gini',random_state=42).fit(Ur,yr)
        preds['smotenc'][te]=clf.predict_proba(Vr)[:,1]
        task['folds'].append({'fold':fold,'train_neg':int((yt==0).sum()),'train_pos':int(yt.sum()),'after_neg':int((yr==0).sum()),'after_pos':int(yr.sum()),'added':len(yr)-len(yt),'test_neg':int((y[te]==0).sum()),'test_pos':int(y[te].sum())})
    for mode,prob in preds.items():
        pred=(prob>.5).astype(int);tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
        task['models'][mode]={'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'accuracy':accuracy_score(y,pred),'precision':precision_score(y,pred,zero_division=0),'recall':recall_score(y,pred,zero_division=0),'f1':f1_score(y,pred,zero_division=0),'balanced_accuracy':balanced_accuracy_score(y,pred),'ap':average_precision_score(y,prob)}
    oof=pd.concat([pd.DataFrame({"model":mode,"Actual":np.where(y==1,pos,spec["negative_label"]),"Prediction":np.where(prob>.5,pos,spec["negative_label"]),"Probability_Positive":prob}) for mode,prob in preds.items()],ignore_index=True)
    return task,oof

def tables(task,name):
    metrics=pd.DataFrame([dict(task=name,model=m,**v) for m,v in task['models'].items()])
    folds=pd.DataFrame(task['folds'])
    return metrics,folds

_task,_oof=evaluate(knio.input_tables[0].to_pandas(),'BT2')
_metrics,_folds=tables(_task,'BT2')
for _i,_t in enumerate([_metrics,_folds,_oof]):
    knio.output_tables[_i]=knio.Table.from_pandas(_t)
