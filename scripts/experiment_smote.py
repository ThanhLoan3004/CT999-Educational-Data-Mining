"""Matched five-fold experiment; only aggregate outputs; no student records exported."""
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
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True);a=p.parse_args()
a.out_dir.mkdir(exist_ok=True,parents=True); (a.out_dir/'figures').mkdir(exist_ok=True)
d=pd.read_excel(a.data_dir/'Du_Lieu_Tong_Hop_3Khoi.xlsx',sheet_name='Tong_Hop_Toan_Truong')
k=pd.read_excel(a.data_dir/'Bang_Doi_Chieu_Ma_Hoa_Hoc_Sinh_Da_Dieu_Chinh.xlsx',sheet_name='Doi_Chieu_Toan_Truong',usecols=['Mã Ẩn Danh (KNIME)','KQ Học Tập','KQ Rèn Luyện']).rename(columns={'Mã Ẩn Danh (KNIME)':'Ma_HS'})
norm=lambda v:unicodedata.normalize('NFC',str(v)).strip().casefold()
k['RL']=k['KQ Rèn Luyện'].map(lambda v:{'tốt':'Tot','khá':'Kha','đạt':'Dat','chưa đạt':'ChuaDat'}[norm(v)])
k['HT']=k['KQ Học Tập'].map(lambda v:'ChuaDat' if norm(v)=='chưa đạt' else 'Dat')
d=d.merge(k[['Ma_HS','RL','HT']],on='Ma_HS',validate='one_to_one');assert len(d)==len(k)==1503 and (d.HT==d.Nhan_Dat_ChuaDat).all()
base=['Diem_TB_HK1','Diem_KiemTra_DauVao','TyLe_ChuyenCan','So_Lan_Nop_Bai','Muc_Do_TuongTac']
sets={'BT1':(d[d.Khoi.isin(['K10','K11'])],['Diem_TB_HK1','RL'],'Nhan_Dat_ChuaDat','ChuaDat'), 'BT2':(d[d.Khoi.eq('K12')],base+['Diem_ThiThu_Toan','Diem_ThiThu_Van','XuHuong_Diem_ThiThu','Diem_TB_MonTuChon_DangChon','Diem_UuTien_KhuyenKhich'],'Nhan_Tot_Nghiep','Hong'), 'BT3':(d[d.Khoi.eq('K12')],base+['Diem_TB_MonTuChon_DangChon','Diem_TB_MonTuChon_Khac','ChenhLech_Diem_MonChon','XuHuong_Diem_ThiThu','Doi_NguyenVong_XH','PhuHop_Nganh_MucTieu','ApLuc_Mon_DangChon'],'Nhan_Doi_Mon','DoiMon')}
results={'versions':{'python':sys.version.split()[0],'sklearn':sklearn.__version__,'imblearn':imblearn.__version__,'pandas':pd.__version__},'tasks':{}}
for name,(df,cols,target,pos) in sets.items():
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
    results['tasks'][name]=task
(a.out_dir/'smote_results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
fig,axs=plt.subplots(1,3,figsize=(10,3.6),sharey=True); modes=['tree','weighted','smotenc']; names=['Cây thường','Trọng số','SMOTENC']; colors=['#7397ae','#355d78','#c28b41']
for ax,(name,t) in zip(axs,results['tasks'].items()):
    for i,(m,lab,col) in enumerate(zip(modes,names,colors)):
        ax.bar(np.arange(3)+(i-1)*.24,[100*t['models'][m][v] for v in ['recall','f1','balanced_accuracy']],width=.23,label=lab,color=col)
    ax.set_title(name);ax.set_xticks(range(3),['Recall','F1','BA']);ax.set_ylim(0,105);ax.grid(axis='y',alpha=.2)
axs[0].set_ylabel('Tỷ lệ (%)');fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False);fig.tight_layout(rect=[0,.13,1,1]);fig.savefig(a.out_dir/'figures/smote_comparison.png',dpi=220,bbox_inches='tight');plt.close(fig)
print(json.dumps(results,ensure_ascii=False,indent=2))
