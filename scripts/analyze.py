"""CT999: audit files and run retrospective reference trees.
Run: python scripts/analyze.py --data-dir /path/to/private/data --out-dir .
Never publishes individual records. Models are diagnostic on supplied data,
not validated forecasts; the generated scenario columns are excluded.
"""
import argparse, json, sys, hashlib, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score, average_precision_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

P=argparse.ArgumentParser(); P.add_argument('--data-dir',type=Path,required=True); P.add_argument('--out-dir',type=Path,required=True); args=P.parse_args()
root=args.data_dir; out=args.out_dir; fig=out/'figures'; fig.mkdir(parents=True,exist_ok=True)

def read(name,sheet): return pd.read_excel(root/name,sheet_name=sheet)
T='Du_Lieu_Tong_Hop_3Khoi.xlsx'; K='Bang_Doi_Chieu_Ma_Hoa_Hoc_Sinh_Da_Dieu_Chinh.xlsx'; S4='4_Diem_HocTap_TheoMon_K12.xlsx'; S5='5_Lich_Su_Dang_Ky_Mon_Thi_K12.xlsx'
d=read(T,'Tong_Hop_Toan_Truong'); old=read('Bang_Doi_Chieu_Ma_Hoa_Hoc_Sinh.xlsx','Doi_Chieu_Toan_Truong'); key=read(K,'Doi_Chieu_Toan_Truong'); keyid='Mã Ẩn Danh (KNIME)'
assert d.Ma_HS.is_unique and key[keyid].is_unique
safe=key[[keyid,'KQ Học Tập','KQ Rèn Luyện']].rename(columns={keyid:'Ma_HS','KQ Học Tập':'KQ_HocTap','KQ Rèn Luyện':'KQ_RenLuyen'})
a=d.merge(safe,on='Ma_HS',validate='one_to_one'); assert len(a)==len(d)
def norm(x): return unicodedata.normalize('NFC',str(x)).strip().casefold()
a['KQ_HT_nhi_phan']=a.KQ_HocTap.map(lambda x:'ChuaDat' if norm(x)=='chưa đạt' else 'Dat' if norm(x) in {'tốt','khá','đạt'} else None)
a['RL']=a.KQ_RenLuyen.map(lambda x:{'tốt':'Tot','khá':'Kha','đạt':'Dat','chưa đạt':'ChuaDat'}.get(norm(x)))
a['Nhan_KetHop']=np.where((a.KQ_HT_nhi_phan=='ChuaDat')|(a.RL=='ChuaDat'),'ChuaDat','Dat')
a['Hanh_Kiem_khop']=a.Hanh_Kiem==a.RL
m=read(S4,'Diem_Theo_Mon'); h=read(S5,'Lich_Su_Dang_Ky'); log=read(S5,'Nhat_Ky'); sm=read(S4,'Tong_Hop_K12'); assert h.Ma_HS.is_unique and sm.Ma_HS.is_unique
k12=a[a.Khoi=='K12'].copy(); k1011=a[a.Khoi.isin(['K10','K11'])].copy()
assert set(k12.Ma_HS)==set(h.Ma_HS)==set(sm.Ma_HS)
info={}; info['version']={'python':sys.version.split()[0],'pandas':pd.__version__,'sklearn':sklearn.__version__}; info['total']={'rows':len(d),'cols':len(d.columns),'missing':int(d.isna().sum().sum()),'duplicates':int(d.Ma_HS.duplicated().sum()),'bad_score':int(sum((~d[c].between(0,10)).sum() for c in ['Diem_TB_HK1','Diem_KiemTra_DauVao','Diem_ThiThu_Toan','Diem_ThiThu_Van','Diem_TB_MonTuChon_DangChon','Diem_TB_MonTuChon_Khac'])),'bad_attendance':int((~d.TyLe_ChuyenCan.between(0,100)).sum()),'bad_submissions':int((d.So_Lan_Nop_Bai<0).sum()),'gap_inconsistent':int((abs(d.ChenhLech_Diem_MonChon-(d.Diem_TB_MonTuChon_DangChon-d.Diem_TB_MonTuChon_Khac))>1e-8).sum())}
info['grades']={}; info['source_checks']=[]
for g,group in a.groupby('Khoi'):
    info['grades'][g]={'n':len(group),'labels':{c:group[c].value_counts().to_dict() for c in ['Nhan_Dat_ChuaDat','Nhan_Tot_Nghiep','Nhan_Doi_Mon','KQ_HocTap','RL','Nhan_KetHop']},'mismatch_ht':int((group.KQ_HT_nhi_phan!=group.Nhan_Dat_ChuaDat).sum()),'mismatch_rl':int((~group.Hanh_Kiem_khop).sum()),'summary':{c:{'mean':float(group[c].mean()),'std':float(group[c].std()),'min':float(group[c].min()),'max':float(group[c].max()),'median':float(group[c].median())} for c in ['Diem_TB_HK1','Diem_KiemTra_DauVao','TyLe_ChuyenCan','So_Lan_Nop_Bai','Diem_ThiThu_Toan','Diem_ThiThu_Van']}}
    for fn,suffix,cols in [('1_Diem_HK1_Va_KhaoSat_DauVao.xlsx','HK1_DauVao',['Diem_TB_HK1','Diem_KiemTra_DauVao']),('2_LMS_NopBai_Va_TuongTac.xlsx','LMS',['So_Lan_Nop_Bai','Muc_Do_TuongTac']),('3_KetQua_ThiThu_TotNghiep.xlsx','ThiThu',['Diem_ThiThu_Toan','Diem_ThiThu_Van','XuHuong_Diem_ThiThu'])]:
        x=read(fn,g+'_'+suffix); assert x.Ma_HS.is_unique
        z=group[['Ma_HS']+cols].merge(x[['Ma_HS']+cols],on='Ma_HS',how='outer',indicator=True,validate='one_to_one',suffixes=('_total','_source'))
        mismatch=sum(int((z[c+'_total']!=z[c+'_source']).sum()) for c in cols)
        info['source_checks'].append([g,suffix,len(x),int((z._merge!='both').sum()),mismatch])
orig=old[[keyid,'KQ Học Tập']].merge(key[[keyid,'KQ Học Tập']],on=keyid,suffixes=('_old','_new'),validate='one_to_one'); info['changed_labels']=int((orig['KQ Học Tập_old']!=orig['KQ Học Tập_new']).sum())
info['course']={'n':len(m),'ids':int(m.Ma_HS.nunique()),'subjects':sorted(m.Mon_Hoc.unique().tolist()),'duplicate_keys':int(m.duplicated(['Ma_HS','Mon_Hoc']).sum()),'missing':{c:int(m[c].isna().sum()) for c in m.columns},'missing_hk10_entire':int((m.groupby('Ma_HS').HK1_L10.count()==0).sum()),'possible':int(m.DuDieuKien_TheoBangDiem.sum()),'initial_count_bad':int((m.groupby('Ma_HS').Chon_BanDau.sum()!=2).sum()),'final_count_bad':int((m.groupby('Ma_HS').Chon_Cuoi.sum()!=2).sum()),'non_eligible_choice':int(((m.DuDieuKien_TheoBangDiem==0)&((m.Chon_BanDau==1)|(m.Chon_Cuoi==1))).sum()),'low_initial':int((sm[['ThiThu_TC1_KichBan','ThiThu_TC2_KichBan']].min(axis=1)<3.5).sum()),'low_final':int((sm[['ThiThu_Mon1_Cuoi_KichBan','ThiThu_Mon2_Cuoi_KichBan']].min(axis=1)<=1).sum())}
# Verify labels and sets, not individual identities.
hchanged=h.apply(lambda r:set([r.Mon1_BanDau,r.Mon2_BanDau])!=set([r.Mon1_Cuoi,r.Mon2_Cuoi]),axis=1)
info['history']={'rows':len(h),'log_rows':len(log),'changes':int(hchanged.sum()),'mismatch':int((hchanged!=(h.Nhan_Doi_Mon=='DoiMon')).sum()),'missing_change_date':int((hchanged&h.Ngay_DieuChinh.isna()).sum()),'same_mons':int(((h.Mon1_BanDau==h.Mon2_BanDau)|(h.Mon1_Cuoi==h.Mon2_Cuoi)).sum()),'label_cross':pd.crosstab(k12.Nhan_Tot_Nghiep,k12.Nhan_Doi_Mon).to_dict(),'teacher_cross':pd.crosstab(k12.TuVan_GiaoVien_DoiMon,k12.Nhan_Doi_Mon).to_dict(),'survey_time':k12.Moc_ThoiGian_KhaoSat.value_counts().to_dict()}
info['course']['course_coverage']=m.groupby('Mon_Hoc').agg(rows=('Ma_HS','size'),hk12=('HK1_L12','count'),cn12=('CN_L12','count'),eligible=('DuDieuKien_TheoBangDiem','sum')).reset_index().to_dict('records')
# Reference model: deliberately excludes scenario-derived and post-outcome columns.
common=['Diem_TB_HK1','Diem_KiemTra_DauVao','TyLe_ChuyenCan','So_Lan_Nop_Bai','Muc_Do_TuongTac']
sets={
 'BT1_K10K11':(k1011,['Diem_TB_HK1','RL'],'Nhan_Dat_ChuaDat','ChuaDat'),
 'BT1_K10':(k1011[k1011.Khoi=='K10'],['Diem_TB_HK1','RL'],'Nhan_Dat_ChuaDat','ChuaDat'),
 'BT1_K11':(k1011[k1011.Khoi=='K11'],['Diem_TB_HK1','RL'],'Nhan_Dat_ChuaDat','ChuaDat'),
 'BT1_KhongRL':(k1011,['Diem_TB_HK1'],'Nhan_Dat_ChuaDat','ChuaDat'),
 'BT2_TotNghiep':(k12,common+['Diem_ThiThu_Toan','Diem_ThiThu_Van','XuHuong_Diem_ThiThu','Diem_TB_MonTuChon_DangChon','Diem_UuTien_KhuyenKhich'],'Nhan_Tot_Nghiep','Hong'),
 'BT2_GiamBien':(k12,common,'Nhan_Tot_Nghiep','Hong'),
 'BT3_DoiMon':(k12,common+['Diem_TB_MonTuChon_DangChon','Diem_TB_MonTuChon_Khac','ChenhLech_Diem_MonChon','XuHuong_Diem_ThiThu','Doi_NguyenVong_XH','PhuHop_Nganh_MucTieu','ApLuc_Mon_DangChon'],'Nhan_Doi_Mon','DoiMon'),
 'BT3_GiamBien':(k12,common,'Nhan_Doi_Mon','DoiMon'),
}
# Actual negative label spelling is checked explicitly.
print('Graduation labels',k12.Nhan_Tot_Nghiep.value_counts().to_dict())
if 'Hong' not in set(k12.Nhan_Tot_Nghiep):
    pos=next(x for x in k12.Nhan_Tot_Nghiep.unique() if x!='Dau'); sets={name:(df,cols,tar,pos if tar=='Nhan_Tot_Nghiep' else positive) for name,(df,cols,tar,positive) in sets.items()}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
info['models']={}
for name,(df,cols,target,pos) in sets.items():
    X=df[cols].copy(); y=(df[target]==pos).astype(int); assert y.nunique()==2
    num=X.select_dtypes(include='number').columns.tolist(); cat=[c for c in cols if c not in num]; cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    info['models'][name]={'n':len(y),'positive':int(y.sum()),'target':target,'positive_label':pos,'features':cols,'fold_positive':[int(y.iloc[te].sum()) for tr,te in cv.split(X,y)],'results':{}}
    for variant in ['baseline','tree','weighted']:
        pre=ColumnTransformer([('num',SimpleImputer(strategy='median'),num),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),cat)])
        clf=DummyClassifier(strategy='most_frequent') if variant=='baseline' else DecisionTreeClassifier(max_depth=3,min_samples_leaf=5,criterion='gini',random_state=42,class_weight='balanced' if variant=='weighted' else None)
        pipe=Pipeline([('prep',pre),('clf',clf)])
        proba=cross_val_predict(pipe,X,y,cv=cv,method='predict_proba')[:,1]; pred=(proba>0.5).astype(int)
        tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
        result={'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'accuracy':accuracy_score(y,pred),'precision':precision_score(y,pred,zero_division=0),'recall':recall_score(y,pred,zero_division=0),'f1':f1_score(y,pred,zero_division=0),'balanced_accuracy':balanced_accuracy_score(y,pred),'ap':average_precision_score(y,proba)}
        info['models'][name]['results'][variant]=result
        if name in ['BT1_K10K11','BT2_TotNghiep','BT3_DoiMon'] and variant=='weighted':
            pipe.fit(X,y); features=pipe.named_steps['prep'].get_feature_names_out(); ft=[f.split('__',1)[-1] for f in features]
            info['models'][name]['rules']=export_text(pipe.named_steps['clf'],feature_names=ft,decimals=2)
            info['models'][name]['importance']={f:float(v) for f,v in zip(ft,pipe.named_steps['clf'].feature_importances_) if v>0}
            f,ax=plt.subplots(figsize=(12,5)); plot_tree(pipe.named_steps['clf'],feature_names=ft,class_names=['0','1'],filled=True,rounded=True,precision=2,fontsize=7,ax=ax,impurity=False); f.tight_layout(); f.savefig(fig/(name+'_tree.png'),bbox_inches='tight',dpi=200); plt.close(f)
            f,ax=plt.subplots(figsize=(5,3.7)); mat=np.array([[tn,fp],[fn,tp]]); ax.imshow(mat,cmap='Blues'); ax.set_xticks([0,1],['Lớp 0','Lớp 1']); ax.set_yticks([0,1],['Lớp 0','Lớp 1']); ax.set_xlabel('Dự đoán'); ax.set_ylabel('Nhãn trong tệp');
            for i in range(2):
                for j in range(2): ax.text(j,i,str(mat[i,j]),ha='center',va='center',fontsize=16,color='white' if mat[i,j]>mat.max()*.5 else '#132f46')
            f.tight_layout(); f.savefig(fig/(name+'_cm.png'),dpi=200,bbox_inches='tight'); plt.close(f)
# Aggregate plots, not identified rows.
f,ax=plt.subplots(figsize=(7.0,3.4)); ns=[len(a[a.Khoi==g]) for g in ['K10','K11','K12']]; ax.bar(['Khối 10','Khối 11','Khối 12'],ns,color='#3e6d8e'); ax.set_ylabel('Số học sinh'); ax.set_ylim(0,580)
for i,n in enumerate(ns): ax.text(i,n+10,str(n),ha='center')
f.tight_layout(); f.savefig(fig/'cohorts.png',bbox_inches='tight',dpi=200); plt.close(f)
f,ax=plt.subplots(figsize=(7,3.4)); names=['K10–11: học tập','K12: tốt nghiệp','K12: đổi môn']; neg=[986,471,457]; pos=[30,16,30]; ax.barh(names,neg,color='#477b9c',label='Lớp đa số'); ax.barh(names,pos,left=neg,color='#d99b48',label='Lớp thiểu số'); ax.set_xlabel('Số hồ sơ'); ax.invert_yaxis(); ax.legend(loc='lower right'); f.tight_layout(); f.savefig(fig/'labels.png',bbox_inches='tight',dpi=200); plt.close(f)
f,ax=plt.subplots(figsize=(7,3.7)); ax.boxplot([a.loc[a.Khoi==g,'Diem_TB_HK1'] for g in ['K10','K11','K12']],labels=['Khối 10','Khối 11','Khối 12'],patch_artist=True,boxprops={'facecolor':'#c6dbe7'},medianprops={'color':'#a55f1a'}); ax.set_ylabel('Điểm trung bình HK1 (0–10)'); ax.set_ylim(0,10.2); f.tight_layout(); f.savefig(fig/'scores.png',bbox_inches='tight',dpi=200); plt.close(f)
f,ax=plt.subplots(figsize=(7,3.8)); cols=['HK1_L10','HK1_L11','HK1_L12','CN_L12','Diem_ThiThu_KichBan']; counts=[m[c].isna().sum() for c in cols]; ax.barh(['HK1 lớp 10','HK1 lớp 11','HK1 lớp 12','Cả năm lớp 12','Điểm thi thử kịch bản'],counts,color='#7296ad'); ax.set_xlabel('Số ô trống'); ax.invert_yaxis(); ax.set_xlim(0,max(counts)*1.25)
for i,n in enumerate(counts): ax.text(n+15,i,str(n),va='center')
f.tight_layout(); f.savefig(fig/'missing.png',bbox_inches='tight',dpi=200); plt.close(f)
# Draw process diagrams as original vector-like PNGs.
def flow(filename, rows):
    n=len(rows); f,ax=plt.subplots(figsize=(7.2,1.05*n+0.3)); ax.set_xlim(0,1); ax.set_ylim(0,n); ax.axis('off')
    for i,(title,sub) in enumerate(rows):
        y=n-i-.5; p=FancyBboxPatch((.11,y-.30),.78,.60,boxstyle='round,pad=0.015,rounding_size=0.04',facecolor='#e9f1f5',edgecolor='#3e6d8e',linewidth=1.1); ax.add_patch(p); ax.text(.5,y+.09,title,ha='center',va='center',weight='bold',fontsize=12); ax.text(.5,y-.13,sub,ha='center',va='center',fontsize=9)
        if i<n-1: ax.annotate('',xy=(.5,y-.67),xytext=(.5,y-.32),arrowprops={'arrowstyle':'->','color':'#4f6470','lw':1.3})
    f.tight_layout(pad=.1); f.savefig(fig/(filename+'.png'),bbox_inches='tight',dpi=200); plt.close(f)
flow('architecture',[('Nguồn nội bộ','Điểm, bảng đối chiếu, LMS, thi thử, lịch sử môn'),('Vùng xử lý hạn chế','Đối chiếu mã, kiểm tra nguồn và thời gian'),('ETL và kiểm tra chất lượng','Chuẩn hóa, nối bảng, ghi nhận sai lệch'),('Ba bảng phân tích','K10–11: học tập | K12: tốt nghiệp | K12: đổi môn'),('Đánh giá và hỗ trợ','Cây quyết định, luật xét tốt nghiệp, tư vấn')])
flow('etl',[('Extract','Excel Reader; chỉ đọc sheet dữ liệu'),('Validate','Kiểu, miền, khóa, thiếu, nhãn'),('Transform','Chuẩn hóa nhãn và rèn luyện; giữ nguồn'),('Integrate','Joiner; kiểm tra số dòng và khóa không khớp'),('Load','Tệp phân tích theo từng bài toán, không định danh')])
flow('validation',[('Khóa thiết kế và dữ liệu','Chọn thuộc tính trước khi chấm mô hình'),('Stratified 5-fold','Mỗi lượt giữ lại một fold để kiểm tra'),('Huấn luyện bên trong fold','Điền thiếu, mã hóa, cân bằng nếu cần'),('Dự đoán fold chưa thấy','Gộp dự đoán ngoài tập huấn luyện'),('Scorer và thảo luận','TP, FP, FN, TN; Recall, F1, Balanced accuracy')])
flow('bt1',[('Row Filter / Concatenate','Chọn K10, K11; hợp nhất có cột khối để kiểm tra'),('Joiner + Rule Engine','Chuẩn hóa rèn luyện, nhãn học tập'),('Column Filter','Chỉ điểm HK1, rèn luyện và nhãn mục tiêu'),('Partitioner / X-Partitioner','Chia phân tầng theo nhãn'),('Decision Tree Learner + Predictor','Huấn luyện và dự đoán bảng giữ lại'),('Scorer','Đánh giá lớp Chưa đạt; xem cây và quy tắc')])
flow('bt2',[('Row Filter','Chỉ K12, kiểm tra nhãn Đậu/Hỏng'),('Column Filter','Điểm trước thi, LMS; loại kết quả chính thức'),('Partitioner / X-Partitioner','Chia phân tầng theo nhãn'),('Decision Tree Learner + Predictor','Dự đoán nguy cơ rớt trên bảng giữ lại'),('Scorer / X-Aggregator','Đánh giá số bỏ sót và cảnh báo sai'),('Nhánh quy tắc độc lập','Kiểm tra điều kiện tốt nghiệp 2025 khi đủ điểm')])
flow('bt3',[('Row Filter','Chỉ K12; kiểm tra thời gian khảo sát'),('Column Filter','Điểm, nguyện vọng, áp lực; loại tư vấn theo nhãn'),('Decision Tree + Predictor','Dự đoán xu hướng đổi môn'),('Nhánh điểm theo môn','GroupBy / Joiner: xếp hạng môn đủ điều kiện'),('Rule Engine + Sorter','Cảnh báo dưới 3,5; so sánh năng lực'),('Giáo viên và học sinh','Xác nhận môn hợp lệ và quyết định cuối')])
flow('security',[('Vùng gốc giới hạn','Bảng điểm và khóa liên kết mã học sinh'),('Vùng xử lý','Người được phân quyền; ghi nhật ký thay đổi'),('Vùng phân tích','Chỉ mã nghiên cứu và thuộc tính cần thiết'),('Vùng công bố','Số liệu tổng hợp, hình, mã nguồn không dữ liệu cá nhân')])
# use JSON native types
(out/'audit.json').write_text(json.dumps(info,ensure_ascii=False,indent=2,default=lambda o:o.item() if hasattr(o,'item') else str(o)),encoding='utf-8')
print(json.dumps({k:info[k] for k in ['total','changed_labels','course','history']},ensure_ascii=False,indent=1));
for n,v in info['models'].items(): print(n,v['positive_label'],v['positive'],v['results'])
