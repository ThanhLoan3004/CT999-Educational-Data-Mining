"""Export pseudonymized, task-specific CSVs locally for KNIME.
The supplied research labels and predictors include scenario-based values.
Do not publish these student-level CSVs. They are not validated future forecasts.
"""
from pathlib import Path
import argparse, unicodedata
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument('--data-dir', type=Path, required=True)
p.add_argument('--out-dir', type=Path, required=True)
a = p.parse_args()
a.out_dir.mkdir(parents=True, exist_ok=True)
d = pd.read_excel(a.data_dir/'Du_Lieu_Tong_Hop_3Khoi.xlsx',
                  sheet_name='Tong_Hop_Toan_Truong')
key = pd.read_excel(a.data_dir/'Bang_Doi_Chieu_Ma_Hoa_Hoc_Sinh_Da_Dieu_Chinh.xlsx',
                    sheet_name='Doi_Chieu_Toan_Truong',
                    usecols=['Mã Ẩn Danh (KNIME)', 'KQ Học Tập', 'KQ Rèn Luyện'])
key = key.rename(columns={'Mã Ẩn Danh (KNIME)':'Ma_HS',
                          'KQ Học Tập':'KQ_HT', 'KQ Rèn Luyện':'KQ_RL'})
norm = lambda s: unicodedata.normalize('NFC', str(s)).strip().casefold()
ht = {'tốt':'Dat', 'khá':'Dat', 'đạt':'Dat', 'chưa đạt':'ChuaDat'}
rl = {'tốt':'Tot', 'khá':'Kha', 'đạt':'Dat', 'chưa đạt':'ChuaDat'}
key['HT_check'] = key.KQ_HT.map(lambda v:ht.get(norm(v)))
key['RL'] = key.KQ_RL.map(lambda v:rl.get(norm(v)))
assert key[['HT_check','RL']].notna().all().all(), 'Unknown label'
assert d.Ma_HS.is_unique and key.Ma_HS.is_unique
j = d.merge(key[['Ma_HS','HT_check','RL']], on='Ma_HS', validate='one_to_one')
assert len(j)==len(d)==len(key), 'Unmatched keys'
assert (j.HT_check==j.Nhan_Dat_ChuaDat).all(), 'Conflicting academic label'
base = ['Diem_TB_HK1','Diem_KiemTra_DauVao','TyLe_ChuyenCan',
        'So_Lan_Nop_Bai','Muc_Do_TuongTac']
features = {
 'BT1_K10K11': (j.Khoi.isin(['K10','K11']),['Diem_TB_HK1','RL'],'Nhan_Dat_ChuaDat'),
 'BT2_K12': (j.Khoi.eq('K12'),base+['Diem_ThiThu_Toan','Diem_ThiThu_Van',
               'XuHuong_Diem_ThiThu','Diem_TB_MonTuChon_DangChon',
               'Diem_UuTien_KhuyenKhich'],'Nhan_Tot_Nghiep'),
 'BT3_K12': (j.Khoi.eq('K12'),base+['Diem_TB_MonTuChon_DangChon',
               'Diem_TB_MonTuChon_Khac','ChenhLech_Diem_MonChon',
               'XuHuong_Diem_ThiThu','Doi_NguyenVong_XH',
               'PhuHop_Nganh_MucTieu','ApLuc_Mon_DangChon'],'Nhan_Doi_Mon')}
for name,(mask,cols,target) in features.items():
    out = j.loc[mask,['Ma_HS','Khoi']+cols+[target]].copy()
    assert out.Ma_HS.is_unique and out[target].nunique()==2
    out.to_csv(a.out_dir/(name+'.csv'), index=False, encoding='utf-8-sig')
    print(name,len(out),out[target].value_counts().to_dict())
(a.out_dir/'README_PRIVATE.txt').write_text(
    'Dữ liệu nghiên cứu nội bộ, đã giảm định danh, không công bố. '
    'Có thành phần được tạo theo kịch bản. Chỉ dùng kiểm thử/phân tích hồi cứu. '
    'Dùng Column Filter loại Ma_HS và Khoi khỏi đặc trưng Learner; '
    'giữ bản khóa riêng để kiểm tra. Không sử dụng để quyết định kết quả học sinh.',
    encoding='utf-8')
