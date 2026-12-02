# CT999 – Mã nguồn Python và tái lập workflow KNIME

## 1. Phạm vi

Bộ mã nguồn lấy trực tiếp từ dự án báo cáo CT999 phiên bản SMOTENC và được bổ sung các chương trình tái lập từ CSV, các script dành cho node Python Script, công cụ sinh workflow từ mẫu KNIME thật.

- BT1: Khối 10–11, 1.016 hồ sơ; 986 Dat, 30 ChuaDat.
- BT2: Khối 12, 487 hồ sơ; 471 Dau, 16 Hong.
- BT3: Khối 12, 487 hồ sơ; 457 GiuNguyen, 30 DoiMon.
- Mỗi bài toán: Decision Tree thường, class_weight='balanced', Decision Tree + SMOTENC; Stratified 5-fold, seed=42, max_depth=3, min_samples_leaf=5, Gini; SMOTENC k=5, tỷ lệ 1:1, chỉ trên train.

Dữ liệu chứa các thành phần được xây dựng theo kịch bản nghiên cứu và không phải tập dự báo thực tế đã được xác nhận độc lập. Không dùng kết quả để tự động quyết định kết quả học tập, tốt nghiệp hoặc việc đổi môn của học sinh. Các CSV đóng gói đã bỏ Ma_HS và các thông tin định danh trực tiếp; vẫn là dữ liệu nội bộ, không đưa lên GitHub công khai. Các bảng điểm gốc không có trong gói.

## 2. Chạy ngay trên Windows

Giải nén ZIP vào C:\CT999 (hoặc thư mục bất kỳ, nhưng đường dẫn tuyệt đối trong workflow cần cập nhật nếu di chuyển). Cài Python 3.11 trở lên (đã kiểm thử Python 3.13.5). Chạy `RUN_PYTHON.bat`. Tệp batch tạo môi trường .venv, cài thư viện, chạy chín kịch bản từ ba CSV rồi kiểm thử luật nghiệp vụ. Kết quả được lưu ở `results/metrics.csv`, `results/folds.csv`, `results/results.json`.

Hoặc mở Terminal tại thư mục dự án:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\run_csv_experiments.py
.\.venv\Scripts\python.exe scripts\rules.py
```

Không cần bảng đối chiếu định danh để chạy lại 9 kịch bản từ CSV đã chuẩn bị.

## 3. Tái lập ETL và toàn bộ kết quả từ dữ liệu nguồn

Đặt riêng các Excel gốc trong C:\CT999\input_private, gồm:

- 1_Diem_HK1_Va_KhaoSat_DauVao.xlsx
- 2_LMS_NopBai_Va_TuongTac.xlsx
- 3_KetQua_ThiThu_TotNghiep.xlsx
- 4_Diem_HocTap_TheoMon_K12.xlsx
- 5_Lich_Su_Dang_Ky_Mon_Thi_K12.xlsx
- Bang_Doi_Chieu_Ma_Hoa_Hoc_Sinh.xlsx
- Bang_Doi_Chieu_Ma_Hoa_Hoc_Sinh_Da_Dieu_Chinh.xlsx
- Du_Lieu_Tong_Hop_3Khoi.xlsx

```powershell
.\.venv\Scripts\python.exe scripts\analyze.py --data-dir input_private --out-dir results\audit
.\.venv\Scripts\python.exe scripts\prepare_knime.py --data-dir input_private --out-dir results\prepared_private
.\.venv\Scripts\python.exe scripts\experiment_smote.py --data-dir input_private --out-dir results\smote
```

`analyze.py` kiểm tra thiếu/trùng/miền điểm, đối chiếu 3 nguồn, sai lệch nhãn/rèn luyện, điểm từng môn, lịch sử đăng ký, kết quả cây đối chứng và tạo biểu đồ. `prepare_knime.py` chuẩn hóa rèn luyện, đối chiếu 13 nhãn đã sửa, nối bảng bằng mã học sinh, lọc cột và xuất ba CSV. CSV được tái xuất ở `results/prepared_private` có Ma_HS phục vụ đối chiếu nội bộ; các mô hình luôn bỏ Ma_HS, Khoi và nhãn khác khỏi tập đặc trưng. Không thay bảng điểm nguồn bằng kết quả mô hình. Mã này bắt đầu từ các bảng Excel đã được cung cấp và hoàn thiện trước đó; không tái tạo điểm học bạ/lịch sử từ bốn tệp .xls ban đầu.

## 4. Cài đặt KNIME Python Integration

Trong KNIME Analytics Platform, cài extension KNIME Python Integration (node hiện đại Python Script, không dùng node legacy). Vào Preferences → KNIME → Python, chọn môi trường Python được KNIME hỗ trợ. Cách thiết lập có thể khác giữa các phiên bản.

Nếu dùng Conda, có thể tạo môi trường bằng Anaconda Prompt:

```text
conda create -n ct999-knime -c knime -c conda-forge knime-python-scripting
conda activate ct999-knime
python --version
python -m pip install pandas==2.2.3 scikit-learn==1.8.0 imbalanced-learn==0.14.1
```

Chọn môi trường `ct999-knime` trong Preferences của KNIME. Cần Python >=3.11 và môi trường tương thích với bản KNIME đang dùng; nếu phiên bản KNIME giới hạn Python, chọn phiên bản thư viện phù hợp hoặc cập nhật KNIME. Không tự cài một gói `knime` từ pip thay cho KNIME Python Integration. Cài trong đúng môi trường mà node sử dụng, không chỉ ở Python hệ thống. Có thể dùng Bundled environment nếu nó đã có các phiên bản thư viện cần thiết; nếu thiếu imblearn thì chọn môi trường tùy chỉnh.

Tài liệu chính thức: https://docs.knime.com/ap/latest/python_installation_guide/ và https://docs.knime.com/ap/latest/python-script-api/.

## 5. Cách chạy trên KNIME bằng hai node (không cần mẫu .knwf)

Tạo ba workflow mới trong KNIME:

| Workflow | CSV Reader | Mã Python Script |
|---|---|---|
| CT999_BT1 | data_private/BT1_K10K11.csv | knime_nodes/BT1_Python_Script.py |
| CT999_BT2 | data_private/BT2_K12.csv | knime_nodes/BT2_Python_Script.py |
| CT999_BT3 | data_private/BT3_K12.csv | knime_nodes/BT3_Python_Script.py |

1. Thêm CSV Reader, chọn đúng CSV, header dòng 1, UTF-8, dấu phẩy, kiểm tra điểm là Double/Int và các nhãn là String. Thực thi node.
2. Thêm Python Script, giữ 1 cổng bảng vào và 1 cổng bảng ra. Nối CSV Reader → Python Script.
3. Mở file .py tương ứng bằng VS Code/Notepad; sao chép toàn bộ vào Script Editor của node; Apply/OK. Chọn Execute (F7 nếu phiên bản hỗ trợ). Không dán riêng lệnh cài thư viện vào node.
4. Mở bảng output của node: 3 dòng kết quả mô hình, gồm TN, FP, FN, TP, Accuracy, Precision, Recall, F1, Balanced Accuracy, Average Precision. Console hiển thị 5 fold và số mẫu trước/sau SMOTENC. Chỉ số ở thang 0–1 (nhân 100 khi trình bày phần trăm).
5. Nối CSV Writer nếu cần xuất bảng kết quả. Xuất workflow bằng File → Export KNIME Workflow (hoặc menu chuột phải trong Explorer/Modern UI) để có .knwf đúng bản đang dùng.

### Phiên bản mở rộng để sử dụng Scorer

Thêm 2 cổng bảng output vào Python Script (tổng 3 cổng bảng ra, 1 bảng vào), dùng `BTx_Python_Script_3ports.py`. Cổng bảng thứ nhất = metrics; thứ hai = folds; thứ ba = nhãn gốc và dự đoán ngoài fold, gồm cột model, Actual, Prediction, Probability_Positive. Gắn Row Filter vào cổng 3, lọc model='smotenc' (hoặc tree/weighted), rồi Scorer chọn Actual và Prediction. Không chấm gộp cả 3 model trong cùng Scorer. Dự đoán từng dòng là dữ liệu nội bộ. Các phép học, tiền xử lý và tăng mẫu đều nằm bên trong node Python Script, không phải node Decision Tree Learner gốc của KNIME.

## 6. Tạo ba tệp .knwf bằng một mẫu thật (tự động)

Môi trường đóng gói không có KNIME Analytics Platform và không có mẫu workflow Python Script tương thích để kiểm tra định dạng xuất. Không đính kèm .knwf tự dựng chưa xác thực. Công cụ dưới đây giữ nguyên cấu trúc KNIME thực tế của phiên bản người dùng và chỉ thay script. Tạo một lần mẫu sau:

1. Tạo workflow tên CT999_TEMPLATE trong KNIME. Thêm **duy nhất một node Python Script hiện đại**. Xóa cổng input table qua menu quản lý port (giữ flow-variable port mặc định nếu có); giữ đúng một output table.
2. Dán vào node đoạn sau (có marker bắt buộc), Apply/OK, **không chạy**, hoặc Reset node trước khi export:

```python
import knime.scripting.io as knio
import pandas as pd
# CT999_TEMPLATE_MARKER
knio.output_tables[0] = knio.Table.from_pandas(pd.DataFrame({'ready':[1]}))
```

3. Export workflow `CT999_TEMPLATE.knwf` (không bao gồm dữ liệu đã chạy) vào thư mục gốc của gói mã nguồn, cạnh file BUILD_KNIME_WORKFLOWS.bat. Phải là workflow thật xuất từ KNIME, không phải file ZIP đổi đuôi.
4. Chạy `BUILD_KNIME_WORKFLOWS.bat` sau khi cài thư viện theo mục 2. Script sẽ sinh `workflows/CT999_BT1.knwf`, `CT999_BT2.knwf`, `CT999_BT3.knwf`. Mỗi workflow đọc CSV tương ứng qua đường dẫn tuyệt đối và xuất bảng metrics.
5. Import từng file .knwf bằng chức năng Import KNIME Workflow. Chọn môi trường Python, mở node và Execute. Nếu chuyển thư mục chứa CSV sau khi sinh file, sửa CT999_CSV_PATH ở đầu script hoặc chạy lại công cụ tạo workflow.

Công cụ kiểm tra marker, XML, cú pháp script và tính toàn vẹn ZIP; không thay đổi cấu hình node hay phiên bản phần mềm. Nếu KNIME dùng kiểu lưu script khác hoặc không tìm thấy marker, công cụ báo lỗi và dừng; dùng cách 2 node ở mục 5, không cố đổi đuôi tệp. Chưa kiểm thử import thật trên KNIME; cần xác nhận trên máy đã cài KNIME. Mẫu một node này không thể hiện tất cả các node ETL tách rời như sơ đồ báo cáo; mã bên trong thực hiện toàn bộ phép kiểm tra chéo và xử lý mất cân bằng.

## 7. Danh mục mã nguồn

| File | Công dụng |
|---|---|
| scripts/analyze.py | Kiểm tra nguồn, EDA, cây tham chiếu, biểu đồ |
| scripts/prepare_knime.py | Tích hợp và xuất dữ liệu theo bài toán |
| scripts/experiment_smote.py | Chín kịch bản gốc của báo cáo, dữ liệu Excel |
| scripts/experiment_core.py | Hàm thực nghiệm tái sử dụng từ CSV |
| scripts/run_csv_experiments.py | Chạy toàn bộ thí nghiệm từ ba CSV |
| scripts/rules.py | Tính ĐXTN 2025, điểm năng lực, đề xuất môn, kiểm thử |
| scripts/build_knime_workflows.py | Sinh .knwf từ mẫu thật của người dùng |
| knime_nodes/BT*_Python_Script.py | 1 input, 1 output |
| knime_nodes/BT*_Python_Script_3ports.py | 1 input, 3 output, hỗ trợ Scorer |
| knime_nodes/BT*_Standalone.py | 0 input, 1 output; CSV path local |
| reference_results/ | Số liệu đối chiếu và nhật ký kiểm thử |

## 8. Kết quả kiểm chứng

Chạy lại experiment_smote.py từ Excel, run_csv_experiments.py từ CSV và đối chiếu với smote_results.json của báo cáo: cả chín kịch bản và toàn bộ 15 fold khớp đúng. Chạy lại analyze.py thành công. Kiểm thử quy tắc tốt nghiệp và gợi ý môn đều đạt. Các script node được kiểm tra cú pháp và logic Python; không xác nhận KNIME đã chạy trực tiếp.

Kết quả SMOTENC: BT1 Accuracy 98,62%, Recall 93,33%, F1 80,00%; BT2 100%, 100%, 100%; BT3 99,38%, 93,33%, 94,92%. Chỉ số hoàn hảo BT2 trên dữ liệu này không chứng minh dự báo thực tế hoàn hảo.
