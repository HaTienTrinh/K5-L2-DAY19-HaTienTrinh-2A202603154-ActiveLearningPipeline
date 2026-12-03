# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (COCO), dùng chung cho baseline và cả ba vòng. Cấu hình train giống nhau ở mọi vòng: 50 epoch, `imgsz=640`, `freeze=23`, `seed=19`.
- **Bộ test:** 30 ảnh từ ba đoạn ghi R04, R05, R06 (mỗi đoạn 10 ảnh), tổng 103 box: `car` 82, `truck` 10, `pedestrian` 11.
- **Vòng 0 (20 ảnh):** tôi giữ nguyên danh sách do `al.py init --seed 42` gợi ý. Công cụ chia đều theo đoạn ghi và loại ảnh cách nhau dưới 3 giây, nên danh sách phủ cả 7 đoạn pool (3 ảnh mỗi đoạn R01, R02, R03, R07, R08, R09 và 2 ảnh R10). Nhờ vậy tập train đầu có nhiều bối cảnh (phố, ngã tư, nắng, bóng râm) thay vì nhiều khung hình gần giống nhau. Nhãn vòng 0: 35 `car`, 5 `truck`, 4 `pedestrian`; 4 ảnh không có vật đạt tiêu chí.
- **Quy ước tự thêm:** không thêm quy ước riêng, nhưng tôi gán pickup **không nhất quán** so với [hướng dẫn](docs/GUIDELINE.md) (pickup thùng thấp, kể cả có giá → `car`). Ở test, `d19_037`, `d19_220` (pickup có giá nóc, kéo rơ-moóc) và `d19_084` (pickup đen nhìn từ sau) bị tôi gán `truck`. Ở train, pickup ở `d19_060` được gán `car`. Bộ test đã chốt nên tôi giữ nguyên và ghi nhận sai lệch này ở mục 4.

## 2. Kết quả từng phase

**AP50** là chất lượng phát hiện của một lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình không trọng số của AP50 ba lớp.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.803 | 0.857 | 0.816 | 0.836 | 0.897 | 0.719 | 0.794 |
| round0 | 20 | 0.689 | 0.903 | 0.816 | 0.857 | 0.936 | 0.483 | 0.649 |
| round1 | 35 | 0.669 | 0.857 | 0.816 | 0.836 | 0.884 | 0.405 | 0.717 |
| round2 | 50 | 0.724 | 0.866 | 0.816 | 0.840 | 0.904 | 0.489 | 0.778 |

TP / FP / FN theo lớp (từ `results/*/metrics.json`):

| Model | car | truck | pedestrian |
|---|---|---|---|
| baseline | 69 / 6 / 13 | 8 / 7 / 2 | 7 / 1 / 4 |
| round0 | 73 / 4 / 9 | 6 / 4 / 4 | 5 / 1 / 6 |
| round1 | 74 / 10 / 8 | 5 / 3 / 5 | 5 / 1 / 6 |
| round2 | 74 / 10 / 8 | 5 / 2 / 5 | 5 / 1 / 6 |

## 3. Từng vòng active learning

| Vòng | Ảnh đã duyệt / được chọn | Box giữ / chỉnh / đổi lớp / thêm / xóa | ID bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 48 / 12 / 1 / 14 / 8 | `d19_060` (bất định 0.93, cao nhất trong danh sách chọn): một xe khung hở chở hàng nhìn từ sau, bên cạnh có pickup trắng và xe tải xa. 20 ảnh vòng 0 chưa có loại xe này nên model phân vân giữa `car`, `truck` và không có vật. Pre-label vẽ pickup thành box nhỏ, tôi phải kéo box ra tới mép trái ảnh. |
| round2 | 15 / 15 | 31 / 9 / 0 / 2 / 7 | `d19_012` (0.78, cao nhất trong danh sách chọn): ảnh ngược sáng, bóng cây phủ lòng đường, dãy xe đỗ bên trái nhỏ và tối nên khó tách khỏi nền. |

Vòng 2 chỉ phải thêm 2 box (so với 14 ở vòng 1) và không đổi lớp nào, cho thấy pre-label sau round1 sát nhãn của tôi hơn. Số box xóa vẫn là 7.

## 4. Phân tích

- **So sánh với baseline COCO:** mAP50 của round2 (0.724) vẫn thấp hơn baseline (0.803). `car` nhỉnh hơn (AP50 0.904 so với 0.897, FN giảm từ 13 xuống 8, nhưng FP tăng từ 6 lên 10). Hai lớp hiếm kém hơn: `truck` 0.489 so với 0.719, `pedestrian` 0.778 so với 0.794. mAP là trung bình không trọng số nên `truck` kéo mAP xuống dù `car` (80% số box) tốt hơn. Recall tổng giữ nguyên 0.816 ở mọi phase.
- **Cải thiện nhiều nhất / kém nhất:** trong các vòng active learning, `pedestrian` tăng nhiều nhất (AP50 0.649 → 0.778), nhưng TP/FN không đổi (5 / 6 ở cả ba vòng), tức model chỉ xếp hạng độ tin cậy tốt hơn chứ chưa bắt thêm người đi bộ. `truck` kém nhất ở mọi vòng (0.405–0.489). Hai giả thuyết: (1) tập train chỉ có 14 box `truck` (5 + 7 + 2) và 11 box `pedestrian`, so với 136 `car`; (2) nhãn pickup không nhất quán như mục 1. Ở `d19_084`, `d19_220`, `d19_037`, model round2 khoanh đúng pickup (IoU 0.83–0.98) nhưng gọi là `car` (0.71–0.92). Theo hướng dẫn đó có thể là dự đoán đúng và nhãn test của tôi sai. COCO gọi pickup là `truck` nên baseline khớp nhãn test của tôi hơn. Đây cũng là 3 trong 10 `car` FP của round2, nên cùng một lỗi nhãn làm `car` FP tăng và `truck` FN tăng.
- **Round1 giảm so với round0 (0.689 → 0.669):** do `truck` giảm (0.483 → 0.405) và `car` FP tăng từ 4 lên 10 (thêm ở `d19_070`, `d19_170`, `d19_272`, `d19_037`). Với một seed và test nhỏ, mức giảm này chưa đủ để kết luận.
- **Bỏ sót:** `d19_266`, round2 bỏ sót 2 trong 4 `pedestrian` (cao 42 px và 28 px, đang cúi xếp vali cạnh cốp xe) và 1 `car` đỗ sát họ. Giả thuyết: tư thế cúi và bị xe che khác hẳn người đứng thẳng trong train (chỉ 11 box `pedestrian`).
- **Nhận nhầm:** `d19_253`, model dự đoán `pedestrian` 0.56 ở mép phải ảnh, nơi có người đang đạp xe (hướng dẫn không gán). Giả thuyết: thân trên người đạp xe giống người đi bộ và train có rất ít ví dụ âm tính. Cũng ở ảnh này model bỏ sót một người đi bộ nhỏ (cao 28 px) ở vạch qua đường. Nhận nhầm lớp: `d19_084`, `d19_220` (`car` 0.92 và 0.88 trên box `truck`), lý do như trên.
- **Ảnh model chọn so với ảnh tôi chọn ở vòng 0:** vòng 0 trải đều 7 đoạn ghi. Model dồn vào cảnh đông xe: round1 lấy 6/15 ảnh từ R07 và không lấy ảnh nào từ R02. Ảnh model chọn dày box hơn (75 box trên 15 ảnh, so với 44 box trên 20 ảnh) và khó hơn (xe khung hở, ngược sáng, xe đỗ xa), nên vòng 1 tôi phải thêm 14 và xóa 8 box. Đổi lại, các ảnh này gần như không có `truck` (round2 chỉ có 2 box), nên chọn theo độ bất định không bù được lớp hiếm. Tôi cũng không có nhóm đối chứng chọn ngẫu nhiên nên không khẳng định được active learning tốt hơn chọn ngẫu nhiên.

Dự đoán theo ID nằm trong `results/roundN/test_predictions.csv` (chỉ gồm độ tin cậy ≥ 0,25). Cả hai loại lỗi đều xuất hiện (FN > 0 và FP > 0 ở mọi model) nên không có mục `N/A`.

## 5. Giới hạn

- **Phép đo:** test chỉ có 30 ảnh từ R04–R06, trong khi train lấy từ R01–R03 và R07–R10, nên điểm phản ánh cả khả năng tổng quát sang đoạn đường mới. Chỉ có 10 box `truck` và 11 box `pedestrian`: một box đúng hay sai làm AP50 lớp đó dao động khoảng 0.09–0.10, nên chênh lệch giữa các vòng (ví dụ `truck` 0.405 → 0.489) chưa đủ để kết luận. Ít nhất 3/10 nhãn `truck` của test có thể sai lớp theo hướng dẫn, nên AP50 `truck` đang bị đánh giá thấp. Mỗi vòng train một lần với một seed nên không đo được dao động ngẫu nhiên.
- **Dừng ở round2** vì đó là vòng cuối rubric yêu cầu. Model đã chọn danh sách round3 (`selections/round3.txt`) nhưng tôi không làm. Nếu có thêm hai giờ, tôi sẽ: (1) rà lại nhãn pickup trong train và test theo hướng dẫn; (2) chủ động thêm ảnh pool có `truck` và người đạp xe để bù lớp hiếm; (3) chạy mỗi vòng với vài seed và thêm nhóm chọn ngẫu nhiên để đối chứng; (4) làm round3.
