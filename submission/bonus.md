# Day 19 — Bonus

Tất cả số liệu dưới đây lấy từ lần chạy notebook `lab_day19_student.ipynb` trên Colab GPU T4: 15 epoch, `imgsz=640`, seed 0. Test niêm phong có `TEST_SHA = 85e9b4cd…` (234 khung, 24 phiên) và giao thức khoá `87b46faf…`.

## 1. ⭐ Mô hình C: "đêm giả" có thay được đêm thật không?

**Thiết kế.** Ba mô hình dùng chung cấu hình, chỉ khác dữ liệu train:
- **A:** D19-v1, 542 khung.
- **B:** D19-v1 cộng 60 khung pool thật, gán nhãn theo chính sách K. Trong đó 22 khung đến từ 8 phiên tối.
- **C:** D19-v1 cộng 60 khung `lam_toi`. Mỗi khung được làm tối từ một khung train thuộc phiên ban ngày, mang nguồn `aug`, có ghi khung cha và chép nguyên nhãn của cha. C có cùng số khung bổ sung với B và không tốn suất gán nhãn nào.

| Mô hình | mAP50 toàn test | mAP50 lát tối | recall lát tối | recall người lát tối |
|---|---:|---:|---:|---:|
| A · D19-v1 | 0,291 | 0,281 | 0,331 | 0,288 |
| B · D19-v2 (pool thật) | 0,299 | 0,298 | 0,343 | 0,270 |
| C · v1 + đêm giả | 0,294 | 0,276 | 0,335 | 0,285 |

Lát tối gồm các khung có `do_sang < 70`: 42 khung, 847 người, 10 phiên có người.

**Kết quả.** Đêm giả không cải thiện lát tối:
- mAP50 lát tối của C (0,276) thấp hơn A (0,281) và thấp hơn B (0,298).
- Recall người lát tối của C (0,285) gần như bằng A (0,288).
- C chỉ nhỉnh hơn A ở mAP50 toàn test (0,294 so với 0,291) và recall lát tối (0,335 so với 0,331). Hai chênh lệch này nhỏ hơn nhiều so với độ rộng khoảng tin cậy bootstrap theo phiên đo được cho A và B, khoảng 0,1–0,2.

B cũng không đạt ngưỡng recall người lát tối đã khoá: B − A = −0,018. Nhưng B là mô hình duy nhất tăng được mAP50 lát tối, thêm 0,017 so với A.

**Vì sao đêm giả không thay được đêm thật.**
1. **Đêm giả chỉ biến đổi ánh sáng toàn cục.** `lam_toi` hạ sáng phi tuyến (gamma 2,2, hệ số 0,45), ám xanh và thêm nhiễu Gauss đồng nhất trên cùng một cảnh ban ngày. Ảnh tối thật trong test (T0012, T0018) được chiếu bằng nguồn sáng nhân tạo: đèn natri ám vàng–cam, đèn LED và đèn xe gây cháy sáng và lóa. Tương phản cục bộ rất cao, và người đi bộ thường nằm trong vùng tối, bị nhiễu cảm biến cùng nhiễu nén che mất chi tiết. Mô hình học trên đêm giả chỉ học được tính bất biến với độ sáng chung, không học được những hiện tượng này.
2. **Nhãn được chép nguyên từ ảnh ngày.** Mọi người trong ảnh cha vẫn giữ hộp, kể cả người mà ở đêm thật sẽ gần như không thấy. Vì vậy C không học được hình dạng của người dưới đèn đường.
3. **Đêm giả không thêm phiên mới.** 60 khung của C là 60 biến thể của các phiên ngày đã có, cùng nơi chốn, cùng camera, cùng phân bố vật thể. 60 khung pool của B đến từ 19 phiên mới, trong đó 8 phiên tối thật. Độ đa dạng giữa các phiên mới là thứ dữ liệu tổng hợp kiểu này không tạo ra được. Điều này khớp với việc chỉ B tăng được mAP50 lát tối.

**Giới hạn.** Mỗi mô hình chỉ được train một lần với seed 0. Lát tối chỉ có 10 phiên có người, và hai phiên P9953 và P9948 chiếm 22/42 khung. Khoảng tin cậy 95 % của recall người lát tối là 0,16–0,40 với A và 0,15–0,36 với B. Vì vậy, kết luận trên chỉ ở mức "chưa thấy đêm giả giúp ích", không phải "đã chứng minh đêm giả vô ích". Muốn kết luận chắc hơn, cần nhiều seed và nhiều phiên đêm độc lập hơn trong test.

## 2. Bài tập về nhà 2: hàng chờ không phụ thuộc hộp dự đoán

**Phương pháp.** Chính sách **S** giữ nguyên cấu trúc của K: trần 4 khung mỗi phiên, 30 % mẫu ngẫu nhiên, seed 0, và vòng lấp chỗ trống khi hàng xếp hạng cạn. S chỉ thay tín hiệu xếp hạng: thay vì `bat_dinh` (cần M0 đề xuất người), S dùng **độ sáng khung** `do_sang` theo thứ tự tăng dần, tức là khung tối được chọn trước. Tín hiệu này không phụ thuộc mô hình, nên áp dụng được cả cho các khung mà M0 không đề xuất gì.

Ô BTVN 2 trong notebook chỉ mô phỏng danh sách chọn ở hai mức ngân sách. Ô này không gửi gán nhãn và không đọc nhãn ẩn, nên không tốn suất nào. Pool có 9 phiên tối trên tổng 24 phiên.

| Ngân sách | Chính sách | Số phiên | Phiên tối | Phủ phiên tối | Khung thuộc phiên tối | Khung `do_sang` < 70 | Khung M0 không đề xuất người | Tối đa khung/phiên |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 30 | H (bất định) | 11 | 3 | 33,3 % | 6 | 6 | 0 | 5 |
| 30 | K (kết hợp) | 14 | 4 | 44,4 % | 8 | 8 | 1 | 4 |
| 30 | S (độ sáng) | 12 | 7 | 77,8 % | 23 | 23 | 11 | 4 |
| 60 | H (bất định) | 15 | 5 | 55,6 % | 12 | 11 | 0 | 10 |
| 60 | K (kết hợp) | 19 | 8 | 88,9 % | 22 | 16 | 5 | 4 |
| 60 | S (độ sáng) | 18 | 9 | 100 % | 34 | 31 | 17 | 4 |

**Nhận xét.**
- **S phủ phiên tối tốt nhất ở cả hai mức ngân sách.** Với 30 suất, S phủ 7/9 phiên tối, trong khi K phủ 4 và H phủ 3. Với 60 suất, S phủ đủ 9/9, K phủ 8 và H phủ 5. Lợi thế rõ nhất khi ngân sách nhỏ: với cùng 30 suất, S lấy 23 khung thuộc phiên tối, gần gấp ba K (8 khung).
- **S không bị điểm mù của M0.** H loại mọi khung có `bat_dinh = None`. K chỉ vớt được các khung này nhờ phần ngẫu nhiên (5 khung ở mức 60 suất). S chọn 17 khung như vậy ở mức 60 suất vì tín hiệu độ sáng không cần M0 đề xuất gì. Trong pool, 41,7 % khung thuộc phiên tối là loại M0 không đề xuất người (40/96), so với 20,2 % ở phiên sáng (35/173).
- **Đánh đổi.**
  - Độ sáng không cho biết khung có người hay không. Một phần suất của S có thể rơi vào khung tối không có người, như U0007 trong mẫu đã gán của B (0 người).
  - S cũng phủ ít phiên tổng hơn K ở mức 60 suất (18 so với 19), vì ưu tiên dồn suất cho phiên tối.
  - Bảng trên mới đo **độ phủ**, chưa đo **hiệu quả**. Muốn biết S có làm recall người lát tối tăng hơn K hay không, phải thực sự gán nhãn danh sách của S và train thêm một mô hình B′, rồi so với B trên cùng test và cùng giao thức.

**Đề xuất.** Kết hợp hai tín hiệu: dùng độ sáng để **phân tầng** (dành cố định một phần ngân sách cho phiên tối), và trong mỗi tầng dùng bất định cộng mẫu ngẫu nhiên như K. Cách này giữ được độ phủ phiên tối của S, đồng thời vẫn ưu tiên những khung mà mô hình dễ sai.
