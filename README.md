# ginient-lab

Mô phỏng chính xác quy mô nhỏ của thước đo rối **Gini-Uniformity** cho
trạng thái thuần hai phía, dựa trên abstract của arXiv:2612.30566
(Yang, Xu, Fei & Luo, nộp 18/12/2026): entropy von Neumann và một số
thước đo kiểu concurrence phân kỳ hoặc bão hòa theo chiều địa phương
và không phân biệt được các trạng thái cùng entropy nhưng phổ Schmidt
khác nhau; tác giả đề xuất thước đo Gini-Uniformity từ hệ số Schmidt,
khẳng định thỏa tiên đề thước đo rối, có chặn dưới qua tiêu chí PPT và
realignment, có quan hệ monogamy, và cho chỉ thị rối ba phía thật ngay
cả khi tangle thất bại.

Lab này chỉ đọc được abstract (link toàn văn trên trang abs bị lệch
hướng) và abstract không in công thức định nghĩa, nên phần dưới là
**tái dựng tường minh hai biến thể tự nhiên**, mọi kết quả đều gắn nhãn
biến thể, không tuyên bố tái lập chứng minh của tác giả:

- **`U_p`** — độ đều Gini chuẩn hoá của *xác suất* Schmidt
  `p_i = λ_i²` trên toàn chiều địa phương `d` (giữ cả số 0):
  `U_p = 1 − Σ_{i,j}|p_i − p_j| / (2(d−1))`, bằng 0 ở phổ tích và 1 ở
  phổ đều.
- **`U_λ`** — cùng construction áp lên *hệ số* Schmidt `λ_i` (Gini
  tổng quát `Σ|λ_i−λ_j|/(2d·Σλ)`, cùng chuẩn hoá).
- **`U_rank`** — `U_p` chỉ trên các xác suất Schmidt khác 0 (thay `d`
  bằng hạng Schmidt; hạng 1 định nghĩa bằng 0).

Toàn bộ đường kiểm chứng dùng thư viện chuẩn Python, chính xác tuyệt
đối bằng `Fraction` (kể cả so sánh entropy của phổ hữu tỉ, bằng cách
so số nguyên `Π n_i^{n_i}`); float chỉ xuất hiện ở đại lượng vốn vô tỉ
(giá trị entropy, `S = Σλ_i`, concurrence trạng thái tổng quát) và
được ghi rõ.

## Phát hiện chính

1. **Phổ phẳng hạng `r` trong chiều `d`: `U_p = (r−1)/(d−1)` chính
   xác**, trong khi `U_rank = 1` với mọi `r ≥ 2` và entropy là
   `log₂ r` không phụ thuộc `d`. Tức `U_p` phạt việc nhúng vào không
   gian lớn hơn (Bell state trong `d = 4` chỉ được `1/3`), còn
   `U_rank` thì không — hai quy ước cho hai thước đo khác hẳn nhau.
   Với phổ phẳng, `U_λ = U_p` (Gini bất biến theo thang đo).
2. **`U_rank` không liên tục, `U_p` thì có.** Phổ
   `(1/2−ε/2, 1/2−ε/2, ε)` có `U_rank → 1/2` khi `ε → 0⁺` nhưng tại
   `ε = 0` hạng tụt xuống 2 và `U_rank = 1`: bước nhảy đúng `1/2`.
   `U_p` liên tục, thậm chí Lipschitz-1 theo chuẩn L1 trên census, và
   **tuyến tính chính xác trong buồng đã sắp xếp**: với `p` giảm dần,
   `U_p = 1 − Σ_i (d−2i+1)p_i/(d−1)`, nên trung điểm của hai phổ đã
   sắp xếp cho đẳng thức Jensen ở mọi cặp census (561/561, `d = 4`,
   mẫu số 12); tính lõm chỉ cắn khi trộn hai thứ tự khác nhau
   (33/34 phổ tăng nghiêm ngặt khi lấy trung điểm với bản đảo ngược).
3. **Census phổ hữu tỉ mẫu số 12**: `d = 3/4/5` có 19/34/47 phổ nhưng
   chỉ 12/17/22 giá trị `U_p` phân biệt (va chạm tối đa 4 phổ một giá
   trị) — `U_p` thô hơn purity (15/26/30 giá trị). Thứ tự theo `U_p`
   bất đồng với entropy ở 1,8–2,4% cặp, với purity ở 0–2,4%, với
   `S = Σλ_i` ở 3,7–5,8% (entropy so chính xác, `S` bằng Decimal 60
   chữ số): các thước đo gần như đồng thứ tự nhưng không trùng.
4. **Cùng entropy khác `U_p`, và ngược lại.** `(1/4,1/4,1/4,1/4,0)` và
   `(1/2,1/8,1/8,1/8,1/8)` cùng entropy đúng 2 bit (kiểm chứng nguyên
   chính xác) nhưng `U_p = 3/4` so `5/8` — đúng hiện tượng abstract
   nêu. Ngược lại `(5/6,1/12,1/12,0)` và `(3/4,1/4,0,0)` cùng
   `U_p = 1/6` nhưng entropy khác nhau; `(3/4,1/12,1/12,1/12)` và
   `(1/3,1/3,1/3,0)` cùng `S = √3` (cùng chuẩn PPT/realignment) nhưng
   `U_p = 1/3` so `2/3`. Mẫu số 12 quá thô để tách purity khỏi `U_p`
   (cùng purity ⇒ cùng `U_p` ở `d = 4`), mẫu số 20 tách được:
   `(7/10,1/10,1/10,1/10)` và `(3/5,2/5,0,0)` cùng purity `13/25`,
   `U_p` khác nhau.
5. **Đơn điệu LOCC đứng vững ở biến thể `U_p`.** Census `d = 4` mẫu số
   12: 483 cặp so được bằng majorization, 0 vi phạm (phổ tập trung hơn
   không bao giờ có `U_p` lớn hơn) — hệ quả của dạng tuyến tính theo
   thứ tự ở mục 2. 20.000 phép chuyển Robin Hood có hạt giống: `U_p`
   và `U_λ` đều không giảm lần nào (với `U_λ` đây là bằng chứng số,
   chưa có chứng minh tay trong lab). Xác suất chuyển đổi Vidal chính
   xác: `(9/10,1/10)` (`U_p = 1/5`) lên Bell (`U_p = 1`) với xác suất
   đúng `1/5`, lên `(3/4,1/4)` với `2/5`; hạng Schmidt không tăng
   được (`(1/2,1/2,0,0)` → đều `d = 4` có `P = 0`).
6. **Chặn PPT/realignment trong chuẩn hoá này là chặn trên, không phải
   chặn dưới.** Với `S = Σλ_i`, chuẩn trace PPT/realignment của trạng
   thái thuần là `S²`, và lab chứng minh tay
   `U_p ≤ (S²−1)/(d−1)`: vế phải bằng
   `2Σ_{i<j}λ_iλ_j/(d−1)`, bất đẳng thức tương đương
   `Σ_{i<j}[2λ_iλ_j + p_i − p_j] ≥ d−1`, đúng vì từng hạng
   `≥ p_i + p_j` khi `λ_i ≥ λ_j` và `Σ_{i<j}(p_i+p_j) = d−1`. Đẳng
   thức đúng cho phổ phẳng mọi hạng. Không có chặn dưới tuyến tính
   dương: ở `d = 2`, `p = (1−t, t)` cho tỉ lệ
   `U_p/(S²−1) = √(t/(1−t)) → 0`. Tương tự
   `U_p ≤ (1−Σp_i²)/(1−1/d)` (entropy tuyến tính chuẩn hoá, tức
   Gini–Simpson) vì `Σ_{i<j}(p_i−p_j) ≥ Σ_{i<j}(p_i−p_j)² = dΣp_i²−1`;
   đẳng thức chỉ ở phổ đều và phổ tích. Nếu bài báo có chặn dưới PPT
   thì chuẩn hoá/định nghĩa của họ phải khác hai biến thể ở đây —
   điểm cần đối chiếu khi đọc được toàn văn.
7. **Monogamy và chỉ thị ba phía: residual Gini bắt được W, tangle
   không.** Với hai qubit, `U_p` của trạng thái thuần là
   `f(C) = 1 − √(1−C²)` theo concurrence `C`; `f` tăng và lồi nên
   convex roof của `U_p` trên trạng thái hỗn hợp hai qubit là đúng
   `f(C(ρ))` (Jensen + phân rã tối ưu Wootters cùng concurrence; với
   trạng thái cặp của W, phân rã tường minh
   `(|00⟩ ± |01⟩ ± |10⟩)/√3` đạt `C = 2/3`). Residual
   `U_p(A|BC) − f(C_AB) − f(C_AC)` luôn `≥ 0` cho trạng thái thuần ba
   qubit: theo Coffman–Kundu–Wootters chỉ cần
   `f(√(x+y)) ≥ f(√x) + f(√y)`, tương đương
   `√(1−x) + √(1−y) ≥ 1 + √(1−x−y)`, bình phương rút về
   `(1−a)(1−b) ≥ 0`. Số liệu: GHZ residual 1; **W residual
   `2/3 − 2(1−√5/3) ≈ 0,157` trong khi tangle = 0**; họ Acín
   `(|000⟩ + t|100⟩ + |101⟩ + |110⟩)/√(3+t²)` tangle = 0 mọi `t`
   nhưng residual `≈ 0,0249` tại `t = 1`, `≈ 0,0019` tại `t = 2`;
   trạng thái biseparable/tích residual đúng 0. 317 trạng thái ba
   qubit ngẫu nhiên có hạt giống với mọi lát cắt `U ≥ 0,3`: residual
   nhỏ nhất `≈ 0,057`, không ca âm nào.
8. **Bão hoà theo chiều.** Phổ đều: `U_p = U_λ = 1` mọi `d`, entropy
   `log₂ d` phân kỳ (12 bit ở `d = 4096`), thước đo kiểu concurrence
   `√(2(1−Σp²))` bão hoà `√2` — đúng bức tranh abstract mô tả, và
   chuẩn hoá Gini ở đây chọn phía "không phân kỳ, không bão hoà dưới
   1" nhưng đổi lại là phạt nhúng chiều ở mục 1.

## Chạy

```bash
python3 -m unittest discover -s tests   # 32 test
python3 benchmarks/benchmark.py         # 15 bảng, ~40 giây
```

## Giới hạn

Chỉ abstract được đọc; định nghĩa gốc của tác giả (trên `p` hay `λ`,
theo `d` hay theo hạng, chuẩn hoá nào) chưa đối chiếu được, và chặn
dưới PPT/realignment trong abstract không khớp hai biến thể tái dựng
ở đây (mục 6) — đó là câu hỏi mở chính. Monogamy mới chứng minh cho
ba qubit qua convex roof hai qubit; hệ nhiều phía/chiều cao hơn,
tiên đề thước đo đầy đủ (đơn điệu LOCC trung bình cho `U_λ`, tính
cộng tính) và chỉ thị nhiều vật thể của bài báo chưa được tái dựng.

## English summary

Exact small-system simulation of Gini-Uniformity entanglement
(arXiv:2612.30566, abstract only — the defining formula is not in the
abstract, so two natural reconstructions are studied and labelled):
normalized Gini uniformity of Schmidt probabilities `U_p`, of Schmidt
coefficients `U_λ`, and rank-restricted `U_rank`, all in exact
`Fraction` arithmetic including exact entropy comparisons. Findings:
flat rank-`r` spectra give `U_p = (r−1)/(d−1)` (embedding is
penalized, unlike entropy and `U_rank`); `U_rank` is discontinuous
(jump 1/2) while `U_p` is piecewise linear and linear in the sorted
chamber; rational-spectrum censuses show 2–6% ordering discordance
against entropy/purity/`Σλ`; equal-entropy spectra with different
`U_p` and vice versa; majorization monotonicity holds with 0 census
violations and exact Vidal probabilities; the PPT/realignment
quantity `(S²−1)/(d−1)` bounds `U_p` from above (hand proof, equality
for flat spectra) with no positive linear lower bound, and
`U_p` is also below normalized linear entropy; the two-qubit convex
roof is `1−√(1−C²)`, giving a tripartite Gini residual that is
`≈0.157` for W and positive on the Acín family where the tangle
vanishes, and exactly 0 for biseparable states.
