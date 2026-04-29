# SESSION-BASED RECOMMENDATIONS WITH RECURRENT NEURAL NETWORKS

**Paper:** [https://arxiv.org/pdf/1511.06939](https://arxiv.org/pdf/1511.06939)
**Code:** [https://github.com/hidasib/GRU4Rec](https://github.com/hidasib/GRU4Rec)

## 🧠 Vấn Đề Là Gì?

Session-based recommendation xảy ra khi mày không có user profile dài hạn — chỉ biết user đang click gì trong session hiện tại. Ví dụ: user ghé một shop nhỏ, không login, click vài cái rồi đi — làm sao recommend tiếp?

**Cách cũ** là item-to-item similarity (Amazon-style): "người xem item này cũng xem item kia."

**Vấn đề:** chỉ nhìn last click, bỏ qua toàn bộ lịch sử sequence trong session. BPR-MF cũng không dùng được thẳng vì không có user vector cho session mới.

---

## 💡 Ý Tưởng Cốt Lõi

Mô hình hóa session như một chuỗi sự kiện theo thời gian bằng GRU. Mỗi click = một bước thời gian, hidden state của GRU = "trạng thái session đến thời điểm hiện tại", output = score của tất cả items để predict item tiếp theo.

$$h_t = (1 - z_t) h_{t-1} + z_t \hat{h}_t$$

- $z_t$: **update gate** — kiểm soát bao nhiêu từ hidden state cũ được giữ lại.
    
- $\hat{h}_t$: **candidate activation** — thông tin mới từ click hiện tại.
    
- $r_t$: **reset gate** — quyết định quên bao nhiêu từ quá khứ.


GRU tốt hơn vanilla RNN (vanishing gradient) và LSTM (ít params hơn, thực nghiệm cho kết quả tốt hơn trong paper này).

---

## ⚙️ 3 Modification Quan Trọng

### 1. Session-Parallel Mini-Batches

NLP dùng sliding window trên câu → không hợp với session vì session dài ngắn khác nhau rất nhiều (2 đến vài trăm clicks).

GRU4Rec xếp nhiều session song song, mỗi column trong mini-batch là một session khác nhau. Khi session nào kết thúc thì reset hidden state về 0 và load session mới vào slot đó:


```
Session1: [e1,1 → e1,2 → e1,3 → e1,4]
Session2: [e2,1 → e2,2]
Session3: [e3,1 → e3,2 → e3,3 → e3,4 → e3,5]

Mini-batch1: [e1,1, e2,1, e3,1]
Mini-batch2: [e1,2, e2,2, e3,2]  ← session2 kết thúc, load session4
Mini-batch3: [e1,3, e4,1, e3,3]
```

### 2. Output Sampling

Với 37k+ items, tính score tất cả items mỗi step = quá tốn. GRU4Rec dùng các items khác trong cùng mini-batch làm negative samples — tự nhiên là popularity-based sampling vì item phổ biến xuất hiện nhiều hơn trong batch.

### 3. Ranking Loss (BPR & TOP1)

Pointwise loss (cross-entropy) bất ổn định — model cố tăng score item đúng nhưng negative push yếu → diverge.

**BPR loss (quen rồi đúng không):**

$$L_s = -\frac{1}{N_S} \sum_{j=1}^{N_S} \log \sigma(\hat{r}_{s,i} - \hat{r}_{s,j})$$

**TOP1 loss (novel — do tác giả tự thiết kế):**

$$L_s = \frac{1}{N_S} \sum_{j=1}^{N_S} \sigma(\hat{r}_{s,j} - \hat{r}_{s,i}) + \sigma(\hat{r}_{s,j}^2)$$

- **Term 1:** penalize khi negative item score cao hơn positive.
    
- **Term 2:** regularize để force negative items có score $\approx 0$ (ngăn scores drift lên vô tận).


---

## 📊 Kiến Trúc Tổng Thể


```
Input: item click (1-of-N encoding, size = |I|)
   ↓
[Optional Embedding Layer]
   ↓
GRU Layer (100 or 1000 units)
   ↓
[Optional Feedforward Layers]
   ↓
Output: score vector (size = |I|) → top-K recommendations
```

**Input encoding:** 1-of-N (one-hot) thắng embedding layer trong thực nghiệm — surprising nhưng có thể vì item space sparse. Single GRU layer cũng tốt hơn multi-layer vì sessions ngắn không cần multiple time scales.

---

## 📈 Kết Quả

Đánh giá trên RSC15 (e-commerce, 7.9M sessions) và VIDEO (YouTube-like, 3M sessions) bằng **Recall@20** và **MRR@20**:

|**Method**|**RSC15 Recall@20**|**RSC15 MRR@20**|**VIDEO Recall@20**|**VIDEO MRR@20**|
|---|---|---|---|---|
|Item-KNN (best baseline)|0.5065|0.2048|0.5508|0.3381|
|BPR-MF|0.2574|0.0618|0.0692|0.0374|
|**GRU4Rec TOP1-1000**|**0.6206 (+22.5%)**|**0.2693 (+31.5%)**|**0.6624 (+20.3%)**|**0.3891 (+15.1%)**|
|**GRU4Rec BPR-1000**|**0.6322 (+24.8%)**|**0.2467 (+20.5%)**|0.6311|0.3136|

GRU4Rec cải thiện 20–31% so với item-KNN — đây là kết quả rất significant.

---

## 🔗 Liên Hệ Đồ Án

| **Paper**    | **Input**                        | **Model**            | **Training Loss** |
| ------------ | -------------------------------- | -------------------- | ----------------- |
| **BPR-MF**   | User-item matrix                 | MF                   | BPR-Opt           |
| **GRU4Rec**  | Session clicks (stateless users) | GRU                  | BPR / TOP1        |
| **gSASRec**  | Sequential interactions          | Self-Attention + GRU | BPR               |

GRU4Rec là bước trung gian giữa BPR-MF và SASRec/gSASRec: cùng dùng BPR loss nhưng thay MF bằng sequence model (GRU), sau này SASRec thay GRU bằng self-attention để capture long-range dependency tốt hơn.