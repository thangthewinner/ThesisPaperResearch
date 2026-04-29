# gSASRec: Reducing Overconfidence in Sequential Recommendation Trained with Negative Sampling

**Paper:** [https://arxiv.org/pdf/2308.07192](https://arxiv.org/pdf/2308.07192)
**Code:** [https://github.com/asash/gsasrec](https://github.com/asash/gsasrec)

## 🧠 Vấn Đề Trung Tâm: Overconfidence

Paper này đặt câu hỏi ngược lại với BERT4Rec: "Tại sao SASRec tệ hơn BERT4Rec? Có phải vì bidirectional attention không?"

Câu trả lời: Không. Lý do thực sự là **overconfidence** — SASRec train với negative sampling (chỉ 1 negative/positive), khiến model học ước tính xác suất của positive items cao giả tạo.

Ví dụ cụ thể: với user 963 trong MovieLens-1M:

- **SASRec:** tổng xác suất tất cả items = 338.03 (25 item đầu đều $\approx 1.0$, model không phân biệt được chúng)
    
- **BERT4Rec:** tổng = 1.0 (đúng về mặt probability, do dùng Softmax)
    
- **gSASRec:** tổng = 1.06 (gần như calibrated)


---

## 📐 Tại Sao BCE + Negative Sampling → Overconfidence?

Chứng minh toán học (Theorem 5.1 + Corollaries):

Với BCE loss + uniform negative sampling rate $\alpha = \frac{k}{|I^-|}$, model hội tụ về:

$$\sigma(s_i) = \frac{\beta \cdot P(i)}{\alpha - \alpha P(i) + \beta P(i)}$$

Khi $\beta = 1$ (tức là BCE thường), SASRec dùng 1 negative nên $\alpha = \frac{1}{|I|-1} \rightarrow$:

$$\sigma(s_i) = \frac{P(i)|I| - P(i)}{P(i)|I| - 2P(i) + 1}$$

Khi item có $P(i) \gg \frac{1}{|I|}$ (item phổ biến), tử số $\approx$ mẫu số $\rightarrow \sigma(s_i) \approx 1 \rightarrow$ **overconfident**. Model không học được sự khác biệt tinh tế giữa top items — đây chính là điểm yếu gây NDCG kém.

---

## 💊 Giải Pháp: gBCE Loss

**Generalised Binary Cross-Entropy** thêm parameter $\beta$ vào sigmoid của positive item:

$$L_{gBCE_\beta} = -\frac{1}{|I_k^-| + 1} \left[ \log(\sigma_\beta(s_{i^+})) + \sum_{i \in I_k^-} \log(1 - \sigma(s_i)) \right]$$

**Corollary 5.1.1:** Nếu đặt $\beta = \alpha$ (bằng với negative sampling rate), model hội tụ về đúng prior distribution:

$$\sigma(s_i) = P(i)$$

Đây là điểm mấu chốt — gBCE là phiên bản calibrated của BCE.

### Trick Thực Tế (Theorem 5.2)

Không cần implement lại loss — chỉ cần transform positive scores trước khi feed vào BCE thông thường:

$$L_{gBCE_\beta}(s^+, s^-) = L_{BCE}(\gamma(s^+), s^-)$$

$$\gamma(s^+) = \log \left( \frac{1}{\sigma^{-\beta}(s^+) - 1} \right)$$

Cực kỳ tiện — dùng được `torch.nn.BCEWithLogitsLoss` sẵn có, chỉ cần thêm 1 dòng transform score.

### Reparametrize $\beta$ Độc Lập Với Sampling Rate

Vì $\alpha$ thay đổi theo từng dataset và số negatives, paper đề xuất dùng $t = \frac{\beta}{\alpha}$ như hyperparameter thay vì tune $\beta$ trực tiếp. Giá trị $t < 1 \rightarrow$ giảm confidence; $t = 1 \rightarrow$ BCE thường.

---

## 🏗️ gSASRec = SASRec + 2 Thay Đổi

gSASRec không thay đổi kiến trúc SASRec, chỉ thay đổi cách training:

| **Component**          | **SASRec**                      | **gSASRec**                     |
| ---------------------- | ------------------------------- | ------------------------------- |
| **Architecture**       | Self-Attention (unidirectional) | Giống hệt SASRec                |
| **Loss function**      | BCE                             | gBCE ($\beta = \alpha$)         |
| **Negatives/positive** | 1                               | $k$ (nhiều hơn, thường 256–512) |
| **Sampling**           | Uniform random                  | Uniform random                  |

Đơn giản nhưng hiệu quả: thêm negatives giúp estimate $\alpha$ chính xác hơn, gBCE giúp calibrate lại probabilities.

---

## 📊 Kết Quả

Ba datasets với NDCG@10 (full ranking — không dùng sampled metrics):

|**Dataset**|**BERT4Rec**|**SASRec**|**gSASRec**|**vs BERT4Rec**|
|---|---|---|---|---|
|MovieLens-1M|0.4818|0.4368|**0.5275**|+9.47% ✅|
|Steam|0.2261|0.2147|0.2228|-1.46% $\approx$ parity|
|Gowalla|N/A (too large)|0.0987|**0.1451**|+47.0% vs SASRec|

Gowalla (1.3M items) là test quan trọng nhất — BERT4Rec không thể train vì catalogue quá lớn, trong khi gSASRec cải thiện +47% so với SASRec.

### Thời Gian Training

| **Model**   | **ML-1M**       | **Steam**     |
| ----------- | --------------- | ------------- |
| BERT4Rec    | 100% (baseline) | 100%          |
| **gSASRec** | **-73% time**   | **-51% time** |

gSASRec vừa tốt hơn vừa nhanh hơn BERT4Rec đáng kể.

---

## 🔬 Ablation: Cái Gì Quan Trọng Hơn?

|**Variant**|**ML-1M NDCG@10**|
|---|---|
|SASRec (1 neg, BCE)|0.4368|
|SASRec (256 neg, BCE)|0.4811|
|SASRec (1 neg, gBCE)|0.4512|
|**gSASRec (256 neg, gBCE)**|**0.5275**|

$\rightarrow$ Cả hai đóng góp: nhiều negatives cải thiện nhiều hơn ($\sim 10\%$), gBCE cải thiện thêm ($\sim 3.5\%$). Kết hợp thì synergistic (+20.8% so với SASRec gốc).

---

## 🔗 Vì Sao Paper Này Fit Đồ Án

Dataset MARS là e-learning sparse — số lượng items vừa phải nhưng interaction rất thưa. Đây là scenario gSASRec design để giải quyết:

```
BPR-MF → GRU4Rec → SASRec → BERT4Rec
                       ↓
                   gSASRec
              (fix overconfidence, 
               scale to large catalogue, 
               faster than BERT4Rec)
```

**Key argument cho đồ án:** "Dùng gSASRec thay SASRec vì MARS sparse $\rightarrow$ SASRec sẽ overconfident $\rightarrow$ gBCE + more negatives giúp calibrate đúng, không cần BERT4Rec vốn không scale được".