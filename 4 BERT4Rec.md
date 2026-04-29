## BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer

**Paper:** [https://arxiv.org/pdf/1904.06690](https://arxiv.org/pdf/1904.06690)
**Viblo:** [paper-reading-bert4rec](https://viblo.asia/p/paper-reading-bert4rec-sequential-recommendation-with-bidirectional-encoder-representations-from-transformer-r1QLxxeOLAw)
**Code:** [https://github.com/FeiSun/BERT4Rec](https://github.com/FeiSun/BERT4Rec)

## 🧠 Vấn Đề Với SASRec

SASRec dùng causal (left-to-right) mask — khi predict item $t+1$, chỉ nhìn $v_1, \dots, v_t$. Tác giả lập luận đây là sub-optimal vì:

- **Giới hạn representation power:** Mỗi item chỉ encode thông tin từ phía trái, bỏ qua context bên phải.
    
- **Giả định rigid order quá mạnh:** Trong thực tế, hành vi user không phải lúc nào cũng có strict left-to-right causality — người mua đồ không nhất thiết follow một chuỗi cứng nhắc.


**Ý tưởng:** Dùng bidirectional self-attention để mỗi item có thể nhìn cả hai phía → representation phong phú hơn.

---

## 🚧 Vấn Đề Khi Dùng Bidirectional

Nếu dùng bidirectional thẳng để predict "next item", sẽ xảy ra **information leakage** — item cần predict ở position $t$ sẽ "thấy" chính nó qua context hai chiều, khiến task trở nên trivial và model không học được gì.

**Giải pháp:** Mượn **Cloze task** từ BERT — thay vì predict next item, randomly mask một số items trong sequence rồi dự đoán chúng dựa vào context 2 phía:

Plaintext

```
Input gốc:  [v1,  v2,  v3,  v4,  v5]
Sau masking: [v1, [M],  v3, [M],  v5]
Labels:      [M]1 = v2,  [M]2 = v4
```

---

## 🏗️ Kiến Trúc BERT4Rec

Plaintext

```
Input sequence (truncated to N items)
       ↓
[Embedding Layer] Item Embedding + Learnable Positional Embedding
       ↓
[Transformer Layer × L] (BIDIRECTIONAL — không có causal mask)
   ├─ Multi-Head Self-Attention (full attention, mọi position thấy nhau)
   ├─ Position-wise FFN với GELU activation
   └─ LayerNorm + Residual + Dropout
       ↓
[Output Layer] FFN(hL_t) → softmax over |V| items
```

**Điểm khác với SASRec:** Không có causal mask → $Q_i$ attend đến tất cả $K_j$, $j \neq i$.

---

## 📐 Chi Tiết Kỹ Thuật

### Multi-Head Self-Attention

$$MH(H^l) = [head_1; \dots; head_h] W^O$$

$$head_i = \text{Attention}(H^l W_i^Q, H^l W_i^K, H^l W_i^V)$$

$$\text{Attention}(Q, K, V) = \text{softmax} \left( \frac{QK^T}{\sqrt{d/h}} \right) V$$

Scale bằng $\sqrt{d/h}$ thay vì $\sqrt{d}$ vì project xuống $d/h$ dimensions per head.

### FFN với GELU thay ReLU

$$\text{FFN}(x) = \text{GELU}(x W^{(1)} + b^{(1)}) W^{(2)} + b^{(2)}$$

$$\text{GELU}(x) = x \Phi(x)$$

GELU (Gaussian Error Linear Unit) smooth hơn ReLU — không có hard zero threshold, gradient mượt hơn ở vùng âm. Theo OpenAI GPT và BERT, GELU cho kết quả tốt hơn ReLU trong Transformer.

### Cloze Training Loss

$$L = \frac{1}{|S_u^m|} \sum_{v_m \in S_u^m} -\log P(v_m = v_m^* \mid S'_u)$$

Mask proportion $\rho$ được tune per-dataset: $\rho=0.6$ cho Beauty, $\rho=0.2$ cho MovieLens.

### Test-time Strategy

Train dùng Cloze (predict masked items) nhưng test cần predict next item → mismatch. Fix bằng cách **append [mask] vào cuối sequence** lúc inference, predict dựa trên hidden state của [mask] đó. Ngoài ra, trong training cũng thêm samples chỉ mask item cuối cùng → hoạt động như fine-tuning cho task thực tế.

---

## ⚡ Lợi Thế Của Cloze Objective

|**Aspect**|**SASRec (next-item)**|**BERT4Rec (Cloze)**|
|---|---|---|
|Samples per sequence (length $n$)|$n$|$\binom{n}{k}$ với $k$ items masked|
|Context per item|Left only|Left + Right|
|Train/Test consistency|✅ Perfect|⚠️ Cần workaround|
|Representation quality|Unidirectional|Richer (bidirectional)|

Với sequence dài 50, mask 10 items → số tổ hợp samples lớn hơn nhiều → model train được robust hơn.

---

## 📊 Kết Quả

Đánh giá trên 4 datasets (Beauty, Steam, ML-1m, ML-20m) với HR@10, NDCG@10, MRR:

| **Dataset** | **Density**         | **SASRec NDCG@10** | **BERT4Rec NDCG@10** | **Improvement** |
| ----------- | ------------------- | ------------------ | -------------------- | --------------- |
| Beauty      | 0.02% (very sparse) | 0.1633             | 0.1862               | +14.02%         |
| Steam       | 0.10%               | 0.2147             | 0.2261               | +5.31%          |
| ML-1m       | 4.79% (dense)       | 0.4368             | 0.4818               | +10.32%         |
| ML-20m      | 0.54%               | 0.4665             | 0.5340               | +14.47%         |

BERT4Rec cải thiện trung bình +7.24% HR@10, +11.03% NDCG@10, +11.46% MRR so với best baseline.

---

## 🔬 Ablation: Bidirectional vs Cloze — Cái Nào Quan Trọng Hơn?

Paper tách biệt 2 yếu tố bằng cách test "BERT4Rec với 1 mask duy nhất":

|**Model**|**Beauty HR@10**|**ML-1m NDCG@10**|
|---|---|---|
|SASRec|0.2653|0.4368|
|BERT4Rec (1 mask — chỉ bidirectional)|0.2940|0.4696|
|**BERT4Rec (full Cloze)**|**0.3025**|**0.4818**|

→ **Bidirectional architecture** đóng góp chính, **Cloze objective** với multiple masks đóng góp thêm một phần.

---

## 🔗 Toàn Cảnh Papers 


```
BPR-MF (2009)         → Pairwise ranking loss từ implicit feedback
    ↓
GRU4Rec (2016)        → Sequential model (GRU) + BPR/TOP1 loss
    ↓
SASRec (2018)         → Replace GRU bằng Self-Attention (unidirectional)
    ↓
BERT4Rec (2019)       → Bidirectional Self-Attention + Cloze task
    ↓
gSASRec               → SASRec + GRU hybrid cho sparse data
```

BERT4Rec không phải baseline trực tiếp trong gSASRec vì nó bidirectional (khó áp dụng cho strict next-item prediction online), nhưng là context quan trọng để hiểu tại sao SASRec còn room để improve.