# Self-Attentive Sequential Recommendation

**Paper:** [https://arxiv.org/pdf/1808.09781](https://arxiv.org/pdf/1808.09781)
**Code:** [https://github.com/kang205/SASRec](https://github.com/kang205/SASRec)

## 🧠 Vấn Đề Là Gì?

Sequential recommendation cần cân bằng giữa hai thái cực:

- **Markov Chains (MC):** chỉ nhìn 1–2 item gần nhất → nhanh, tốt trên sparse data, nhưng bỏ qua long-range patterns.
    
- **RNN/GRU (GRU4Rec):** nhìn toàn bộ lịch sử → tốt trên dense data, nhưng sequential computation (không parallel được), và $O(n)$ path length khiến long-range dependency khó học.
 

SASRec dùng self-attention để lấy điểm mạnh của cả hai: nhìn toàn bộ lịch sử như RNN, nhưng tự động "focus" vào ít item liên quan nhất như MC.

---

## 🏗️ Kiến Trúc Tổng Thể


```
User sequence: [s1, s2, s3, ..., sn]
       ↓
[Embedding Layer] Item Embedding + Positional Embedding
       ↓
[Self-Attention Block × b]
   ├─ Masked Self-Attention (causal)
   ├─ Point-Wise FFN
   └─ LayerNorm + Residual + Dropout
       ↓
[Prediction Layer] inner product với item embedding matrix
       ↓
Score vector → Top-K recommendation
```

---

## 📐 Chi Tiết Từng Component

### 1. Embedding Layer

Input sequence được truncate/pad về độ dài cố định $n$. Item embedding $M \in \mathbb{R}^{|I| \times d}$ cộng thêm learnable positional embedding $P \in \mathbb{R}^{n \times d}$:

$$\tilde{E} = \begin{bmatrix} M_{s_1} + P_1 \\ M_{s_2} + P_2 \\ \vdots \\ M_{s_n} + P_n \end{bmatrix}$$

Self-attention không có recurrence nên không biết thứ tự → positional embedding bù vào chỗ đó. Paper thử fixed sinusoidal PE (như Transformer gốc) nhưng learnable PE cho kết quả tốt hơn trong bài toán recommendation.

### 2. Self-Attention Block

Scaled dot-product attention chuẩn:

$$\text{Attention}(Q, K, V) = \text{softmax} \left( \frac{QK^T}{\sqrt{d}} \right) V$$

Với self-attention, $Q = K = V = \tilde{E} W^Q / W^K / W^V$. Scale $\frac{1}{\sqrt{d}}$ để tránh inner product quá lớn khi $d$ cao, khiến softmax bị "cứng" (gradient nhỏ).

**Causal masking** — cực kỳ quan trọng: khi predict item thứ $t+1$, model không được nhìn item $t+1, t+2, \dots$. SASRec mask toàn bộ attention weight từ $Q_i$ đến $K_j$ với $j > i$ về $-\infty$ trước softmax.

### 3. Point-Wise FFN

Self-attention là linear model — cộng weighted sum của values. FFN thêm non-linearity:

$$F_i = \text{FFN}(S_i) = \text{ReLU}(S_i W^{(1)} + b^{(1)}) W^{(2)} + b^{(2)}$$

Point-wise nghĩa là FFN apply độc lập từng position — không có interaction giữa $S_i$ và $S_j$, giữ causal property.

### 4. Residual + LayerNorm + Dropout

Mỗi sub-layer được wrap bằng:

$$g(x) = x + \text{Dropout}(g(\text{LayerNorm}(x)))$$

- **Residual:** cho phép low-level info (e.g., embedding của item cuối cùng) bypass thẳng lên layer trên — ablation study cho thấy bỏ RC là drop >10% performance.
    
- **LayerNorm:** normalize across features, không phụ thuộc batch size (khác BatchNorm) → ổn định hơn.
    
- **Dropout:** đặc biệt quan trọng với sparse datasets (dropout rate 0.5 vs dense 0.2).


### 5. Prediction Layer

Sau $b$ blocks, lấy output ở vị trí $t$ — ký hiệu $F_t^{(b)}$ — để predict item tiếp theo:

$$r_{i,t} = F_t^{(b)} M_i^T$$

**Shared Item Embedding** — dùng chung 1 embedding matrix $M$ cho cả input và output thay vì 2 matrix riêng. Ablation: unshared embedding drop >10% trên mọi dataset → overfitting khi số params quá lớn.

---

## ⚙️ Training

Binary cross-entropy loss, với 1 negative item được random sample mỗi time step:

$$-\sum_{S_u \in S} \sum_{t \in [1..n]} \left[ \log \sigma(r_{o_t, t}) + \sum_{j \notin S_u} \log (1 - \sigma(r_{j, t})) \right]$$

Optimizer: Adam, lr = 0.001, batch size = 128. Ignore padding positions khi tính loss.

---

## 🔢 Complexity

| **Aspect**        | **SASRec**                | **GRU4Rec**                   |
| ----------------- | ------------------------- | ----------------------------- |
| Time complexity   | $O(n^2d + nd^2)$          | $O(n \cdot d^2)$              |
| Sequential ops    | $O(1)$ — fully parallel   | $O(n)$ — must wait step $t-1$ |
| Thực tế GPU speed | 10x nhanh hơn CNN/RNN     | Chậm hơn vì sequential deps   |
| Space params      | $O(I \cdot d + nd + d^2)$ | $O(I \cdot d + d^2)$          |

$O(n^2d)$ từ self-attention nghe có vẻ đắt, nhưng vì fully parallelizable trên GPU nên wall-clock time vẫn nhanh hơn RNN nhiều.

---

## 📊 Kết Quả

Đánh giá trên 4 datasets, metric Hit@10 và NDCG@10:

| **Dataset**   | **Sparsity** | **Best Baseline** | **SASRec NDCG@10** | **Improvement**      |
| ------------- | ------------ | ----------------- | ------------------ | -------------------- |
| Amazon Beauty | Very sparse  | TransRec: 0.3020  | 0.3219             | +6.6% vs non-neural  |
| Amazon Games  | Sparse       | FPMC: 0.4680      | 0.5360             | +14.5% vs non-neural |
| Steam         | Medium       | GRU4Rec+: 0.5595  | 0.6306             | +12.7% vs neural     |
| MovieLens-1M  | Dense        | Caser: 0.5538     | 0.5905             | +6.6% vs neural      |

Key insight: SASRec là method duy nhất win trên cả sparse lẫn dense datasets — trong khi MC tốt ở sparse, RNN tốt ở dense, SASRec thắng cả hai nhờ adaptive attention.

---

## 🔍 Ablation Study — Cái Gì Quan Trọng Nhất?

| **Variant**          | **Beauty** | **Games** | **Verdict**    |
| -------------------- | ---------- | --------- | -------------- |
| Default              | 0.3142     | 0.5360    | ✅              |
| Unshared embedding   | 0.2437↓    | 0.4266↓   | ❌ Critical     |
| Remove Residual      | 0.2591↓    | 0.4303↓   | ❌ Critical     |
| Remove Dropout       | 0.2436↓    | 0.4375↓   | ❌ Critical     |
| Remove PE            | 0.3183     | 0.5301    | ⚠️ Minor       |
| b=0 (no attention)   | 0.2620↓    | 0.4745↓   | ❌ Critical     |
| b=2 (default)        |            |           | best balance ✅ |
| Multi-Head attention | 0.3080     | 0.5311    | ⚠️ Không giúp  |

Multi-head attention không cải thiện — khác với Transformer NLP. Lý do: item recommendation space ít "đa chiều ngữ nghĩa" hơn ngôn ngữ tự nhiên.

---

## 🔗 SASRec → gSASRec

SASRec có 1 limitation lớn: không handle sparse users tốt vì không có recurrent inductive bias. gSASRec fix điều này bằng cách kết hợp GRU vào self-attention block để tốt hơn trên sparse dataset như MARS — đây chính là lý do cái "g" ở đầu tên.