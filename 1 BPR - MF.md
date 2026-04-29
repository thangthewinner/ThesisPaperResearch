# BPR - Bayesian Personalized Ranking from Implicit Feedback

**Paper:** [https://arxiv.org/pdf/1205.2618](https://arxiv.org/pdf/1205.2618)
**Code:** [https://github.com/shah314/BPR](https://github.com/shah314/BPR)

## 🧠 Vấn Đề Là Gì?
 
BPR giải quyết bài toán **item recommendation từ implicit feedback** — tức là dữ liệu kiểu "user đã click/mua/xem cái gì", không phải "user cho rating bao nhiêu sao".

**Vấn đề cốt lõi:** Với implicit feedback, mày chỉ biết **positive** (user đã tương tác), còn **non-observed** thì không biết là user ghét hay chưa thấy bao giờ.

**Cách cũ làm gì sai?** Các method như WR-MF lấy tất cả non-observed = negative (gán label $0$), rồi train model dự đoán score từng item. Vấn đề: những item model cần rank trong tương lai lại bị train như là "negative" → model bị confuse, phải dựa vào regularization để không overfit hoàn toàn.

---

## 💡 Ý Tưởng Cốt Lõi: Pairwise Ranking

Thay vì hỏi _"user thích item này không?"_, BPR hỏi: _"user thích item $i$ hơn item $j$ không?"_.

**Training data** được tạo ra dưới dạng **triple** $(u, i, j)$:

- $i$: item user **đã** tương tác.
    
- $j$: item user **chưa** tương tác.
    
- **Giả định:** user thích $i$ hơn $j$, ký hiệu $i >_u j$.

$$D_S := \{(u, i, j) \mid i \in I^+_u \wedge j \in I \setminus I^+_u\}$$

Điều này hay hơn cách cũ vì: **test data và train data hoàn toàn disjoint** — những cặp item chưa được observed chính là thứ cần rank ở test time.

---

## 📐 BPR-Opt: Tiêu Chí Tối Ưu

Dùng Bayesian, tao muốn tìm $\Theta$ maximize posterior:

$$p(\Theta \mid >_u) \propto p(>_u \mid \Theta) \cdot p(\Theta)$$

**Likelihood** — xác suất user thích $i$ hơn $j$ được define qua sigmoid:

$$p(i >_u j \mid \Theta) := \sigma(\hat{x}_{uij}(\Theta))$$

trong đó $\hat{x}_{uij} = \hat{x}_{ui} - \hat{x}_{uj}$ là hiệu score của 2 items.

**Prior** — regularization dưới dạng Gaussian: $p(\Theta) \sim \mathcal{N}(0, \lambda_\Theta I)$.

**Objective cuối cùng (BPR-Opt)** (log posterior) là:

$$\text{BPR-Opt} := \sum_{(u,i,j) \in D_S} \ln \sigma(\hat{x}_{uij}) - \lambda_\Theta \|\Theta\|^2$$

Cái này tương đương **maximize AUC** — thay vì dùng Heaviside không differentiable, BPR dùng $\ln \sigma(x)$ (smooth hơn, motivated bởi MLE).

---

## ⚙️ LearnBPR: Thuật Toán Học

Không dùng full gradient descent (quá chậm, $O(|S| |I|)$ triples) cũng không dùng user-wise SGD (converge kém do quá nhiều update liên tiếp cho cùng 1 user-item pair).

**LearnBPR = SGD với bootstrap sampling** — random sample triple $(u, i, j)$ uniformly:


```
repeat:
    sample (u, i, j) randomly from D_S
    Θ ← Θ + α * (gradient + regularization)
until convergence
```

**Gradient update cụ thể:**

$$\Theta \leftarrow \Theta + \alpha \left( \frac{e^{-\hat{x}_{uij}}}{1 + e^{-\hat{x}_{uij}}} \cdot \frac{\partial \hat{x}_{uij}}{\partial \Theta} - \lambda_\Theta \Theta \right)$$

Converge nhanh hơn user-wise SGD rất nhiều (paper chứng minh empirically).

---

## 🔢 BPR-MF: Áp Dụng Vào Matrix Factorization

Đây là phần "MF" trong tên BPR-MF. Model MF xấp xỉ user-item matrix bằng:

$$\hat{x}_{ui} = \langle w_u, h_i \rangle = \sum_{f=1}^k w_{uf} \cdot h_{if}$$

- $W \in \mathbb{R}^{|U| \times k}$: user latent matrix.
    
- $H \in \mathbb{R}^{|I| \times k}$: item latent matrix.
    
- $k$: số chiều latent space.


**Score pairwise:** $\hat{x}_{uij} = \hat{x}_{ui} - \hat{x}_{uj} = \langle w_u, h_i - h_j \rangle$.

**Gradient cụ thể cho MF:**

|**Parameter**|**Gradient**|
|---|---|
|$w_{uf}$|$h_{if} - h_{jf}$|
|$h_{if}$ (positive item)|$w_{uf}$|
|$h_{jf}$ (negative item)|$-w_{uf}$|

Dùng 3 regularization constants riêng: $\lambda_W$ cho users, $\lambda_{H^+}$ cho positive items, $\lambda_{H^-}$ cho negative items.

---

## 📊 Kết Quả

Đánh giá trên 2 dataset (Rossmann online shop 10k users/4k items, Netflix 10k users/5k items) bằng **AUC**:

|**Method**|**Rossmann AUC**|**Netflix AUC**|
|---|---|---|
|**BPR-MF**|**~0.90**|**~0.92**|
|WR-MF|~0.85|~0.88|
|SVD-MF|~0.80 (drops)|~0.80 (drops)|
|Cosine-kNN|~0.77|~0.80|
|Most Popular|~0.74|~0.77|

**Key insight từ kết quả:** BPR-MF 8 dimensions đạt AUC tương đương WR-MF 128 dimensions trên Netflix — tức là optimize đúng criterion quan trọng hơn tăng model capacity.

---

## 🔑 Tóm Gọn Đóng Góp Chính

- **BPR-Opt:** Loss function pairwise, derived từ Bayesian MAP, tương đương smooth AUC.
    
- **LearnBPR:** Bootstrap SGD sampling — nhanh, scale tốt với implicit data.
    
- **BPR-MF & BPR-kNN:** Áp dụng framework BPR vào 2 model class phổ biến.
    
- **Triết lý cốt lõi:** "Optimize model cho đúng task (ranking), không phải task gần đúng (regression/classification từng item)".


Paper này cực kỳ foundational — hầu hết recommender system sau này (LightGCN, SASRec, gSASRec) đều dùng BPR loss hoặc variant của nó làm tr
aining objective.