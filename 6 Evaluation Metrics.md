
## Evaluation Metrics 

Tất cả metrics dưới đây đều được tính theo leave-one-out + full ranking: last item của mỗi user = ground truth test item, rank trong toàn bộ 950 items.

### 🔧 Setup Chung: Leave-One-Out


```
Sequence user u: [v1, v2, v3, v4, v5, v6]
                 ─────────────────  ──  ──
                 Train             Val  Test

Model predict: top-K items từ 950 items
Ground truth: v6 (last item)
```

Mỗi user cho ra 1 ranked list và 1 ground truth item. Tất cả metrics tính trên list đó, rồi average across all users.

### 1. Hit Rate@K (HR@K)

Câu hỏi: Ground truth item có xuất hiện trong top-K không?

$$HR@K = \frac{1}{|U|} \sum_{u \in U} \mathbb{1}[v_u^* \in \text{Top-K}_u]$$

- Output: 0 hoặc 1 cho mỗi user, rồi average
    
- Không quan tâm vị trí trong top-K — rank 1 và rank K đều tính như nhau
    
- Là metric dễ đạt nhất trong các ranking metrics vì binary


**Ví dụ (K=5, ground truth = item D):**


```
Top-5: [A, B, C, D, E] → Hit = 1 ✅
Top-5: [A, B, C, E, F] → Hit = 0 ❌
```

**Dùng khi nào:** Đo "coverage" — model có tìm được item đúng không. Phản ánh tốt user experience kiểu "scroll qua list, có thấy thứ mình muốn không?"

---

### 2. Recall@K

Câu hỏi: Trong tất cả items liên quan, model lấy được bao nhiêu % vào top-K?

$$Recall@K = \frac{1}{|U|} \sum_{u \in U} \frac{|\text{Top-K}_u \cap R_u|}{|R_u|}$$

Trong bài toán next-item prediction với leave-one-out, $|R_u|=1$ (chỉ có 1 ground truth) → Recall@K = HR@K. Hai metrics này giống nhau trong setup này.

Sự khác biệt chỉ xuất hiện khi có nhiều ground truth items (e.g., test set gồm nhiều items bị giữ lại). Với leave-one-out thì chúng identical.

---

### 3. NDCG@K (Normalized Discounted Cumulative Gain)

Câu hỏi: Ground truth item xuất hiện ở đâu trong top-K? Rank càng cao điểm càng cao.

**Bước 1: DCG (Discounted Cumulative Gain)**

$$DCG@K = \sum_{i=1}^K \frac{rel_i}{\log_2(i+1)}$$

Với next-item prediction (chỉ 1 ground truth, binary relevance):

$$DCG@K = \frac{1}{\log_2(\text{rank}(v^*) + 1)}$$

**Bước 2: IDCG (Ideal DCG)**

Trường hợp tốt nhất — ground truth ở rank 1:

$$IDCG@K = \frac{1}{\log_2(1+1)} = \frac{1}{\log_2(2)} = 1$$

**Bước 3: NDCG**

$$NDCG@K = \frac{DCG@K}{IDCG@K} = \frac{1}{\log_2(\text{rank}(v^*) + 1)}$$

**Ví dụ tính tay (ground truth = item D):**

|**Rank của D**|**DCG**|**NDCG**|
|---|---|---|
|1|$1/\log_2(2) = 1.000$|1.000|
|2|$1/\log_2(3) = 0.631$|0.631|
|3|$1/\log_2(4) = 0.500$|0.500|
|5|$1/\log_2(6) = 0.387$|0.387|
|>K|0|0|

**Dùng khi nào:** Đo ranking quality — không chỉ "có trong top-K không" mà "ở đâu trong top-K". Đây là metric quan trọng nhất, phản ánh user thực tế vì user thường xem item đầu tiên trước. shaped

---

### 4. MRR@K (Mean Reciprocal Rank)

Câu hỏi: Vị trí đầu tiên của ground truth item ở đâu?

$$MRR@K = \frac{1}{|U|} \sum_{u \in U} \frac{1}{\text{rank}(v_u^*)}$$

**Ví dụ:**


```
User 1: ground truth ở rank 1 → 1/1 = 1.000
User 2: ground truth ở rank 3 → 1/3 = 0.333
User 3: ground truth ở rank 10 → 1/10 = 0.100
MRR = (1.000 + 0.333 + 0.100) / 3 = 0.478
```

**So sánh NDCG vs MRR:**

- Cả hai đều penalize rank thấp, nhưng MRR penalize mạnh hơn (1/rank vs 1/log(rank))
    
- NDCG thường được dùng hơn trong recommendation vì smooth hơn và dễ aggregate weaviate


---

### 5. Diversity@K

Câu hỏi: Top-K items của model có đa dạng không, hay toàn cùng một loại?

$$Diversity@K = \frac{2}{K(K-1)} \sum_{i=1}^K \sum_{j=i+1}^K (1 - \text{sim}(v_i, v_j))$$

- Tính average pairwise distance giữa tất cả cặp items trong top-K
    
- $\text{sim}(v_i, v_j)$ có thể là cosine similarity trên item embeddings hoặc categorical distance
    
- Range: 1 = items hoàn toàn khác nhau, 0 = items giống hệt nhau

Với MARS dataset — dùng metadata: theme, difficulty, software của items: 

$$\text{sim}(v_i, v_j) = \frac{|\text{tags}(v_i) \cap \text{tags}(v_j)|}{|\text{tags}(v_i) \cup \text{tags}(v_j)|}$$

(Jaccard similarity trên tag set, rồi $1 - \text{Jaccard} = \text{distance}$)

**Dùng khi nào:** Accuracy-only metrics có thể khuyến khích model recommend toàn item phổ biến (popularity bias). Diversity đo xem user có nhận được variety không.

---

### 6. Novelty@K

Câu hỏi: Model có recommend items ít phổ biến (unexpected) không, hay chỉ recommend items mà ai cũng biết?

$$Novelty@K = -\frac{1}{K} \sum_{i=1}^K \log_2 P(v_i)$$

- $P(v_i) = \frac{\text{count}(v_i)}{|D|}$ — xác suất item xuất hiện trong training data (popularity)
    
- Item càng phổ biến → $P(v_i)$ cao → $-\log_2 P(v_i)$ thấp → đóng góp ít vào novelty
    
- Item hiếm → $P(v_i)$ thấp → $-\log_2 P(v_i)$ cao → đóng góp nhiều ucy


**Ví dụ (MARS, 22K interactions, 950 items):**

Plaintext

```
Item A: 500 views → P = 500/22000 = 0.0227 → -log2(0.0227) = 5.46
Item B: 10 views  → P = 10/22000  = 0.0005 → -log2(0.0005)  = 11.0
```

→ Recommend item B "novel" hơn item A.

**Dùng khi nào:** Quan trọng trong e-learning — nếu model chỉ recommend bài học phổ biến nhất, user sẽ không khám phá được tài nguyên ít biết đến nhưng phù hợp hơn.

---

### Tổng Hợp: Metric Nào Đo Gì?

| **Metric**      | **Câu Hỏi Cốt Lõi**            | **Quan Tâm Vị Trí?** | **Primary Use**            |
| --------------- | ------------------------------ | -------------------- | -------------------------- |
| **HR@K**        | Có tìm được không?             | ❌                    | Coverage                   |
| **Recall@K**    | Lấy được bao nhiêu % relevant? | ❌                    | Coverage (= HR@K với 1 GT) |
| **NDCG@K**      | Tìm được, ở đâu?               | ✅ log penalty        | Ranking quality            |
| **MRR@K**       | Rank đầu tiên là bao nhiêu?    | ✅ 1/rank penalty     | Ranking quality (harsh)    |
| **Diversity@K** | Top-K có đa dạng không?        | ❌                    | Beyond-accuracy            |
| **Novelty@K**   | Recommend có surprise không?   | ❌                    | Beyond-accuracy            |

### Recommend Cho Đồ Án

Theo đề cương: Recall@5, Recall@10, NDCG@5, NDCG@10, HitRate@10, Diversity, Novelty.

Với MARS (1 ground truth per user, leave-one-out):

- **Recall@K = HR@K** → report 1 trong 2 thôi, không cần cả hai (tránh dư thừa)
    
- **NDCG@K** là metric chính — reviewers sẽ nhìn vào đây đầu tiên
    
- **Diversity + Novelty** là điểm cộng thực tiễn — justify rằng model không bị popularity bias, phù hợp môi trường e-learning nơi cần expose learners với content mới.