### Hiểu Toàn Bộ Dự Án Từ A → Z

**1. Bức Tranh Lớn — Mày Đang Làm Gì?**

Hãy hình dung nó giống như cách Netflix gợi ý phim: Dự án của mày làm điều tương tự nhưng cho nền tảng e-learning. Mục tiêu là gợi ý video bài học tiếp theo dựa trên lịch sử xem của học viên.

- **Dataset:** Dùng tập MARS (dữ liệu thật từ Mandarine Academy) gồm 3.000 học viên, 950 video và 22.000 lượt tương tác.


**2. Vấn Đề Cốt Lõi — Tại Sao Khó?**

Tập MARS có độ thưa (sparsity) tới 99%, dẫn đến 2 khó khăn:

- **Dữ liệu thưa:** Các thuật toán cũ (CF, BPR-MF) không tìm được "user tương tự".
    
- **Model bị overconfident:** SASRec (model mạnh hiện nay) khi train trên dữ liệu thưa thường gán điểm cao cho mọi item, làm kết quả ranking bị sai lệch.


**3. Giải Pháp — gSASRec Làm Gì Khác?**

gSASRec giữ nguyên kiến trúc Transformer của SASRec nhưng cải tiến cách huấn luyện:

- Sử dụng **gBCE loss** (thêm tham số $\gamma$ để làm mềm nhãn dương).
    
- Dùng **nhiều negative samples** thay vì chỉ 1, giúp model phân biệt rõ item tốt/xấu.


**4. 4 Câu Hỏi Nghiên Cứu (Research Questions)**

- **RQ1 — Hiệu năng:** gSASRec có thực sự vượt trội hơn các baseline (Popularity, CF, SASRec) trên tập MARS không? (So sánh qua Recall@10, nDCG@10).
    
- **RQ2 — Tác động của gBCE:** Cải thiện đến từ loss gBCE hay từ việc lấy nhiều mẫu negative? (Làm ablation study).
    
- **RQ3 — Cold-start:** Việc đưa thêm Metadata (chủ đề, độ khó, thời lượng) có giúp ích cho user/item mới không?
    
- **RQ4 — Đa dạng:** Reranking (MMR) có giúp kết quả đa dạng và mới mẻ hơn mà không làm giảm độ chính xác không?
    

**5. Luồng Làm Việc Thực Tế**

- **Giai đoạn 1 (Research & EDA):** Đọc paper và phân tích đặc điểm dữ liệu MARS.
    
- **Giai đoạn 2 (System Design):** Vẽ sơ đồ kiến trúc và thiết kế ERD cho hệ thống.
    
- **Giai đoạn 3 (Implementation):** * Xử lý data (Filter, split, pad).
    
    - Cài đặt các model baseline và SASRec.
        
    - Triển khai gSASRec (thêm gBCE, metadata).
        
    - Build API (FastAPI) và giao diện demo (Streamlit).
        
- **Giai đoạn 4 (Evaluation):** Chạy thí nghiệm để trả lời 4 câu hỏi RQ ở trên.
    
- **Giai đoạn 5 (Documentation):** Viết khóa luận và chuẩn bị slide bảo vệ.
    

**6. Đóng Góp Khoa Học Của Dự Án**

- Lần đầu tiên đánh giá gSASRec trên bộ dữ liệu e-learning MARS.
    
- Mở rộng gSASRec bằng cách đưa thêm Metadata embedding (cái này paper gốc không có).
    
- Dùng tỷ lệ phần trăm xem video (watch_percentage) làm trọng số tin cậy (mới).
    
- Xây dựng hệ thống hoàn chỉnh từ model đến ứng dụng demo.