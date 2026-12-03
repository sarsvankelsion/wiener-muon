# Hướng dẫn Nộp bài lên arXiv (`cs.LG` / `math.OC`)

Tài liệu này hướng dẫn từng bước để biến bản thảo [paper/main.tex](main.tex) thành bài preprint chính thức trên **arXiv.org** và lưu trữ DOI vĩnh viễn qua **GitHub + Zenodo**.

---

## Bước 1: Kiểm tra biên dịch PDF (Overleaf)
1. Tải duy nhất file `paper/main.tex` lên [Overleaf](https://www.overleaf.com/) và chọn compiler **pdfLaTeX**.
2. Kiểm tra PDF xuất ra:
   - Không có lỗi đỏ và không có bảng/phương trình tràn lề.
   - Thông tin tác giả (`Nguyễn Duy Vương`, `sarsvankelsion@gmail.com`) và ngày tháng (`December 2026`) hiển thị chính xác.
3. Trên Overleaf, chọn **Submit $\to$ arXiv** (hoặc tải Source `.zip` để kiểm tra trước khi nộp).

---

## Bước 2: Đăng ký tài khoản & Xử lý Endorsement trên arXiv
1. Tạo tài khoản tại `https://arxiv.org/user/register` (nên dùng email `.edu` / `.ac.*` hoặc email nghiên cứu nếu có).
2. Chọn chuyên mục chính: **`cs.LG` (Machine Learning)** và chuyên mục phụ (cross-list): **`math.OC` (Optimization and Control)**.
3. **Nếu hệ thống yêu cầu Endorsement:**
   - arXiv sẽ cấp cho bạn một **mã Endorsement** và link gửi cho người bảo lãnh.
   - Người đủ điều kiện bảo lãnh là tác giả đã đăng ít nhất vài bài gần đây trong `cs.LG` hoặc `math.OC` (thầy hướng dẫn, đồng nghiệp, hoặc liên hệ tác giả trong ngành kèm bản PDF đã biên dịch sạch + link GitHub mã nguồn tái lập để họ kiểm tra chất lượng trước khi ký).

---

## Bước 3: Nộp bài (Submission Checklist)
Khi điền form nộp bài trên arXiv:
- **License:** Chọn `CC BY 4.0` hoặc `arXiv.org perpetual, non-exclusive license` (mặc định).
- **Source files:** Upload file `paper/main.tex` (tất cả hình vẽ đã dùng **TikZ/PGFPlots** nội tuyến và tài liệu tham khảo đã nhúng sẵn trong `\begin{thebibliography}`, nên chỉ cần duy nhất 1 file).
- **Process & Preview PDF:** Luôn kiểm tra kỹ bản PDF do chính hệ thống arXiv biên dịch ở bước *Preview* trước khi bấm *Submit Article*.

---

## Tích hợp GitHub $\to$ Zenodo (Lấy mã DOI vĩnh viễn)
Repository đã có sẵn `.zenodo.json`, `CITATION.cff` và `LICENSE` (MIT):
1. Đăng nhập [Zenodo](https://zenodo.org/) bằng tài khoản GitHub (`sarsvankelsion`).
2. Vào **GitHub $\to$ Settings** trên Zenodo, bật công tắc **ON** cho repo `sarsvankelsion/wiener-muon`.
3. Tạo một **Release** mới trên GitHub (ví dụ tag `v1.0.0`, hoặc bấm **Create a new release** trên GitHub UI).
4. Zenodo sẽ tự động lưu trữ bản chụp repo, đọc metadata từ `.zenodo.json`, và cấp **DOI học thuật vĩnh viễn** ngay lập tức. Bạn cũng có thể upload thêm bản PDF đã compile từ Overleaf vào bản ghi Zenodo đó nếu muốn.
