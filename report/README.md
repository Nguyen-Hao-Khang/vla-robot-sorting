# Báo cáo

Báo cáo khoa học của đề tài, viết bằng LaTeX, tiếng Việt.

## Biên dịch

```bash
cd report
latexmk -xelatex main.tex
```

Bản nộp dùng XeLaTeX và Times New Roman đã cài trên máy. Trên Windows cũng có thể chạy Tectonic dùng XeTeX với tệp main.tex. CI kiểm tra bản xem trước bằng pdfLaTeX với gói vntex. PDF nộp được lưu ngoài repo.

## Cấu trúc

| File | Nội dung |
|---|---|
| `main.tex` | File gốc: thông tin môn học, thứ tự chương |
| `setup/` | Gói, định dạng, bảng thuật ngữ, trang bìa |
| `chapters/00-frontmatter.tex` | Lời cam đoan, sử dụng công cụ AI, lời cảm ơn |
| `chapters/00-abstract.tex` | Tóm tắt |
| `chapters/ch01-introduction.tex` | Chương 1. Giới thiệu và đặt vấn đề |
| `chapters/ch02-background.tex` | Chương 2. Cơ sở lý thuyết và công trình liên quan |
| `chapters/ch03-specification.tex` | Chương 3. Đặc tả nhiệm vụ và kiến trúc hệ thống |
| `chapters/ch04-platform.tex` | Chương 4. Nền tảng thực nghiệm: tay máy, camera và mô phỏng |
| `chapters/ch05-end-to-end.tex` | Chương 5. Tinh chỉnh mô hình VLA đầu cuối |
| `chapters/ch06-modular-application.tex` | Chương 6. Hệ phân rã và ứng dụng phân loại |
| `chapters/ch07-evaluation.tex` | Chương 7. Thiết kế thực nghiệm và kết quả |
| `chapters/ch08-conclusion.tex` | Chương 8. Kết luận và kế hoạch giai đoạn tiếp theo |
| `chapters/appA-contributions.tex` | Phụ lục A. Phân công |
| `chapters/appB-configurations.tex` | Phụ lục B. Cấu hình huấn luyện, mã nguồn và minh chứng |
| `references.bib` | Tài liệu tham khảo |
| `figures/` | Hình ảnh; sơ đồ draw.io ở `figures/diagrams` |

## Phân công

Mỗi chương có một người phụ trách, ghi trong Phụ lục A. Trước khi merge, người phụ trách tự kiểm tra:

- mỗi khẳng định có trích dẫn hoặc số liệu đi kèm;
- mỗi số liệu khớp với log gốc;
- thuật ngữ thống nhất với bảng thuật ngữ trong `setup/glossaries.tex`.

## Trích dẫn

1. Mỗi mục trong `references.bib` có DOI hoặc mã arXiv. Tài liệu không có cả hai (sách, tài liệu kỹ thuật của hãng) ghi URL và ngày truy cập trong trường `note`.
2. Người thêm trích dẫn phải đã đọc bản gốc, không trích lại qua bài khác hay qua bản tóm tắt.
3. Khóa trích dẫn theo mẫu `<họ tác giả đầu><năm><từ đầu tiêu đề>`, ví dụ `wen2025tinyvla`.
4. Không trích dẫn nguồn không kiểm chứng được (blog không rõ tác giả, nội dung do AI sinh).

## Hình và bảng

- Mọi biểu đồ và bảng số liệu được sinh bằng script trong repo từ log đánh giá. Ghi tên script trong comment ngay trên lệnh `\includegraphics` hoặc `\input`.
- Sơ đồ vẽ tay lưu kèm file nguồn (`.drawio`, `.svg`) trong `figures/`.
- Ảnh chụp màn hình và ảnh robot ghi rõ nguồn trong chú thích.
- Hình dùng định dạng vector (PDF, SVG) khi có thể. Ảnh raster tối thiểu 300 dpi ở kích thước in.

## Văn phong

- Viết ngôi thứ ba nhất quán bằng các cách gọi linh hoạt như "nhóm", "nhóm thực hiện", "nhóm nghiên cứu" hoặc "nhóm tác giả", tránh dùng "chúng tôi" trong báo cáo.
- Thuật ngữ tiếng Anh chưa có từ tương đương phổ biến thì giữ nguyên, in nghiêng ở lần đầu và đưa vào bảng thuật ngữ.
- Mỗi đoạn có một ý chính. Không dùng từ cảm thán hay quảng cáo.
