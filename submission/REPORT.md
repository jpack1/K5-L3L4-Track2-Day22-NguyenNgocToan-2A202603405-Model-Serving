# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Nguyễn Ngọc Toàn (2A202603405) · Máy: laptop AMD Ryzen 5 5600H, RAM 16 GB (15,4 GB dùng được), GPU NVIDIA RTX 3050 Laptop 4 GB VRAM, Windows 11 · Engine + phiên bản: llama.cpp b12977 (commit 1579b0254), bản build sẵn win-cuda-12.4-x64
Model: Qwen3-8B (Q4_K_M, Q8_0; base BF16 cho KLD) · Ngày đo: 08/12/2026

## Khuyến nghị

Trên laptop này: **llama.cpp b12977 + Qwen3-8B-Q4_K_M + `-np 4`**, bố cục prompt A (khối cố định ở đầu). Cấu hình này có knee TTFT cao nhất, **0,07 req/s** (p95 TTFT 1,30 s), và Q4_K_M **qua gate** (KLD 0,0126, same-top 91,4 %, 24/30 tiếng Việt bằng Q8_0). Nhưng **không cấu hình nào đạt trọn SLO**: ITL p50 tại knee là 243 ms, gấp 2,4 lần ngưỡng 100 ms; ngay cả 1 request một mình (`-np 1`) cũng 141 ms/token vì 8B không vừa 4 GB VRAM. Goodput theo SLO đầy đủ = **0 req/s ở mọi mức**. Kết luận thật: máy này đủ để thử nghiệm một người dùng, không đủ để phục vụ Trợ lý Vận hành 8B dưới SLO đã ghi; muốn đạt ITL ≤ 100 ms cần GPU chứa trọn model (≥ 8 GB VRAM) hoặc model nhỏ hơn (chưa đo).

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-8B-Q4_K_M.gguf (qua gate; tg 6,93 ± 0,05 t/s) | `results/quant.json` |
| Số slot (-np) | 4 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 0.07 (chỉ tính TTFT; ITL vỡ SLO ở mọi mức, goodput 0) | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | mặc định README, ghi 08/12/2026 17:25, trước Task 4 |

## 1 · KV calculator

Công thức (KV cache f16, attention GQA thường): `bytes/token = 2 (K và V) × num_hidden_layers × num_key_value_heads × head_dim × 2 byte`.

| config | layers | kv_heads | head_dim | bytes/token | MiB ở `-c 4096` |
|---|---|---|---|---|---|
| Qwen3-0.6B | 28 | 8 | 128 | 114.688 (112 KiB) | 448 |
| Qwen3-1.7B | 28 | 8 | 128 | 114.688 (112 KiB) | 448 |
| Qwen3-4B | 36 | 8 | 128 | 147.456 (144 KiB) | 576 |
| Qwen3-8B | 36 | 8 | 128 | 147.456 (144 KiB) | 576 |
| Qwen3-14B | 40 | 8 | 128 | 163.840 (160 KiB) | 640 |

Đối chiếu với server: chạy `llama-server -m Qwen3-8B-Q4_K_M.gguf -c 4096 -np 1 -v -ctk f16 -ctv f16`, dòng `llama_kv_cache: size` (lần in thứ hai, lần đầu 0,00 MiB là lượt thử "fit") báo **576,0 MiB**; công thức cho **576,00 MiB** → lệch **0,00 %**. Khớp tuyệt đối vì Qwen3-8B là transformer thuần (không có lớp hybrid/sliding window) và server cấp đúng 4096 cell × 36 lớp. Kích thước KV không phụ thuộc bản quant của trọng số: Q4_K_M và Q8_0 cùng 144 KiB/token với KV f16. 4B và 8B tốn KV như nhau vì cùng 36 lớp và 8 KV head; 8B to hơn ở FFN và hidden size, không ở KV.

## 2 · Thứ tự prompt

**Dự đoán (ghi 08/12/2026 17:25, trước khi chạy Task 2):** A giữ khối cố định ~3k token ở đầu, nên từ lượt 2 trở đi `cache_n` ≈ 3.000 và chỉ phải prefill phần giờ + câu hỏi: TTFT thấp hơn B nhiều lần. B đặt giờ lên đầu, token giờ đổi mỗi lượt nên prefix cache gãy ngay từ đầu: `cache_n` ≈ 0, prefill lại toàn bộ ~3k token mỗi lượt. B·reuse 256: README đã nói `--cache-reuse` không bỏ qua token mới của prompt, nên dự đoán B·reuse 256 ≈ B.

Kết quả: Qwen3-8B-Q4_K_M, 20 lượt mỗi biến thể, `-np 1`, `--n-predict 8`.

| biến thể | TTFT trung vị | prompt_n trung vị | cache_n trung vị |
|---|---|---|---|
| A · reuse 0 | **626 ms** | 42 | 2.990 |
| B · reuse 0 | 6987 ms | 3.018 | 14 |
| B · reuse 256 | 6800 ms | 3.018 | 14 |

Kết quả **khớp dự đoán**. Với A, server lấy 2.990 token từ cache và chỉ tính lại 42 token (giờ + câu hỏi), nên TTFT ≈ 0,6 s. Với B, chỉ 14 token đầu (phần template trước dòng giờ) khớp cache; từ token giờ trở đi mọi thứ phải prefill lại: 3.018 token mỗi lượt, TTFT ≈ 7 s, **chậm hơn A khoảng 11 lần**. `--cache-reuse 256` không giúp: `cache_n` vẫn 14, TTFT chỉ chênh ~3 % (trong mức dao động). Lý do: vòng reuse của llama.cpp chỉ bỏ qua token thừa trong cache để tìm đoạn khớp tiếp theo, không bỏ qua token mới trong prompt, nên token giờ đã đổi ở đầu chặn mọi khớp phía sau. Bài học: đặt phần thay đổi (giờ, câu hỏi) ở cuối prompt.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` lúc 17:24, số đo lúc 17:36): mean KLD ≤ 0,05 · same-top ≥ 90 % · điểm tiếng Việt tụt ≤ 5 điểm so với bản lớn nhất. Lý do: theo mức ví dụ của README, KLD ≤ 0,05 và ≥ 90 % trùng token đầu nghĩa là phân phối gần như không đổi; với 30 task, tụt ≤ 5 điểm nghĩa là chỉ cho phép sai thêm tối đa 1 câu, vì trợ lý vận hành trả lời sai số liệu là lỗi trực tiếp với tài xế.

Base logits: không có file GV phát, nhóm tự tính từ `Qwen3-8B-BF16.gguf` (unsloth/Qwen3-8B-GGUF, sha256 khớp Hugging Face) bằng `llama-perplexity --kl-divergence-base`, 8 chunk × 512 token trên `data/logix/kld_text.txt`, `-ngl 5`, mất 286 s; PPL base = 4,7116 ± 0,218.

| bản | GiB | tg128 t/s (5 lần) | pp512 t/s (5 lần) | mean KLD | KLD p99 | same-top % | PPL Q/base | VN /30 | gate |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B-Q4_K_M.gguf | 4,68 | 6,93 ± 0,05 | 186,2 ± 0,2 | 0,0126 | 0,145 | 91,4 | 1,014 | 24 (80 %) | **QUA** |
| Qwen3-8B-Q8_0.gguf | 8,11 | 1,51 ± 0,00 | 117,1 ± 0,2 | 0,0006 | 0,006 | 96,8 | 1,001 | 24 (80 %) | **QUA** |

Cả hai bản qua cửa 1 và cửa 3 (cửa 2, needle ở context dài, không đo: tuỳ chọn trong lab). Q4_K_M lệch khỏi BF16 rõ hơn Q8_0 (KLD gấp ~20 lần) nhưng vẫn dưới ngưỡng 4 lần. Điểm tiếng Việt bằng nhau, và hai bản sai **đúng cùng 6 câu** (vi15, vi17, vi19, vi27, vi28, vi29: ba câu có/không trả lời ngược, hai câu số, một câu giờ): lỗi đến từ model 8B, không từ quant.

Quant tăng tốc pha nào? Trên máy này Q4_K_M nhanh hơn Q8_0 **4,6 lần ở decode** và **1,6 lần ở prefill**, khác với kỳ vọng "quant chỉ tăng tốc decode". Nhiều khả năng nguyên nhân là cấu hình đo chứ không phải quy luật (chưa kiểm chứng riêng): `llama-bench` b12977 mặc định `-ngl -1` (mọi lớp lên GPU) và không tự fit, trong khi VRAM chỉ 4 GB. Q8_0 (8,1 GB) tràn VRAM nhiều hơn hẳn Q4_K_M (4,7 GB), nên cả hai pha của Q8_0 bị nghẽn ở việc chuyển trọng số qua PCIe. Decode bị ảnh hưởng nặng nhất vì mỗi token phải đọc lại toàn bộ trọng số; prefill gom 512 token một lượt nên ít bị hơn. Kết luận "quant không tăng tốc prefill" chỉ kiểm được trên máy chứa trọn model trong bộ nhớ nhanh.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Tải open-loop Poisson (seed 22, cùng chuỗi đến cho mọi mức), 20 request mỗi mức, prefix chung ~3k token (đã warm-up mọi slot), `--n-predict 32` + `ignore_eos`, `-c = 4096 × -np`. SLO ghi trước khi đo: TTFT p95 ≤ 2 s, ITL ≤ 100 ms. Model Qwen3-8B-Q4_K_M.

p95 TTFT (s) · ITL p50 (ms) theo rate:

| rate (req/s) | -np 1 | -np 2 | -np 4 |
|---|---|---|---|
| 0,03 | 5,04 · 141 | **1,01** · 145 | **1,12** · 153 |
| 0,05 | 8,05 · 140 | 3,68 · 202 | **1,66** · 249 |
| 0,07 | 9,35 · 144 | 5,64 · 236 | **1,30** · 243 |
| 0,10 | 11,60 · 145 | 7,77 · 247 | 2,27 · 299 |
| 0,15 | 17,00 · 149 | 13,75 · 305 | 3,56 · 448 |
| **knee** | **–** (không mức nào đạt) | **0.03** | **0.07** |

- **`-np 1` không có knee**: mỗi request chiếm server ~5–7 s (prefill phần mới + 32 token × ~145 ms), nên chỉ cần hai request chồng nhau là request sau chờ gần trọn lượt trước; p95 TTFT 5 s ngay ở 0,03 req/s.
- **Thêm slot đổi TTFT lấy ITL.** `-np 4` cho request mới vào ngay (TTFT p50 ~0,9 s ở mọi mức) nên knee lên 0,07 req/s, nhưng mỗi bước decode phải phục vụ nhiều chuỗi cùng lúc: ITL p50 tăng từ 153 ms (0,03 req/s) lên 448 ms (0,15 req/s), gấp ~3 lần `-np 1`. Một câu trả lời 32 token với `-np 4` ở 0,15 req/s mất ~14 s thay vì ~4,5 s.
- **ITL vỡ SLO ở mọi điểm** (thấp nhất 140 ms ở `-np 1`), nên goodput theo SLO đầy đủ = 0 cho cả ba đường. Knee ở bảng trên chỉ tính theo TTFT (định nghĩa của `servekit/load.py`).
- Không mức nào có hàng chờ dài ra (`stable` = true) và không request nào lỗi. Ở 0,15 req/s throughput thực ~0,14 req/s, đã sát giới hạn.

Quá trình đo: lần 1 dùng rate tự chọn (0,10–0,61 req/s) vỡ SLO ngay mức thấp nhất nên mỗi đường chỉ có 1–3 điểm (`results/logs/sweep-run1-autorates.json`); lần 2 bị Chrome chạy nền làm chậm ~35 % nên huỷ (`results/logs/task4-run2-noisy-chrome.log`); số trên là lần 3. Trong lần 3, Chrome bị mở lại 19:51–19:53, trùng mức 0,05 req/s của `-np 4`. Nhiễu chỉ làm chậm đi, mà mức đó vẫn đạt SLO TTFT, nên knee 0,07 không đổi; ITL ở mức đó có thể hơi cao hơn thực tế.

![Knee](../results/sweep.svg)

## Giới hạn

- **VRAM 4 GB nhỏ hơn model.** `llama-server` tự fit, đưa 14/37 lớp của Q4_K_M lên GPU ở `-c 4096` (log `results/logs/kv-…-f16.log`), phần còn lại chạy CPU với RAM DDR4. Mọi số TTFT/ITL/knee phụ thuộc mạnh vào cách chia này; máy có GPU ≥ 8 GB sẽ cho số khác hẳn.
- **Số tốc độ Task 3 đo ở cấu hình khác Task 2/4.** `llama-bench` chạy mặc định `-ngl -1` không fit, nên Q8_0 (và một phần Q4_K_M) tràn VRAM; tg/pp của Q8_0 thấp hơn mức nó đạt được nếu được chia lớp hợp lý. So sánh Q4_K_M với Q8_0 về tốc độ vì vậy thiên lệch có lợi cho Q4_K_M. Muốn số công bằng: chạy lại `llama-bench` với `-fitt`/`-ngl` tối ưu cho từng bản.
- **Base logits tự tính**, không phải file GV phát: BF16 chạy với `-ngl 5` trên laptop. Sai khác số học GPU/CPU có thể làm KLD lệch rất nhỏ so với base tính trên máy khác.
- **Tập đánh giá nhỏ:** KLD trên 8 chunk × 512 token (~30 KB văn bản synthetic), 30 task tiếng Việt (mỗi câu = 3,3 điểm), mỗi mức tải sweep chỉ 20 request nên p95 thực chất là request chậm thứ 1–2. Cửa 2 (context dài) không đo.
- **Máy dùng chung:** laptop Windows, đã tắt Chrome/Discord trước khi đo nhưng vẫn còn tiến trình nền (Defender…); laptop có thể giảm xung khi nóng sau nhiều phút chạy liên tục.
- **Thay đổi starter cho Windows:** `servekit/server.py` sửa hai chỗ để chạy được trên Windows (tìm `llama-server.exe` qua `shutil.which(path=…)`; tắt server bằng `terminate()` vì Windows không nhận `SIGINT`). Không đổi cách đo.
