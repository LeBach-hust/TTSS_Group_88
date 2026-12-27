# Nhân ma trận theo khối tối ưu locality

Đồ án môn **Lập trình tính toán song song** của Nhóm 88 (học kỳ 2026.1, mã lớp 174399). GVHD: TS. Vũ Thành Nam.

Kho mã gồm hai bài, viết bằng C++17 với OpenMP và MPI:

- **Bài chung:** tích vô hướng của hai vectơ, có bản tuần tự, OpenMP, MPI và Hybrid (MPI + OpenMP).
- **Bài riêng:** nhân ma trận vuông `C = A × B`. Nhóm khảo sát thứ tự vòng lặp, chia khối theo cache, hai cách phân hoạch OpenMP (dải hàng 1D và lưới 2D) và thuật toán Cannon với truyền thông chặn và không chặn.

| Thành viên | MSSV |
|---|---|
| Lê Việt Bách | 20237302 |
| Nguyễn Văn Đông | 20237309 |
| Nguyễn Minh Nghĩa | 20237372 |

Phân công chi tiết: [CONTRIBUTIONS.md](CONTRIBUTIONS.md). Công khai việc dùng AI: [AI_USAGE.md](AI_USAGE.md).

## Chạy nhanh

Mọi lệnh đều chạy từ thư mục gốc của kho.

**Windows (PowerShell)**

```powershell
git clone https://github.com/LeBach-hust/TTSS_Group_88.git
cd TTSS_Group_88
.\build.bat
.\bin\matmul_omp.exe -n 512 -mode tile2d -threads 4 -check
mpiexec -n 4 .\bin\cannon_mpi.exe -n 512 -check
```

**Linux**

```bash
git clone https://github.com/LeBach-hust/TTSS_Group_88.git
cd TTSS_Group_88
make CXXFLAGS="-O3 -march=native -std=c++17 -Wall -Wextra -Iinclude -fopenmp-simd"
./bin/matmul_omp -n 512 -mode tile2d -threads 4 -check
mpirun -n 4 ./bin/cannon_mpi -n 512 -check
```

Chương trình chạy đúng sẽ in dòng `KIEM TRA: OK`.

## Yêu cầu

| Thành phần | Windows | Linux |
|---|---|---|
| Trình biên dịch | g++ của MSYS2 UCRT64, tại `C:\msys64\ucrt64\bin` | g++ hỗ trợ C++17 và OpenMP |
| MPI | MS-MPI: cả runtime (`mpiexec`) và SDK | Open MPI, ví dụ gói `openmpi-bin` và `libopenmpi-dev` |
| Python | Python 3 và `matplotlib` | Python 3 và `matplotlib` |

Python chỉ cần cho script thí nghiệm và vẽ biểu đồ:

```bash
pip install matplotlib
```

Trên Windows, thư mục `C:\msys64\ucrt64\bin` cần có trong `PATH` khi chạy chương trình, để tìm được các DLL của g++.

## Biên dịch

| Mục tiêu | Windows | Linux | Tạo ra |
|---|---|---|---|
| Tất cả | `.\build.bat` | `make` | 10 chương trình |
| Tuần tự | `.\build.bat seq` | `make seq` | `dot_seq`, `matmul_seq` |
| OpenMP | `.\build.bat omp` | `make omp` | `dot_omp`, `matmul_omp` |
| MPI | `.\build.bat mpi` | `make mpi` | `dot_mpi`, `cannon_mpi`, `cannon_mpi_nb` |
| Hybrid | `.\build.bat hybrid` | `make hybrid` | `dot_hybrid`, `cannon_hybrid`, `cannon_hybrid_nb` |
| Xóa `bin/` | `.\build.bat clean` | `make clean` | |

- Cờ chung là `-O3 -march=native -std=c++17`. Vì có `-march=native`, hãy biên dịch lại trên máy của bạn thay vì dùng các file `.exe` có sẵn trong `bin/`.
- `Makefile` chưa bật `-fopenmp-simd` cho ba bản MPI, còn `build.bat` thì có. Trên Linux, dùng lệnh `make CXXFLAGS=...` ở phần Chạy nhanh để hai bên tương đương.

## Các chương trình

| Chương trình | Nội dung | Tham số riêng |
|---|---|---|
| `dot_seq` | Tích vô hướng tuần tự | |
| `dot_omp` | `parallel for simd reduction` | `-threads` |
| `dot_mpi` | `MPI_Scatterv` và `MPI_Reduce` | |
| `dot_hybrid` | MPI giữa các tiến trình, OpenMP bên trong | `-threads` |
| `matmul_seq` | Nhân ma trận tuần tự | `-order ijk\|ikj\|kij\|tile`, `-block` |
| `matmul_omp` | Theo hàng, dải hàng khối (1D) hoặc lưới khối (2D) | `-mode row\|tile1d\|tile2d`, `-threads`, `-block` |
| `cannon_mpi` | Cannon, truyền thông chặn | `-block`, `-print` |
| `cannon_mpi_nb` | Cannon, truyền thông không chặn | `-block`, `-print` |
| `cannon_hybrid` | Cannon chặn + OpenMP | `-block`, `-threads`, `-print` |
| `cannon_hybrid_nb` | Cannon không chặn + OpenMP | `-block`, `-threads`, `-chunk`, `-print` |

| Tham số | Ý nghĩa | Mặc định |
|---|---|---|
| `-n` | Độ dài vectơ hoặc cạnh ma trận | 10000000 (vectơ), 512 (ma trận) |
| `-runs` | Số lần đo | 5 |
| `-warm` | Số lần chạy nóng, không ghi kết quả | 1 |
| `-csv` | File CSV để ghi nối tiếp; `none` là không ghi | `output.csv` |
| `-check` | So kết quả với bản tuần tự (`dot_seq` không có) | tắt |
| `-block` | Cạnh khối theo cache; `0` là không chia khối | 64 |
| `-threads` | Số luồng OpenMP (mỗi tiến trình, với bản Hybrid) | 4 (OpenMP), 2 (Hybrid) |
| `-chunk` | Số hàng tính giữa hai lần gọi `MPI_Testall`; `0` là không gọi | 0 |
| `-print` | In các khối A, B sau khi phân phối; chỉ nên dùng với `n` nhỏ | tắt |

Cannon cần số tiến trình là số chính phương (1, 4, 9, ...). Nếu `n` không chia hết cho cạnh lưới, chương trình tự đệm thêm số 0.

## Kiểm tra tính đúng

Thêm `-check` để so kết quả với bản tuần tự. Chương trình in `KIEM TRA: OK` khi sai số tương đối nhỏ hơn `1e-12`; nếu sai, nó in `SAI` và trả mã thoát 2. Với nhân ma trận, phép so dùng checksum có trọng số theo vị trí phần tử.

```bash
./bin/matmul_seq -n 300 -order tile -runs 1 -csv none -check
./bin/matmul_omp -n 300 -mode tile1d -runs 1 -csv none -check
mpirun -n 2 ./bin/dot_hybrid -n 1000000 -threads 2 -runs 1 -csv none -check
mpirun -n 9 ./bin/cannon_mpi_nb -n 301 -runs 1 -csv none -check
```

Trên Windows, thay `mpirun` bằng `mpiexec`. Với Open MPI, thêm `--oversubscribe` nếu số tiến trình nhiều hơn số lõi.

Dữ liệu được sinh trong chương trình với seed cố định (`include/common.h`), nên không cần tải dữ liệu mẫu.

## Tái lập thí nghiệm

> **Lưu ý:** `run_all.py` xóa và ghi đè kết quả cũ trong `results/`, kể cả khi dùng `--quick`. Hãy sao lưu thư mục này trước nếu cần giữ số liệu của báo cáo.

```bash
python bench/run_all.py --dry-run     # chỉ in các lệnh, không chạy
python bench/run_all.py --quick       # chạy thử với n nhỏ, 1 lần đo
python bench/run_all.py               # chạy đủ 5 kịch bản
python bench/run_all.py kb1 kb3       # chỉ chạy một số kịch bản
python bench/plot.py                  # vẽ biểu đồ và tạo bảng
```

Trên Linux, nếu cần chạy nhiều tiến trình hơn số lõi:

```bash
python3 bench/run_all.py --mpiexec "mpirun --oversubscribe"
```

| Kịch bản | Khảo sát | Cấu hình trong `run_all.py` | Mốc tính speedup |
|---|---|---|---|
| `dot` | Tích vô hướng | n = 10⁶, 10⁷, 10⁸ | `dot_seq` |
| `kb1` | Kích thước ma trận | n = 512, 1024, 2048 | tuần tự ikj |
| `kb2` | Kích thước khối | n = 1024, khối 16 đến 512 | tuần tự ikj |
| `kb3` | Số luồng, số tiến trình | n = 2048, khối 64 | tuần tự chia khối |
| `kb4` | Cannon chặn và không chặn | n = 1024, 2048 | tuần tự chia khối |

**Riêng `kb2`:** số liệu đang lưu trong `results/` đo ở n = 2048 và chỉ gồm bản tuần tự, khác với cấu hình hiện tại của script. Để đo lại đúng cấu hình đã lưu:

```bash
./bin/matmul_seq -n 2048 -order ikj -csv kb2_2048.csv
for b in 16 32 64 128 256 512; do
  ./bin/matmul_seq -n 2048 -order tile -block $b -csv kb2_2048.csv
done
```

### File kết quả

| File trong `results/` | Nội dung |
|---|---|
| `*_raw.csv` | Từng lần đo |
| `*_summary.csv` | Median, min, max, độ lệch chuẩn, speedup, efficiency, GFLOP/s |
| `*_table.md` | Bảng tổng hợp |
| `fig/*.png` | Biểu đồ |
| `machine_info.txt` | Thông tin máy đo |

Cách đo:

- `total_sec` là thời gian chạy thuật toán. Với các bản MPI, thời gian phân phối và gom dữ liệu **không** nằm trong `total_sec` mà được ghi riêng ở `init_sec`.
- Với MPI, mỗi loại thời gian lấy giá trị lớn nhất giữa các tiến trình.
- Speedup `S = T_mốc / T` tính theo median; efficiency `E = S / (số tiến trình × số luồng)`.

## Kết quả chính

Máy đo: CPU Intel 12 luồng logic (Family 6 Model 165), Windows 10, g++ 16.2.0 (MSYS2), MS-MPI 10.1. Số liệu ngày 05 và 07/12/2026, median của 5 lần đo, n = 2048.

| Phiên bản | Khối | Thời gian (s) | GFLOP/s |
|---|---|---|---|
| Tuần tự ijk | | 42,21 | 0,41 |
| Tuần tự ikj | | 3,88 | 4,43 |
| Tuần tự chia khối | 64 | 2,12 | 8,12 |
| OpenMP dải hàng, 8 luồng | 64 | 0,535 | 32,11 |
| OpenMP lưới 2D, 8 luồng | 64 | 0,537 | 31,98 |
| Cannon MPI chặn, 9 tiến trình | 64 | 0,689 | 24,93 |
| Cannon MPI không chặn, 9 tiến trình | 64 | 0,624 | 27,53 |
| Hybrid không chặn, 4 tiến trình × 2 luồng | 64 | 0,540 | 31,80 |

- Chỉ đổi thứ tự vòng lặp từ ijk sang ikj đã nhanh hơn khoảng 11 lần; chia thêm khối 64 thì nhanh hơn ijk khoảng 20 lần.
- Với 8 luồng, hai cách phân hoạch OpenMP gần như ngang nhau, speedup khoảng 3,9 so với bản tuần tự chia khối.
- Ở bản tuần tự, khối 512 cho thời gian thấp nhất (1,71 s, so với 2,07 s ở khối 64). Các kịch bản khác dùng chung khối 64.

![Speedup theo số đơn vị xử lý](results/fig/kb3_speedup.png)

## Cấu trúc thư mục

```text
├── include/
│   ├── common.h          sinh dữ liệu, checksum, ghi CSV
│   ├── timing.h          tách thời gian tính toán và truyền thông
│   └── cannon_grid.h     lưới tiến trình, phân phối, dịch khối, nhân khối
├── src/
│   ├── dot/              4 bản tích vô hướng
│   └── matmul/           6 bản nhân ma trận
├── bench/
│   ├── run_all.py        chạy thí nghiệm và tổng hợp
│   └── plot.py           vẽ biểu đồ, tạo bảng
├── results/              số liệu và biểu đồ
├── tests/
├── build.bat             biên dịch trên Windows
└── Makefile              biên dịch trên Linux
```

## Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `build.bat` báo không tìm thấy `g++.exe` | Cài g++ UCRT64 của MSYS2, hoặc sửa đường dẫn trong `build.bat` |
| Không tìm thấy `mpi.h` hoặc `-lmsmpi` | Cài MS-MPI SDK rồi mở lại cửa sổ dòng lệnh |
| Thiếu `libgomp-1.dll` hoặc `libstdc++-6.dll` | Thêm `C:\msys64\ucrt64\bin` vào `PATH` |
| `Cannon can so tien trinh la so chinh phuong` | Dùng 1, 4, 9, ... tiến trình |
